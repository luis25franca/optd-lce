use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};

use crate::featurizer::Featurizer;
use crate::model::{AnyModel, XBatch};
use crate::training::make_batch;

use super::config::EvalMetrics;
use super::train::compute_mse_loss;

pub(super) struct FlatBuf {
    pub table: Vec<f32>,
    pub tmask: Vec<f32>,
    pub pred: Vec<f32>,
    pub pmask: Vec<f32>,
    pub join: Vec<f32>,
    pub jmask: Vec<f32>,
}

pub(super) fn collate_to_buf(
    xs: &[crate::featurizer::FeatureDict],
) -> (FlatBuf, usize, usize, usize, usize, usize, usize) {
    let bs = xs.len();
    let max_t = xs.iter().map(|x| x.table.len()).max().unwrap_or(1).max(1);
    let max_p = xs.iter().map(|x| x.pred.len()).max().unwrap_or(1).max(1);
    let max_j = xs.iter().map(|x| x.join.len()).max().unwrap_or(1).max(1);
    let t_dim = xs
        .iter()
        .flat_map(|x| x.table.iter())
        .map(|r| r.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let p_dim = xs
        .iter()
        .flat_map(|x| x.pred.iter())
        .map(|r| r.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let j_dim = xs
        .iter()
        .flat_map(|x| x.join.iter())
        .map(|r| r.len())
        .max()
        .unwrap_or(1)
        .max(1);

    let mut table = vec![0.0f32; bs * max_t * t_dim];
    let mut tmask = vec![0.0f32; bs * max_t * t_dim];
    let mut pred = vec![0.0f32; bs * max_p * p_dim];
    let mut pmask = vec![0.0f32; bs * max_p * p_dim];
    let mut join = vec![0.0f32; bs * max_j * j_dim];
    let mut jmask = vec![0.0f32; bs * max_j * j_dim];

    for (b, x) in xs.iter().enumerate() {
        for (s, row) in x.table.iter().enumerate() {
            let off = (b * max_t + s) * t_dim;
            table[off..off + row.len()].copy_from_slice(row);
            for k in 0..t_dim {
                tmask[(b * max_t + s) * t_dim + k] = 1.0;
            }
        }
        for (s, row) in x.pred.iter().enumerate() {
            let off = (b * max_p + s) * p_dim;
            pred[off..off + row.len()].copy_from_slice(row);
            for k in 0..p_dim {
                pmask[(b * max_p + s) * p_dim + k] = 1.0;
            }
        }
        for (s, row) in x.join.iter().enumerate() {
            let off = (b * max_j + s) * j_dim;
            join[off..off + row.len()].copy_from_slice(row);
            for k in 0..j_dim {
                jmask[(b * max_j + s) * j_dim + k] = 1.0;
            }
        }
    }

    (
        FlatBuf {
            table,
            tmask,
            pred,
            pmask,
            join,
            jmask,
        },
        max_t,
        t_dim,
        max_p,
        p_dim,
        max_j,
        j_dim,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn buf_to_xbatch(
    buf: &crate::training::BatchBuf,
    dev: &Device,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
) -> candle_core::Result<XBatch> {
    crate::model::pack_xbatch_from_slices(
        dev,
        buf.batch_size,
        &buf.t,
        max_t,
        t_dim,
        &buf.tm,
        &buf.p,
        max_p,
        p_dim,
        &buf.pm,
        &buf.j,
        max_j,
        j_dim,
        &buf.jm,
    )
}

pub(crate) fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 1.0;
    }
    let rank = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_metrics(
    model: &AnyModel,
    samples: &[crate::training::Sample],
    featurizer: &Featurizer,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
    batch_size: usize,
    dev: &Device,
) -> EvalMetrics {
    if samples.is_empty() {
        return EvalMetrics {
            val_loss: 0.0,
            q50: 1.0,
            q90: 1.0,
            q95: 1.0,
            q99: 1.0,
            qmax: 1.0,
            qmean: 1.0,
        };
    }

    let indices: Vec<usize> = (0..samples.len()).collect();
    let mut total_loss = 0.0f64;
    let mut n_batches = 0usize;
    let mut q_errors: Vec<f64> = Vec::new();

    for chunk in indices.chunks(batch_size) {
        let (buf, targets_vec, _) =
            make_batch(chunk, samples, max_t, t_dim, max_p, p_dim, max_j, j_dim);
        let xbatch = match buf_to_xbatch(&buf, dev, max_t, t_dim, max_p, p_dim, max_j, j_dim) {
            Ok(xb) => xb,
            Err(_) => continue,
        };
        let target_t = match Tensor::from_slice(&targets_vec, (buf.batch_size, 1), dev) {
            Ok(t) => t,
            Err(_) => continue,
        };

        let preds = match model.forward_t(&xbatch, false) {
            Ok(p) => p,
            Err(_) => continue,
        };
        if let Ok(loss) = compute_mse_loss(&preds, &target_t)
            && let Ok(loss_val) = loss.to_scalar::<f32>()
        {
            total_loss += loss_val as f64;
            n_batches += 1;
        }

        if let Ok(preds_vec) = preds.flatten_all().and_then(|p| p.to_vec1::<f32>()) {
            for (&pr, &ac) in preds_vec.iter().zip(targets_vec.iter()) {
                let pr_u = featurizer.unnormalize(pr as f64, None).max(1.0);
                let ac_u = featurizer.unnormalize(ac as f64, None).max(1.0);
                q_errors.push((pr_u / ac_u).max(ac_u / pr_u));
            }
        }
    }

    q_errors.sort_by(f64::total_cmp);
    let qmean = if q_errors.is_empty() {
        1.0
    } else {
        q_errors.iter().sum::<f64>() / q_errors.len() as f64
    };

    EvalMetrics {
        val_loss: total_loss / n_batches.max(1) as f64,
        q50: percentile(&q_errors, 0.50),
        q90: percentile(&q_errors, 0.90),
        q95: percentile(&q_errors, 0.95),
        q99: percentile(&q_errors, 0.99),
        qmax: q_errors.last().cloned().unwrap_or(1.0),
        qmean,
    }
}

pub(super) fn collect_json_files(dir: &Path) -> Vec<PathBuf> {
    if !dir.exists() {
        return vec![];
    }
    let mut files: Vec<PathBuf> = walkdir::WalkDir::new(dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().map(|x| x == "json").unwrap_or(false))
        .map(|e| e.path().to_path_buf())
        .collect();
    files.sort();
    files
}

pub(super) fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::featurizer::FeatureDict;

    #[test]
    fn test_collate_to_buf_handles_empty_first_item() {
        let single_table = FeatureDict {
            table: vec![vec![1.0, 2.0]],
            pred: vec![],
            join: vec![],
            flow: vec![],
            has_unseen: false,
            unseen_tables: 0,
            unseen_joins: 0,
            unseen_predicates: 0,
        };
        let multi_table = FeatureDict {
            table: vec![vec![3.0, 4.0], vec![5.0, 6.0]],
            pred: vec![vec![0.1, 0.2, 0.3]],
            join: vec![vec![0.4, 0.5, 0.6, 0.7]],
            flow: vec![],
            has_unseen: false,
            unseen_tables: 0,
            unseen_joins: 0,
            unseen_predicates: 0,
        };

        let (buf, max_t, t_dim, max_p, p_dim, max_j, j_dim) =
            collate_to_buf(&[single_table, multi_table]);

        assert_eq!(
            (max_t, t_dim, max_p, p_dim, max_j, j_dim),
            (2, 2, 1, 3, 1, 4)
        );
        assert_eq!(&buf.pred[p_dim..2 * p_dim], &[0.1, 0.2, 0.3]);
        assert_eq!(&buf.join[j_dim..2 * j_dim], &[0.4, 0.5, 0.6, 0.7]);
    }
}
