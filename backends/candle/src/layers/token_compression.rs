//! Learned adjacent-token compression for explicitly marked experimental E5 models.
//! Expand final group representations back to token positions so existing mean
//! pooling retains exact group mass, including odd-length final groups.
fn index_select(tensor: &Tensor, ids: &Tensor, dim: usize) -> Result<Tensor> {
    if matches!(tensor.device(), Device::Cpu) {
        tensor.index_select(ids, dim)
    } else {
        crate::layers::index_select(tensor, ids, dim)
    }
}
use candle::{DType, Device, Result, Tensor};

pub struct CompressionPlan {
    pub gather: Tensor,
    pub restore: Tensor,
    pub mask: Tensor,
    pub cu_seqlens: Tensor,
    pub max_s: usize,
    pub groups: usize,
    pub factor: usize,
}

impl CompressionPlan {
    pub fn new(cu: &[u32], factor: usize, device: &Device) -> Result<Self> {
        if ![2, 4].contains(&factor) || cu.len() < 2 || cu[0] != 0 {
            candle::bail!("invalid token compression layout");
        }
        let mut gather = Vec::new();
        let mut restore = Vec::new();
        let mut mask = Vec::new();
        let mut compressed_cu = vec![0u32];
        let mut groups = 0;
        let mut max_s = 0;
        for bounds in cu.windows(2) {
            let (start, end) = (bounds[0] as usize, bounds[1] as usize);
            if end <= start {
                candle::bail!("empty or decreasing compression sequence");
            }
            let count = (end - start).div_ceil(factor);
            max_s = max_s.max(count);
            for base in (start..end).step_by(factor) {
                for offset in 0..factor {
                    let valid = base + offset < end;
                    gather.push(if valid {
                        (base + offset) as u32
                    } else {
                        base as u32
                    });
                    mask.push(if valid { 0f32 } else { -10000f32 });
                    if valid {
                        restore.push(groups as u32);
                    }
                }
                groups += 1;
            }
            compressed_cu.push(groups as u32);
        }
        Ok(Self {
            gather: Tensor::from_vec(gather, groups * factor, device)?,
            restore: Tensor::from_vec(restore, *cu.last().unwrap() as usize, device)?,
            mask: Tensor::from_vec(mask, (groups, factor), device)?,
            cu_seqlens: Tensor::from_vec(compressed_cu, cu.len(), device)?,
            groups,
            factor,
            max_s,
        })
    }

    pub fn compress(&self, h: &Tensor, score_weight: &Tensor) -> Result<Tensor> {
        let dim = h.dim(1)?;
        let grouped = index_select(h, &self.gather, 0)?;
        let logits = grouped
            .to_dtype(DType::F32)?
            .matmul(&score_weight.t()?)?
            .reshape((self.groups, self.factor))?
            .add(&self.mask)?;
        let weights = candle_nn::ops::softmax_last_dim(&logits)?
            .to_dtype(h.dtype())?
            .unsqueeze(2)?;
        grouped
            .reshape((self.groups, self.factor, dim))?
            .broadcast_mul(&weights)?
            .sum(1)
    }

    pub fn expand(&self, h: &Tensor) -> Result<Tensor> {
        index_select(h, &self.restore, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn odd_lengths_do_not_cross_sequences_and_mass_is_preserved() -> Result<()> {
        for factor in [2, 4] {
            let device = Device::Cpu;
            let plan = CompressionPlan::new(&[0, 1, 4, 9], factor, &device)?;
            let h = Tensor::from_vec((0..27).map(|x| x as f32).collect(), (9, 3), &device)?;
            let w = Tensor::zeros((1, 3), DType::F32, &device)?;
            let expanded = plan.expand(&plan.compress(&h, &w)?)?;
            for (start, len) in [(0, 1), (1, 3), (4, 5)] {
                let a = h.narrow(0, start, len)?.sum(0)?.to_vec1::<f32>()?;
                let b = expanded.narrow(0, start, len)?.sum(0)?.to_vec1::<f32>()?;
                assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 2e-5));
            }
        }
        assert!(CompressionPlan::new(&[0, 0], 2, &Device::Cpu).is_err());
        assert!(CompressionPlan::new(&[0, 2, 1], 2, &Device::Cpu).is_err());
        Ok(())
    }
}
