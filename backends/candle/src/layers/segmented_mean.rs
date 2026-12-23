//! Opt-in packed mean pooling, preserving Candle's FP16 reduction tree.
use candle::{DType, Device, Result, Tensor};

pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TEI_CANDLE_SEGMENTED_MEAN").as_deref() == Ok("1"))
}

/// None means unsupported: caller retains its original mean-pooling path.
pub fn try_forward(input: &Tensor, offsets: &[u32], pooled: &[u32]) -> Result<Option<Tensor>> {
    if !matches!(input.device(), Device::Cuda(_)) || input.dtype() != DType::F16
        || !input.is_contiguous() {
        return Ok(None);
    }
    let (tokens, dimension) = input.dims2()?;
    if offsets.len() < 2 || offsets[0] != 0 || offsets.last().copied() != Some(tokens as u32)
        || tokens > u32::MAX as usize || offsets.windows(2).any(|w| w[0] >= w[1]) {
        candle::bail!("invalid segmented mean offsets");
    }
    if pooled.iter().any(|&i| i as usize >= offsets.len() - 1) {
        candle::bail!("invalid segmented mean pooled index");
    }
    if dimension == 0 || dimension > 4096 || pooled.is_empty() || pooled.len() > 65535
        || pooled.iter().any(|&i| offsets[i as usize + 1] - offsets[i as usize] > 512) {
        return Ok(None);
    }
    let mut segments = Vec::with_capacity(pooled.len() * 3);
    for &i in pooled {
        let i = i as usize;
        let length = offsets[i + 1] - offsets[i];
        let scale = half::f16::from_f64(1.0 / length as f64).to_bits();
        segments.extend_from_slice(&[offsets[i], length, scale as u32]);
    }
    #[cfg(feature = "cuda")]
    {
        let segments = Tensor::from_vec(segments, (pooled.len(), 3), input.device())?;
        Ok(Some(input.apply_op1_no_bwd(&SegmentedMean { segments, rows: pooled.len() })?))
    }
    #[cfg(not(feature = "cuda"))]
    Ok(None)
}

#[cfg(feature = "cuda")]
struct SegmentedMean { segments: Tensor, rows: usize }

#[cfg(feature = "cuda")]
impl candle::CustomOp1 for SegmentedMean {
    fn name(&self) -> &'static str { "segmented-mean-f16" }
    fn cpu_fwd(&self, _: &candle::CpuStorage, _: &candle::Layout) -> Result<(candle::CpuStorage, candle::Shape)> {
        candle::bail!("segmented mean requires CUDA")
    }
    fn cuda_fwd(&self, storage: &candle::CudaStorage, layout: &candle::Layout) -> Result<(candle::CudaStorage, candle::Shape)> {
        use candle::backend::BackendStorage;
        use candle::cuda_backend::{WrapErr, cudarc::driver::{LaunchAsync, LaunchConfig}};
        let (_, dimension) = layout.shape().dims2()?;
        let dev = storage.device();
        let input = storage.as_cuda_slice::<half::f16>()?.slice(layout.start_offset()..);
        let (meta, _) = self.segments.storage_and_layout();
        let meta = match &*meta {
            candle::Storage::Cuda(s) => s.as_cuda_slice::<u32>()?,
            _ => candle::bail!("segmented mean metadata requires CUDA"),
        };
        let output = unsafe { dev.alloc::<half::f16>(self.rows * dimension) }.w()?;
        let function = dev.get_or_load_func("segmented_mean_f16", include_str!(concat!(env!("OUT_DIR"), "/segmented_mean.ptx")))?;
        let config = LaunchConfig { grid_dim: (dimension.div_ceil(32) as u32, self.rows as u32, 1),
            block_dim: (32, 8, 1), shared_mem_bytes: 0 };
        unsafe { function.launch(config, (&input, meta, &output, dimension as u32)) }.w()?;
        Ok((candle::CudaStorage::wrap_cuda_slice(output, dev.clone()), (self.rows, dimension).into()))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    fn reference(input: &Tensor, offsets: &[u32], rows: &[u32]) -> Result<Tensor> {
        let values: Result<Vec<_>> = rows.iter().map(|&i| {
            let start = offsets[i as usize];
            let length = offsets[i as usize + 1] - start;
            input.narrow(0, start as usize, length as usize)?.sum_keepdim(0)? / length as f64
        }).collect();
        Tensor::cat(&values?, 0)
    }
    fn check(lengths: &[u32], rows: &[u32], dimension: usize, extreme: bool) -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let mut offsets = vec![0];
        for &length in lengths { offsets.push(offsets.last().unwrap() + length); }
        let tokens = *offsets.last().unwrap() as usize;
        let values: Vec<half::f16> = (0..tokens * dimension).map(|i| {
            let v = if extreme { match (i / dimension) % 4 { 0 => 60000., 1 => -60000., 2 => 0.00006103515625, _ => -0.00006103515625 } }
                else { ((i * 37 % 211) as f32 - 105.) / 32. };
            half::f16::from_f32(v)
        }).collect();
        let input = Tensor::from_vec(values, (tokens, dimension), &dev)?;
        let old = reference(&input, &offsets, rows)?.to_vec2::<half::f16>()?;
        let new = try_forward(&input, &offsets, rows)?.unwrap().to_vec2::<half::f16>()?;
        for (a,b) in old.iter().flatten().zip(new.iter().flatten()) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{a:?} != {b:?}");
        }
        Ok(())
    }
    #[test]
    fn segmented_mean_variable_subset_exact() -> Result<()> {
        check(&[1, 2, 3, 7, 31, 32, 33, 127, 255, 511, 512], &[10, 0, 7, 2, 10, 9, 1], 384, false)?;
        check(&[1], &[0], 384, false)?;
        check(&[3, 512], &[1, 0], 37, false)
    }
    #[test]
    fn segmented_mean_cancellation_exact() -> Result<()> {
        check(&[1, 7, 128, 511, 512], &[4, 0, 1, 3, 2], 384, true)
    }
    #[test]
    fn segmented_mean_fallback_validation() -> Result<()> {
        let cpu = Tensor::zeros((3,384), DType::F16, &Device::Cpu)?;
        assert!(try_forward(&cpu, &[0,3], &[0])?.is_none());
        let dev = Device::new_cuda(0)?;
        let x = Tensor::zeros((513,384), DType::F16, &dev)?;
        assert!(try_forward(&x, &[0,513], &[0])?.is_none());
        assert!(try_forward(&x.to_dtype(DType::F32)?, &[0,513], &[0])?.is_none());
        assert!(try_forward(&x, &[0,3], &[0]).is_err());
        assert!(try_forward(&x, &[0,513], &[1]).is_err());
        assert!(try_forward(&x, &[0,0,513], &[0]).is_err());
        Ok(())
    }
    #[test]
    fn segmented_mean_microbenchmark() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let mut offsets = vec![0];
        for i in 0..128 { offsets.push(offsets.last().unwrap() + 32 + (i * 17 % 481)); }
        let tokens = *offsets.last().unwrap() as usize;
        let rows: Vec<u32> = (0..128).collect();
        let input = Tensor::ones((tokens,384), DType::F16, &dev)?;
        for _ in 0..3 { reference(&input,&offsets,&rows)?; try_forward(&input,&offsets,&rows)?; }
        dev.synchronize()?;
        for repeat in 0..3 {
            let order = if repeat % 2 == 0 { [false,true] } else { [true,false] };
            for fast in order {
                dev.synchronize()?;
                let started = std::time::Instant::now();
                for _ in 0..10 {
                    if fast { try_forward(&input,&offsets,&rows)?.unwrap(); }
                    else { reference(&input,&offsets,&rows)?; }
                }
                dev.synchronize()?;
                println!("POOL_MICRO {}", serde_json::json!({"fast":fast,"repeat":repeat,"iterations":10,"rows":128,"tokens":tokens,"seconds":started.elapsed().as_secs_f64()}));
            }
        }
        Ok(())
    }
}
