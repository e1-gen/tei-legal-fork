use anyhow::Result;
use candle::{DType, Device, Tensor};
use candle_fp8_linear::{fp8_linear, Fp8Activation, Fp8Weight};
use std::sync::Arc;

fn main() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let x = Tensor::randn(0f32, 0.5, (257, 1024), &dev)?.to_dtype(DType::F16)?;
    let w = Tensor::randn(0f32, 0.02, (1024, 1024), &dev)?.to_dtype(DType::F16)?;
    let reference = x.matmul(&w.t()?)?;
    let candidate = fp8_linear(&x, Arc::new(Fp8Weight::from_f16(&w)?), None, Fp8Activation::None)?;
    let diff = (&reference - &candidate)?.abs()?;
    let diff = diff.to_dtype(DType::F32)?;
    let max_abs = diff.max_all()?.to_scalar::<f32>()?;
    let mean_abs = diff.mean_all()?.to_scalar::<f32>()?;
    println!("max_abs={max_abs:.8} mean_abs={mean_abs:.8}");

    let bias = Tensor::randn(0f32, 0.01, 1024, &dev)?.to_dtype(DType::F16)?;
    let reference = reference.broadcast_add(&bias)?.gelu()?;
    let candidate = fp8_linear(
        &x,
        Arc::new(Fp8Weight::from_f16(&w)?),
        Some(&bias),
        Fp8Activation::Gelu,
    )?;
    let diff = (&reference - &candidate)?.abs()?.to_dtype(DType::F32)?;
    println!(
        "fused_gelu_bias_max_abs={:.8} fused_gelu_bias_mean_abs={:.8}",
        diff.max_all()?.to_scalar::<f32>()?,
        diff.mean_all()?.to_scalar::<f32>()?,
    );
    Ok(())
}
