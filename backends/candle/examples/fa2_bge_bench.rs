use anyhow::Result;
use candle::{DType, Device, Tensor};
use candle_flash_attn::flash_attn_varlen;
use serde_json::json;
use std::time::Instant;

const HEADS: usize = 16;
const HEAD_DIM: usize = 64;

fn profile(name: &str, batch: usize, low: usize, high: usize, device: &Device) -> Result<serde_json::Value> {
    let lengths: Vec<usize> = (0..batch).map(|i| low + (i * 7919 % (high - low + 1))).collect();
    let mut cumulative = Vec::with_capacity(batch + 1);
    cumulative.push(0u32);
    for length in &lengths {
        cumulative.push(cumulative.last().copied().unwrap() + *length as u32);
    }
    let total = *cumulative.last().unwrap() as usize;
    let seqlens = Tensor::from_vec(cumulative, batch + 1, device)?;
    let q = Tensor::randn(0f32, 1f32, (total, HEADS, HEAD_DIM), device)?.to_dtype(DType::F16)?;
    let k = Tensor::randn(0f32, 1f32, (total, HEADS, HEAD_DIM), device)?.to_dtype(DType::F16)?;
    let v = Tensor::randn(0f32, 1f32, (total, HEADS, HEAD_DIM), device)?.to_dtype(DType::F16)?;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let forward = || flash_attn_varlen(&q, &k, &v, &seqlens, &seqlens, high, high, scale, false);
    for _ in 0..10 { let _ = forward()?; }
    device.synchronize()?;
    let mut samples = Vec::new();
    for _ in 0..5 {
        let started = Instant::now();
        for _ in 0..100 { let _ = forward()?; }
        device.synchronize()?;
        samples.push(started.elapsed().as_secs_f64() * 10.0);
    }
    samples.sort_by(f64::total_cmp);
    let median_ms = samples[2];
    Ok(json!({
        "name": name, "batch": batch, "min_length": low, "max_length": high,
        "total_tokens": total, "heads": HEADS, "head_dim": HEAD_DIM,
        "milliseconds_per_layer": samples, "median_milliseconds_per_layer": median_ms,
        "estimated_24_layer_seconds": median_ms * 24.0 / 1000.0,
        "attention_tokens_per_second": total as f64 / (median_ms / 1000.0)
    }))
}

fn main() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let started = Instant::now();
    let profiles = [
        profile("short", 1024, 32, 96, &device)?,
        profile("medium", 512, 97, 192, &device)?,
        profile("long", 256, 193, 384, &device)?,
        profile("very_long", 128, 385, 768, &device)?,
    ];
    println!("{}", serde_json::to_string(&json!({
        "schema": "mybase-candle-flash-attn2-bge-microbench-v1",
        "dtype": "float16", "gpu": "NVIDIA H100 80GB HBM3",
        "profiles": profiles, "wall_seconds": started.elapsed().as_secs_f64()
    }))?);
    Ok(())
}
