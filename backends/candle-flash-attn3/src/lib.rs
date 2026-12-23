mod ffi;

use candle::backend::BackendStorage;
use candle::cuda_backend::cudarc::driver::{DevicePtr, DeviceSlice};
use candle::cuda_backend::WrapErr;
use candle::{CpuStorage, DType, Layout, Result, Shape, Tensor};
use half::f16;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

struct FlashAttn3Scratch {
    lse: candle::cuda_backend::cudarc::driver::CudaSlice<f32>,
    metadata: candle::cuda_backend::cudarc::driver::CudaSlice<u32>,
}

// FA3 uses LSE and scheduler metadata only as temporary storage. Reallocating
// both tensors for every encoder layer forces thousands of CUDA allocator
// operations during a corpus pass. All launches for a Candle device are
// ordered on its owning stream, so a grow-only scratch buffer is safe to reuse.
static FA3_SCRATCH: OnceLock<Mutex<HashMap<usize, FlashAttn3Scratch>>> = OnceLock::new();

struct FlashAttn3VarLen {
    seqlens_q: Tensor,
    seqlens_k: Tensor,
    max_seqlen_q: usize,
    max_seqlen_k: usize,
    softmax_scale: f32,
}

impl FlashAttn3VarLen {
    fn cuda_fwd_f16(
        &self,
        q: &candle::CudaStorage,
        q_l: &Layout,
        k: &candle::CudaStorage,
        k_l: &Layout,
        v: &candle::CudaStorage,
        v_l: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        let (total_q, heads, head_dim) = q_l.shape().dims3()?;
        let (total_k, k_heads, k_dim) = k_l.shape().dims3()?;
        if q.dtype() != DType::F16 || k.dtype() != DType::F16 || v.dtype() != DType::F16 {
            candle::bail!("FA3 BGE backend currently requires F16 Q/K/V")
        }
        if head_dim != 64 || k_dim != 64 || heads != k_heads {
            candle::bail!("FA3 BGE backend requires equal Q/K/V heads and head_dim=64")
        }
        let q_stride = q_l.stride();
        let k_stride = k_l.stride();
        let v_stride = v_l.stride();
        if q_stride[1..] != [64, 1]
            || k_stride[1..] != [64, 1]
            || v_stride[1..] != [64, 1]
        {
            candle::bail!("FA3 BGE backend requires contiguous head/dimension axes")
        }

        let (seq_q_storage, seq_q_layout) = self.seqlens_q.storage_and_layout();
        let (seq_k_storage, seq_k_layout) = self.seqlens_k.storage_and_layout();
        let seq_q = match &*seq_q_storage {
            candle::Storage::Cuda(v) => v.as_cuda_slice::<u32>()?,
            _ => candle::bail!("FA3 cu_seqlens_q must be on CUDA"),
        };
        let seq_k = match &*seq_k_storage {
            candle::Storage::Cuda(v) => v.as_cuda_slice::<u32>()?,
            _ => candle::bail!("FA3 cu_seqlens_k must be on CUDA"),
        };
        let seq_q_len = seq_q_layout.shape().dims1()?;
        if seq_q_len < 2 {
            candle::bail!("FA3 cu_seqlens must contain at least two entries")
        }
        let batch = seq_q_len - 1;
        if seq_k_layout.shape().dims1()? != batch + 1 {
            candle::bail!("FA3 Q/K cu_seqlens length mismatch")
        }

        let dev = q.device();
        let q = q.as_cuda_slice::<f16>()?.slice(q_l.start_offset()..);
        let k = k.as_cuda_slice::<f16>()?.slice(k_l.start_offset()..);
        let v = v.as_cuda_slice::<f16>()?.slice(v_l.start_offset()..);
        let seq_q = seq_q.slice(seq_q_layout.start_offset()..);
        let seq_k = seq_k.slice(seq_k_layout.start_offset()..);
        let out = unsafe { dev.alloc::<f16>(total_q * heads * 64) }.w()?;
        let batch_rounded = (batch + 3) / 4 * 4;
        let stream = *dev.cu_stream() as *mut _;
        let stream_key = stream as usize;
        let lse_len = total_q * heads;
        let metadata_len = 3 * batch_rounded + 1;
        let mut scratch_guard = FA3_SCRATCH
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .map_err(|_| candle::Error::Msg("FA3 scratch mutex poisoned".into()))?;
        let replace = scratch_guard
            .get(&stream_key)
            .map(|scratch| scratch.lse.len() < lse_len || scratch.metadata.len() < metadata_len)
            .unwrap_or(true);
        if replace {
            scratch_guard.insert(stream_key, FlashAttn3Scratch {
                lse: unsafe { dev.alloc::<f32>(lse_len) }.w()?,
                metadata: unsafe { dev.alloc::<u32>(metadata_len) }.w()?,
            });
        }
        let scratch = scratch_guard.get_mut(&stream_key).expect("FA3 scratch initialized");

        let status = unsafe {
            ffi::candle_fa3_varlen_f16_hdim64(
                *q.device_ptr() as *const _,
                *k.device_ptr() as *const _,
                *v.device_ptr() as *const _,
                *out.device_ptr() as *mut _,
                *scratch.lse.device_ptr() as *mut _,
                *seq_q.device_ptr() as *const i32,
                *seq_k.device_ptr() as *const i32,
                *scratch.metadata.device_ptr() as *mut i32,
                total_q as i32,
                total_k as i32,
                batch as i32,
                heads as i32,
                self.max_seqlen_q as i32,
                self.max_seqlen_k as i32,
                self.softmax_scale,
                q_stride[0] as i32,
                k_stride[0] as i32,
                v_stride[0] as i32,
                stream,
            )
        };
        if status != 0 {
            candle::bail!("FA3 CUDA launch failed with cudaError_t={status}")
        }
        Ok((candle::CudaStorage::wrap_cuda_slice(out, dev.clone()), q_l.shape().clone()))
    }
}

impl candle::CustomOp3 for FlashAttn3VarLen {
    fn name(&self) -> &'static str { "flash-attn3-varlen-bge-h100" }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle::bail!("FA3 BGE backend is CUDA/Hopper only")
    }
    fn cuda_fwd(&self, q: &candle::CudaStorage, q_l: &Layout, k: &candle::CudaStorage, k_l: &Layout, v: &candle::CudaStorage, v_l: &Layout) -> Result<(candle::CudaStorage, Shape)> {
        self.cuda_fwd_f16(q, q_l, k, k_l, v, v_l)
    }
}

pub fn flash_attn3_varlen_bge(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    seqlens_q: &Tensor,
    seqlens_k: &Tensor,
    max_seqlen_q: usize,
    max_seqlen_k: usize,
    softmax_scale: f32,
) -> Result<Tensor> {
    let op = FlashAttn3VarLen {
        seqlens_q: seqlens_q.clone(),
        seqlens_k: seqlens_k.clone(),
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
    };
    q.apply_op3(k, v, op)
}
