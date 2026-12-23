mod ffi;

use candle::backend::BackendStorage;
use candle::cuda_backend::cudarc::driver::{DevicePtr, DeviceSlice};
use candle::cuda_backend::WrapErr;
use candle::{DType, Layout, Result, Shape, Tensor};
use half::f16;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Debug)]
struct Fp8Scratch {
    activation: candle::cuda_backend::cudarc::driver::CudaSlice<u8>,
    scale: candle::cuda_backend::cudarc::driver::CudaSlice<f32>,
    workspace: candle::cuda_backend::cudarc::driver::CudaSlice<u8>,
}

static FP8_SCRATCH: OnceLock<Mutex<HashMap<usize, Fp8Scratch>>> = OnceLock::new();

/// First production building block for Hopper FP8 BGE-M3 linears.
///
/// Weights are quantized once by `Fp8Weight::from_f16`; activations are
/// dynamically scaled on the owning Candle stream.  The matmul emits F16 so
/// LayerNorm/attention/residuals can remain in the reference precision.
#[derive(Debug)]
pub struct Fp8Weight {
    data: candle::cuda_backend::cudarc::driver::CudaSlice<u8>,
    scale: candle::cuda_backend::cudarc::driver::CudaSlice<f32>,
    rows: usize,
    cols: usize,
    device: candle::CudaDevice,
}

#[derive(Clone, Copy, Debug)]
pub enum Fp8Activation {
    None = 0,
    Gelu = 1,
    Relu = 2,
}

unsafe impl Send for Fp8Weight {}
unsafe impl Sync for Fp8Weight {}

impl Fp8Weight {
    pub fn from_f16(weight: &Tensor) -> Result<Self> {
        let (rows, cols) = weight.dims2()?;
        if weight.dtype() != DType::F16 || !weight.is_contiguous() {
            candle::bail!("FP8 weight must be contiguous F16")
        }
        let (storage, layout) = weight.storage_and_layout();
        let storage = match &*storage {
            candle::Storage::Cuda(v) => v,
            _ => candle::bail!("FP8 weight must be CUDA resident"),
        };
        let input = storage.as_cuda_slice::<f16>()?.slice(layout.start_offset()..);
        let device = storage.device().clone();
        let mut data = unsafe { device.alloc::<u8>(rows * cols) }.w()?;
        let mut scale = unsafe { device.alloc::<f32>(rows) }.w()?;
        let status = unsafe {
            ffi::candle_fp8_quantize_f16_e4m3(
                *input.device_ptr() as *const _,
                *data.device_ptr() as *mut _,
                *scale.device_ptr() as *mut f32,
                rows as i32,
                cols as i32,
                *device.cu_stream() as *mut _,
            )
        };
        if status != 0 {
            candle::bail!("FP8 weight quantization failed with cudaError_t={status}")
        }
        Ok(Self { data, scale, rows, cols, device })
    }
}

struct Fp8LinearOp {
    weight: Arc<Fp8Weight>,
    bias: Option<Tensor>,
    activation: Fp8Activation,
}

impl candle::CustomOp1 for Fp8LinearOp {
    fn name(&self) -> &'static str { "h100-fp8-linear" }

    fn cpu_fwd(&self, _: &candle::CpuStorage, _: &Layout) -> Result<(candle::CpuStorage, Shape)> {
        candle::bail!("H100 FP8 linear is CUDA only")
    }

    fn cuda_fwd(&self, x: &candle::CudaStorage, layout: &Layout) -> Result<(candle::CudaStorage, Shape)> {
        if x.dtype() != DType::F16 || !layout.is_contiguous() {
            candle::bail!("H100 FP8 linear input must be contiguous F16")
        }
        let dims = layout.shape().dims();
        if dims.is_empty() || *dims.last().unwrap() != self.weight.cols {
            candle::bail!("H100 FP8 linear input dimension mismatch")
        }
        let m = dims[..dims.len() - 1].iter().product::<usize>();
        let n = self.weight.rows;
        let k = self.weight.cols;
        let device = x.device();
        let input = x.as_cuda_slice::<f16>()?.slice(layout.start_offset()..);
        let bias_ptr = if let Some(bias) = &self.bias {
            if bias.dtype() != DType::F16 || bias.dims1()? != n || !bias.is_contiguous() {
                candle::bail!("H100 FP8 linear bias must be contiguous F16 with N elements")
            }
            let (storage, bias_layout) = bias.storage_and_layout();
            let storage = match &*storage {
                candle::Storage::Cuda(v) => v,
                _ => candle::bail!("H100 FP8 linear bias must be CUDA resident"),
            };
            let slice = storage.as_cuda_slice::<f16>()?.slice(bias_layout.start_offset()..);
            *slice.device_ptr() as *const _
        } else {
            core::ptr::null()
        };
        let mut output = unsafe { device.alloc::<f16>(m * n) }.w()?;
        let stream = *device.cu_stream() as *mut _;

        // The activation quantization buffer and cuBLASLt workspace are safe
        // to reuse because every operation is enqueued on the same owning
        // Candle stream. Keeping them process-persistent avoids cudaMalloc/
        // cudaFree synchronization in every Linear invocation.
        let stream_key = stream as usize;
        let mut scratch_guard = FP8_SCRATCH
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .map_err(|_| candle::Error::Msg("FP8 scratch mutex poisoned".into()))?;
        let replace = scratch_guard
            .get(&stream_key)
            .map(|s| s.activation.len() < m * k || s.scale.len() < m)
            .unwrap_or(true);
        if replace {
            scratch_guard.insert(stream_key, Fp8Scratch {
                activation: unsafe { device.alloc::<u8>(m * k) }.w()?,
                scale: unsafe { device.alloc::<f32>(m) }.w()?,
                workspace: unsafe { device.alloc::<u8>(32 * 1024 * 1024) }.w()?,
            });
        }
        let scratch = scratch_guard.get_mut(&stream_key).expect("FP8 scratch initialized");

        let status = unsafe {
            ffi::candle_fp8_quantize_f16_e4m3(
                *input.device_ptr() as *const _,
                *scratch.activation.device_ptr() as *mut _,
                *scratch.scale.device_ptr() as *mut f32,
                m as i32,
                k as i32,
                stream,
            )
        };
        if status != 0 {
            candle::bail!("FP8 activation quantization failed with cudaError_t={status}")
        }
        #[cfg(has_cutlass_fp8)]
        let use_cutlass = std::env::var("TEI_CANDLE_FP8_CUTLASS").as_deref() == Ok("1")
            && bias_ptr != core::ptr::null()
            && matches!(self.activation, Fp8Activation::None | Fp8Activation::Gelu);
        #[cfg(not(has_cutlass_fp8))]
        let use_cutlass = false;

        #[cfg(has_cutlass_fp8)]
        let status = if use_cutlass && matches!(self.activation, Fp8Activation::Gelu) {
            unsafe {
                ffi::candle_cutlass_fp8_linear_gelu_bias_f16(
                    *scratch.activation.device_ptr() as *const _,
                    *self.weight.data.device_ptr() as *const _,
                    *output.device_ptr() as *mut _,
                    *scratch.scale.device_ptr() as *const f32,
                    *self.weight.scale.device_ptr() as *const f32,
                    bias_ptr,
                    m as i32,
                    n as i32,
                    k as i32,
                    stream,
                    *scratch.workspace.device_ptr() as *mut _,
                    scratch.workspace.len(),
                )
            }
        } else if use_cutlass {
            unsafe {
                ffi::candle_cutlass_fp8_linear_bias_f16(
                    *scratch.activation.device_ptr() as *const _,
                    // CUTLASS B is logically KxN column-major; the identical
                    // physical byte order is our quantized N x K row-major weight.
                    *self.weight.data.device_ptr() as *const _,
                    *output.device_ptr() as *mut _,
                    *scratch.scale.device_ptr() as *const f32,
                    *self.weight.scale.device_ptr() as *const f32,
                    bias_ptr,
                    m as i32,
                    n as i32,
                    k as i32,
                    stream,
                    *scratch.workspace.device_ptr() as *mut _,
                    scratch.workspace.len(),
                )
            }
        } else {
            unsafe {
                ffi::candle_fp8_linear_f16(
                    *scratch.activation.device_ptr() as *const _,
                    *self.weight.data.device_ptr() as *const _,
                    *output.device_ptr() as *mut _,
                    *scratch.scale.device_ptr() as *const f32,
                    *self.weight.scale.device_ptr() as *const f32,
                    m as i32,
                    n as i32,
                    k as i32,
                    stream,
                    *scratch.workspace.device_ptr() as *mut _,
                    scratch.workspace.len(),
                    bias_ptr,
                    self.activation as i32,
                )
            }
        };
        #[cfg(not(has_cutlass_fp8))]
        let status = unsafe {
            ffi::candle_fp8_linear_f16(
                *scratch.activation.device_ptr() as *const _,
                *self.weight.data.device_ptr() as *const _,
                *output.device_ptr() as *mut _,
                *scratch.scale.device_ptr() as *const f32,
                *self.weight.scale.device_ptr() as *const f32,
                m as i32,
                n as i32,
                k as i32,
                stream,
                *scratch.workspace.device_ptr() as *mut _,
                scratch.workspace.len(),
                bias_ptr,
                self.activation as i32,
            )
        };
        if status != 0 {
            candle::bail!("FP8 matmul failed with backend status={status} (cutlass={use_cutlass})")
        }

        let mut out_dims = dims.to_vec();
        *out_dims.last_mut().unwrap() = n;
        Ok((candle::CudaStorage::wrap_cuda_slice(output, device.clone()), Shape::from(out_dims)))
    }
}

pub fn fp8_linear(
    x: &Tensor,
    weight: Arc<Fp8Weight>,
    bias: Option<&Tensor>,
    activation: Fp8Activation,
) -> Result<Tensor> {
    x.apply_op1(Fp8LinearOp { weight, bias: bias.cloned(), activation })
}
