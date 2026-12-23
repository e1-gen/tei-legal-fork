use crate::layers::cublaslt::get_cublas_lt_wrapper;
use candle::{Device, Result, Tensor};
use serde::Deserialize;
#[cfg(feature = "fp8")]
use std::sync::Arc;

#[derive(Debug, Deserialize, PartialEq, Clone)]
#[serde(rename_all = "lowercase")]
pub enum HiddenAct {
    // NOTE: `GeluErf` is excluded due to incompatibility with cuBLASLt, as only GeLU + tanh
    // approximation is implemented due to efficiency, so GeLU is standardized to tanh approx. with
    // slight numerical deviation from GeLU erf (neglible on inference quality)
    #[serde(alias = "gelu_new", alias = "gelu_pytorch_tanh")]
    Gelu,
    Relu,
    Silu,
    Swiglu,
    Tanh,
}

impl HiddenAct {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Gelu => x.gelu(),
            Self::Relu => x.relu(),
            Self::Silu => x.silu(),
            Self::Swiglu => candle_nn::ops::swiglu(x),
            Self::Tanh => x.tanh(),
        }
    }
}

#[derive(Debug)]
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
    act: Option<HiddenAct>,
    #[cfg(feature = "fp8")]
    fp8_weight: Option<Arc<candle_fp8_linear::Fp8Weight>>,
    span: tracing::Span,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>, act: Option<HiddenAct>) -> Self {
        let span = tracing::span!(tracing::Level::TRACE, "linear");

        #[cfg(feature = "fp8")]
        let fp8_shape_selected = weight
            .dims2()
            .map(|(out_features, in_features)| match std::env::var("TEI_CANDLE_FP8_POLICY")
                .as_deref()
                .unwrap_or("all")
            {
                "all" => true,
                // BERT QKV and the expanding FFN projection. These have enough
                // output work to amortize dynamic activation quantization.
                "expansion" => out_features > in_features,
                "ffn-expansion" => out_features >= 4096 && in_features <= 1024,
                "qkv" => out_features == 3072 && in_features == 1024,
                "non-contraction" => out_features >= in_features,
                policy => {
                    tracing::warn!(policy, "unknown TEI_CANDLE_FP8_POLICY; disabling FP8");
                    false
                }
            })
            .unwrap_or(false);
        #[cfg(feature = "fp8")]
        let fp8_weight = if std::env::var("TEI_CANDLE_FP8").as_deref() == Ok("1")
            && fp8_shape_selected
            && matches!(weight.device(), Device::Cuda(_))
            && weight.dtype() == candle::DType::F16
            && weight.is_contiguous()
        {
            match candle_fp8_linear::Fp8Weight::from_f16(&weight) {
                Ok(w) => Some(Arc::new(w)),
                Err(err) => {
                    tracing::warn!(%err, "FP8 weight preparation failed; using reference linear");
                    None
                }
            }
        } else {
            None
        };

        Self {
            weight,
            bias,
            act,
            #[cfg(feature = "fp8")]
            fp8_weight,
            span,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();

        #[cfg(feature = "fp8")]
        if let Some(weight) = &self.fp8_weight {
            let fused_activation = match &self.act {
                Some(HiddenAct::Gelu) => candle_fp8_linear::Fp8Activation::Gelu,
                Some(HiddenAct::Relu) => candle_fp8_linear::Fp8Activation::Relu,
                _ => candle_fp8_linear::Fp8Activation::None,
            };
            let x = candle_fp8_linear::fp8_linear(
                &x.contiguous()?, weight.clone(), self.bias.as_ref(), fused_activation,
            )?;
            return match &self.act {
                Some(HiddenAct::Gelu | HiddenAct::Relu) | None => Ok(x),
                Some(act) => act.forward(&x),
            };
        }

        #[allow(unused)]
        if let (Device::Cuda(_), Some(cublaslt)) = (x.device(), get_cublas_lt_wrapper()) {
            match x.dims() {
                &[bsize, _, _] => cublaslt.batch_matmul(
                    &self.weight.broadcast_left(bsize)?,
                    x,
                    None,
                    None,
                    None,
                    self.bias.as_ref(),
                    self.act.clone(),
                ),
                _ => cublaslt.matmul(
                    &self.weight,
                    x,
                    None,
                    None,
                    None,
                    self.bias.as_ref(),
                    self.act.clone(),
                ),
            }
        } else {
            let (x, w) = match x.dims() {
                &[bsize, _, _] => (x, self.weight.broadcast_left(bsize)?.t()?),
                // Metal devices require contiguous tensors for 2D matrix multiplication apparently
                _ if matches!(x.device(), Device::Metal(_)) => (&x.contiguous()?, self.weight.t()?),
                _ => (x, self.weight.t()?),
            };
            let x = x.matmul(&w)?;

            let x = match &self.bias {
                None => Ok(x),
                Some(bias) => x.broadcast_add(bias),
            }?;

            if let Some(act) = &self.act {
                match act {
                    HiddenAct::Gelu => x.gelu(),
                    HiddenAct::Relu => x.relu(),
                    HiddenAct::Silu => x.silu(),
                    HiddenAct::Swiglu => candle_nn::ops::swiglu(&x),
                    HiddenAct::Tanh => x.tanh(),
                }
            } else {
                Ok(x)
            }
        }
    }
}
