use core::ffi::{c_int, c_void};

extern "C" {
    pub(crate) fn candle_fp8_quantize_f16_e4m3(
        input: *const c_void,
        output: *mut c_void,
        dequant_scale: *mut f32,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub(crate) fn candle_fp8_linear_f16(
        x: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        x_scale: *const f32,
        weight_scale: *const f32,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        bias: *const c_void,
        activation: c_int,
    ) -> c_int;

    #[cfg(has_cutlass_fp8)]
    pub(crate) fn candle_cutlass_fp8_linear_bias_f16(
        x: *const c_void,
        weight_col_major: *const c_void,
        output: *mut c_void,
        row_scale: *const f32,
        col_scale: *const f32,
        bias: *const c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> c_int;

    #[cfg(has_cutlass_fp8)]
    pub(crate) fn candle_cutlass_fp8_linear_gelu_bias_f16(
        x: *const c_void,
        weight_col_major: *const c_void,
        output: *mut c_void,
        row_scale: *const f32,
        col_scale: *const f32,
        bias: *const c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> c_int;
}
