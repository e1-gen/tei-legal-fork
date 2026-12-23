use core::ffi::{c_float, c_int, c_void};

extern "C" {
    pub(crate) fn candle_fa3_varlen_f16_hdim64(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        softmax_lse: *mut c_void,
        cu_seqlens_q: *const c_int,
        cu_seqlens_k: *const c_int,
        scheduler_metadata: *mut c_int,
        total_q: c_int,
        total_k: c_int,
        batch: c_int,
        heads: c_int,
        max_seqlen_q: c_int,
        max_seqlen_k: c_int,
        softmax_scale: c_float,
        q_row_stride: c_int,
        k_row_stride: c_int,
        v_row_stride: c_int,
        stream: *mut c_void,
    ) -> c_int;
}
