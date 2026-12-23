#include <cuda_runtime.h>
#include <cstring>

#include "flash.h"
#include "flash_fwd_launch_template.h"
#include "tile_size.h"

extern "C" int candle_fa3_varlen_f16_hdim64(
    const void *q,
    const void *k,
    const void *v,
    void *out,
    void *softmax_lse,
    const int *cu_seqlens_q,
    const int *cu_seqlens_k,
    int *scheduler_metadata,
    int total_q,
    int total_k,
    int batch,
    int heads,
    int max_seqlen_q,
    int max_seqlen_k,
    float softmax_scale,
    int q_row_stride,
    int k_row_stride,
    int v_row_stride,
    void *stream_ptr) {
  if (!q || !k || !v || !out || !softmax_lse || !cu_seqlens_q ||
      !cu_seqlens_k || !scheduler_metadata || batch <= 0 || heads <= 0 ||
      q_row_stride <= 0 || k_row_stride <= 0 || v_row_stride <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  Flash_fwd_params params;
  std::memset(&params, 0, sizeof(params));
  params.q_ptr = const_cast<void *>(q);
  params.k_ptr = const_cast<void *>(k);
  params.v_ptr = const_cast<void *>(v);
  params.o_ptr = out;
  params.softmax_lse_ptr = softmax_lse;
  params.q_row_stride = q_row_stride;
  params.k_row_stride = k_row_stride;
  params.v_row_stride = v_row_stride;
  params.o_row_stride = heads * 64;
  params.q_head_stride = 64;
  params.k_head_stride = 64;
  params.v_head_stride = 64;
  params.o_head_stride = 64;
  params.v_dim_stride = 1;
  params.b = batch;
  params.h = heads;
  params.h_k = heads;
  params.seqlen_q = max_seqlen_q;
  params.seqlen_k = max_seqlen_k;
  params.seqlen_q_rounded = ((max_seqlen_q + 127) / 128) * 128;
  params.seqlen_k_rounded = ((max_seqlen_k + 127) / 128) * 128;
  params.d = 64;
  params.dv = 64;
  params.d_rounded = 64;
  params.dv_rounded = 64;
  params.total_q = total_q;
  params.total_k = total_k;
  params.scale_softmax = softmax_scale;
  params.p_dropout = 1.0f;
  params.p_dropout_in_uint8_t = 255;
  params.rp_dropout = 1.0f;
  params.window_size_left = max_seqlen_k - 1;
  params.window_size_right = max_seqlen_q - 1;
  params.cu_seqlens_q = const_cast<int *>(cu_seqlens_q);
  params.cu_seqlens_k = const_cast<int *>(cu_seqlens_k);
  params.is_bf16 = false;
  params.is_e4m3 = false;
  params.is_causal = false;
  params.is_local = false;
  params.arch = 90;
  params.num_sm = 132;
  params.num_splits = 1;
  params.pack_gqa = false;
  params.prepare_varlen_pdl = batch <= 992;
  params.varlen_sort_batches = true;
  params.head_swizzle = false;

  const int batch_rounded = ((batch + 3) / 4) * 4;
  params.num_splits_dynamic_ptr = scheduler_metadata;
  params.num_m_blocks_ptr = scheduler_metadata + batch_rounded;
  params.varlen_batch_idx_ptr = scheduler_metadata + 2 * batch_rounded;
  params.tile_count_semaphore = scheduler_metadata + 3 * batch_rounded;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto tile = tile_size_fwd_sm90(64, 64, false, false, 2, false, false, false);
  prepare_varlen_num_blocks(params, stream, false, std::get<0>(tile),
                            std::get<1>(tile), false);
  auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) return static_cast<int>(status);

  run_mha_fwd_<90, cutlass::half_t, 64, 64, false, false, false, false>(params, stream);
  return static_cast<int>(cudaPeekAtLastError());
}
