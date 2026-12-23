#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <mutex>
#include <memory>
#include <unordered_map>

__global__ void quant_f16_e4m3_rows_kernel(
    const __half *x, __nv_fp8_e4m3 *y, float *dequant_scale,
    int rows, int cols) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  float local = 0.0f;
  const bool vectorized = (cols & 1) == 0;
  const int width = vectorized ? cols / 2 : cols;
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    if (vectorized) {
      const float2 value = __half22float2(reinterpret_cast<const __half2 *>(x)[size_t(row) * width + col]);
      local = fmaxf(local, fmaxf(fabsf(value.x), fabsf(value.y)));
    } else {
      local = fmaxf(local, fabsf(__half2float(x[size_t(row) * cols + col])));
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1)
    local = fmaxf(local, __shfl_down_sync(0xffffffff, local, offset));
  __shared__ float warp_max[8];
  __shared__ float dq_shared;
  if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = local;
  __syncthreads();
  if (threadIdx.x < 32) {
    float value = threadIdx.x < (blockDim.x >> 5) ? warp_max[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1)
      value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    if (threadIdx.x == 0) {
      dq_shared = value > 0.0f ? value / 448.0f : 1.0f;
      dequant_scale[row] = dq_shared;
    }
  }
  __syncthreads();
  const float dq = dq_shared;
  const float qscale = 1.0f / dq;
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    if (vectorized) {
      const size_t index = size_t(row) * width + col;
      float2 value = __half22float2(reinterpret_cast<const __half2 *>(x)[index]);
      value.x *= qscale; value.y *= qscale;
      reinterpret_cast<__nv_fp8x2_e4m3 *>(y)[index] = __nv_fp8x2_e4m3(value);
    } else {
      const size_t index = size_t(row) * cols + col;
      y[index] = __nv_fp8_e4m3(__half2float(x[index]) * qscale);
    }
  }
}

// BGE-M3 linears only consume K=1024 or K=4096. Retain each row's values in
// registers across the amax reduction, avoiding the second global-memory read
// in the generic two-pass kernel.
template <int Half2PerThread>
__global__ void quant_f16_e4m3_rows_fixed_kernel(
    const __half2 *x, __nv_fp8x2_e4m3 *y, float *dequant_scale, int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int Threads = 256;
  constexpr int Width = Threads * Half2PerThread;
  float2 values[Half2PerThread];
  float local = 0.0f;
#pragma unroll
  for (int item = 0; item < Half2PerThread; ++item) {
    const int col = threadIdx.x + item * Threads;
    values[item] = __half22float2(x[size_t(row) * Width + col]);
    local = fmaxf(local, fmaxf(fabsf(values[item].x), fabsf(values[item].y)));
  }
  for (int offset = 16; offset > 0; offset >>= 1)
    local = fmaxf(local, __shfl_down_sync(0xffffffff, local, offset));
  __shared__ float warp_max[8];
  __shared__ float qscale_shared;
  if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = local;
  __syncthreads();
  if (threadIdx.x < 32) {
    float value = threadIdx.x < 8 ? warp_max[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1)
      value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    if (threadIdx.x == 0) {
      const float dq = value > 0.0f ? value / 448.0f : 1.0f;
      dequant_scale[row] = dq;
      qscale_shared = 1.0f / dq;
    }
  }
  __syncthreads();
  const float qscale = qscale_shared;
#pragma unroll
  for (int item = 0; item < Half2PerThread; ++item) {
    const int col = threadIdx.x + item * Threads;
    values[item].x *= qscale;
    values[item].y *= qscale;
    y[size_t(row) * Width + col] = __nv_fp8x2_e4m3(values[item]);
  }
}

extern "C" int candle_fp8_quantize_f16_e4m3(
    const void *input, void *output, float *dequant_scale,
    int rows, int cols, void *stream_ptr) {
  if (!input || !output || !dequant_scale || rows <= 0 || cols <= 0)
    return int(cudaErrorInvalidValue);
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const int threads = 256;
  if (cols == 1024) {
    quant_f16_e4m3_rows_fixed_kernel<2><<<rows, threads, 0, stream>>>(
        static_cast<const __half2 *>(input),
        static_cast<__nv_fp8x2_e4m3 *>(output), dequant_scale, rows);
  } else if (cols == 4096) {
    quant_f16_e4m3_rows_fixed_kernel<8><<<rows, threads, 0, stream>>>(
        static_cast<const __half2 *>(input),
        static_cast<__nv_fp8x2_e4m3 *>(output), dequant_scale, rows);
  } else {
    quant_f16_e4m3_rows_kernel<<<rows, threads, 0, stream>>>(
        static_cast<const __half *>(input), static_cast<__nv_fp8_e4m3 *>(output),
        dequant_scale, rows, cols);
  }
  return int(cudaPeekAtLastError());
}

static cublasStatus_t set_row_major(cublasLtMatrixLayout_t layout) {
  cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
  return cublasLtMatrixLayoutSetAttribute(
      layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
}

static cublasLtHandle_t fp8_handle = nullptr;
static cublasStatus_t fp8_handle_status = CUBLAS_STATUS_NOT_INITIALIZED;
static std::once_flag fp8_handle_once;

static cublasStatus_t get_fp8_handle(cublasLtHandle_t *handle) {
  std::call_once(fp8_handle_once, []() {
    fp8_handle_status = cublasLtCreate(&fp8_handle);
  });
  *handle = fp8_handle;
  return fp8_handle_status;
}

__device__ __forceinline__ float gelu_tanh(float x) {
  constexpr float kBeta = 0.7978845608028654f;
  constexpr float kKappa = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(kBeta * (x + kKappa * x * x * x)));
}

__global__ void bias_activation_f16x2_kernel(
    __half2 *output, const __half2 *bias, int m, int n2, int activation) {
  for (int row = blockIdx.y; row < m; row += gridDim.y) {
    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < n2;
         col += blockDim.x * gridDim.x) {
      const size_t index = size_t(row) * n2 + col;
      float2 value = __half22float2(output[index]);
      if (bias) {
        const float2 b = __half22float2(bias[col]);
        value.x += b.x; value.y += b.y;
      }
      if (activation == 1) {
        value.x = gelu_tanh(value.x); value.y = gelu_tanh(value.y);
      } else if (activation == 2) {
        value.x = fmaxf(value.x, 0.0f); value.y = fmaxf(value.y, 0.0f);
      }
      output[index] = __floats2half2_rn(value.x, value.y);
    }
  }
}

struct MatmulPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
  cublasLtMatmulHeuristicResult_t heuristic{};
  bool native_bias = false;
  ~MatmulPlan() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (d) cublasLtMatrixLayoutDestroy(d);
  }
};

struct MatmulKey {
  int m, n, k;
  bool native_bias;
  bool operator==(const MatmulKey &other) const {
    return m == other.m && n == other.n && k == other.k &&
           native_bias == other.native_bias;
  }
};

struct MatmulKeyHash {
  size_t operator()(const MatmulKey &key) const {
    size_t h = static_cast<uint32_t>(key.m);
    h = h * 0x9e3779b1u + static_cast<uint32_t>(key.n);
    h = h * 0x9e3779b1u + static_cast<uint32_t>(key.k);
    h = h * 0x9e3779b1u + static_cast<uint32_t>(key.native_bias);
    return h;
  }
};

static std::mutex plan_mutex;
static std::unordered_map<MatmulKey, std::unique_ptr<MatmulPlan>, MatmulKeyHash> plan_cache;

static cublasStatus_t create_plan(cublasLtHandle_t handle, int m, int n, int k,
                                  size_t workspace_bytes,
                                  const float *x_scale, const float *weight_scale,
                                  const void *bias, bool native_bias,
                                  MatmulPlan *plan) {
  cublasStatus_t st;
  cublasOperation_t trans_b = CUBLAS_OP_T;
  cublasLtMatmulMatrixScale_t outer_scale = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
  cublasLtMatmulPreference_t pref = nullptr;
  int returned = 0;
#define PLAN_CHECK(call) do { st = (call); if (st != CUBLAS_STATUS_SUCCESS) goto done; } while (0)
  PLAN_CHECK(cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  PLAN_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB,
                                           &trans_b, sizeof(trans_b)));
  PLAN_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                           &outer_scale, sizeof(outer_scale)));
  PLAN_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                           &outer_scale, sizeof(outer_scale)));
  PLAN_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                           &x_scale, sizeof(x_scale)));
  PLAN_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                           &weight_scale, sizeof(weight_scale)));
  if (native_bias) {
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    PLAN_CHECK(cublasLtMatmulDescSetAttribute(
        plan->op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    PLAN_CHECK(cublasLtMatmulDescSetAttribute(
        plan->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  }
  PLAN_CHECK(cublasLtMatrixLayoutCreate(&plan->a, CUDA_R_8F_E4M3, m, k, k));
  PLAN_CHECK(cublasLtMatrixLayoutCreate(&plan->b, CUDA_R_8F_E4M3, n, k, k));
  PLAN_CHECK(cublasLtMatrixLayoutCreate(&plan->c, CUDA_R_16F, m, n, n));
  PLAN_CHECK(cublasLtMatrixLayoutCreate(&plan->d, CUDA_R_16F, m, n, n));
  PLAN_CHECK(set_row_major(plan->a)); PLAN_CHECK(set_row_major(plan->b));
  PLAN_CHECK(set_row_major(plan->c)); PLAN_CHECK(set_row_major(plan->d));
  PLAN_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  PLAN_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      &workspace_bytes, sizeof(workspace_bytes)));
  PLAN_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, plan->op, plan->a, plan->b,
                                            plan->c, plan->d, pref, 1,
                                            &plan->heuristic, &returned));
  if (returned == 0) st = CUBLAS_STATUS_NOT_SUPPORTED;
  if (st == CUBLAS_STATUS_SUCCESS) plan->native_bias = native_bias;
done:
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  return st;
#undef PLAN_CHECK
}

extern "C" int candle_fp8_linear_f16(
    const void *x, const void *weight, void *output,
    const float *x_scale, const float *weight_scale,
    int m, int n, int k, void *stream_ptr,
    void *workspace, size_t workspace_bytes,
    const void *bias, int activation) {
  if (!x || !weight || !output || !x_scale || !weight_scale ||
      m <= 0 || n <= 0 || k <= 0) return int(CUBLAS_STATUS_INVALID_VALUE);

  cublasLtHandle_t handle = nullptr;
  float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = get_fp8_handle(&handle);
  if (st != CUBLAS_STATUS_SUCCESS) return int(st);
  {
    std::lock_guard<std::mutex> lock(plan_mutex);
    static const bool try_native_bias = []() {
      const char *value = std::getenv("TEI_CANDLE_FP8_NATIVE_BIAS");
      return value && value[0] == '1' && value[1] == '\0';
    }();
    bool native_bias = try_native_bias && bias && activation == 0;
    MatmulKey key{m, n, k, native_bias};
    auto found = plan_cache.find(key);
    if (found == plan_cache.end()) {
      auto candidate = std::make_unique<MatmulPlan>();
      st = create_plan(handle, m, n, k, workspace_bytes,
                       x_scale, weight_scale, bias, native_bias, candidate.get());
      if (st != CUBLAS_STATUS_SUCCESS && native_bias) {
        native_bias = false;
        key.native_bias = false;
        found = plan_cache.find(key);
        if (found == plan_cache.end()) {
          candidate = std::make_unique<MatmulPlan>();
          st = create_plan(handle, m, n, k, workspace_bytes,
                           x_scale, weight_scale, bias, false, candidate.get());
        }
      }
      if (found == plan_cache.end()) {
        if (st != CUBLAS_STATUS_SUCCESS) return int(st);
        found = plan_cache.emplace(key, std::move(candidate)).first;
      }
    }
    MatmulPlan *plan = found->second.get();
    st = cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                       &x_scale, sizeof(x_scale));
    if (st != CUBLAS_STATUS_SUCCESS) return int(st);
    st = cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                       &weight_scale, sizeof(weight_scale));
    if (st != CUBLAS_STATUS_SUCCESS) return int(st);
    if (plan->native_bias) {
      st = cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                         &bias, sizeof(bias));
      if (st != CUBLAS_STATUS_SUCCESS) return int(st);
    }
    st = cublasLtMatmul(handle, plan->op, &alpha, x, plan->a, weight, plan->b,
                       &beta, output, plan->c, output, plan->d,
                       &plan->heuristic.algo, workspace, workspace_bytes,
                       reinterpret_cast<cudaStream_t>(stream_ptr));
    if (st != CUBLAS_STATUS_SUCCESS) return int(st);
  }
  bool bias_done_in_matmul = false;
  {
    static const bool try_native_bias = []() {
      const char *value = std::getenv("TEI_CANDLE_FP8_NATIVE_BIAS");
      return value && value[0] == '1' && value[1] == '\0';
    }();
    if (try_native_bias && bias && activation == 0) {
      std::lock_guard<std::mutex> lock(plan_mutex);
      auto found = plan_cache.find(MatmulKey{m, n, k, true});
      bias_done_in_matmul = found != plan_cache.end() && found->second->native_bias;
    }
  }
  if ((bias && !bias_done_in_matmul) || activation != 0) {
    if ((n & 1) != 0) return int(CUBLAS_STATUS_NOT_SUPPORTED);
    const int threads = 256;
    const int n2 = n / 2;
    const int blocks_x = std::min(32, (n2 + threads - 1) / threads);
    const int blocks_y = std::min(m, 65535);
    bias_activation_f16x2_kernel<<<dim3(blocks_x, blocks_y), threads, 0,
        reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
            static_cast<__half2 *>(output), static_cast<const __half2 *>(bias),
            m, n2, activation);
    if (cudaPeekAtLastError() != cudaSuccess) {
      st = CUBLAS_STATUS_EXECUTION_FAILED;
      return int(CUBLAS_STATUS_EXECUTION_FAILED);
    }
  }
  return int(st);
}
