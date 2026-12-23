#include <cuda_fp16.h>
#include <stdint.h>

// Match Candle fast_sum's FP16 power-of-two reduction and FP16 affine scale.
// One block owns a sequence and 32 adjacent features; no inter-block atomics.
extern "C" __global__ void segmented_mean_f16(
    const __half* input, const uint32_t* segments, __half* output,
    const uint32_t dimension) {
    const uint32_t row = blockIdx.y;
    const uint32_t start = segments[3 * row];
    const uint32_t length = segments[3 * row + 1];
    const __half scale = __ushort_as_half((unsigned short)segments[3 * row + 2]);
    const uint32_t feature = blockIdx.x * 32 + threadIdx.x;
    uint32_t width = 1;
    while (width < length) width <<= 1;
    __shared__ __half values[512 * 32];
    for (uint32_t t = threadIdx.y; t < width; t += 8) {
        // Candle initializes to +0 before adding the first element.
        __half v = __float2half(0.0f);
        if (t < length && feature < dimension)
            v = __hadd(v, input[((size_t)start + t) * dimension + feature]);
        values[t * 32 + threadIdx.x] = v;
    }
    for (uint32_t s = width / 2; s > 0; s >>= 1) {
        __syncthreads();
        for (uint32_t t = threadIdx.y; t < s; t += 8)
            values[t * 32 + threadIdx.x] = __hadd(values[t * 32 + threadIdx.x],
                                                 values[(t + s) * 32 + threadIdx.x]);
    }
    __syncthreads();
    if (threadIdx.y == 0 && feature < dimension)
        output[(size_t)row * dimension + feature] =
            __hadd(__hmul(values[threadIdx.x], scale), __float2half(0.0f));
}
