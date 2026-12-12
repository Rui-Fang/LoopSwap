#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int MAX_E = 512;

__global__ void align_small_kernel(
    const int32_t* __restrict__ flat,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_out,
    int m,
    int size,
    int num_blocks,
    int num_experts,
    int block_size
) {
    __shared__ int32_t counts[MAX_E];
    __shared__ int32_t offsets[MAX_E];
    __shared__ int32_t cur[MAX_E];

    const int tid = threadIdx.x;
    const int nthr = blockDim.x;

    // 1. Initialize shared counts and output sorted_ids / expert_ids
    for (int e = tid; e < num_experts; e += nthr) {
        counts[e] = 0;
        cur[e] = 0;
    }
    for (int i = tid; i < size; i += nthr) {
        sorted_ids[i] = m;
    }
    for (int b = tid; b < num_blocks; b += nthr) {
        expert_ids[b] = 0;
    }
    __syncthreads();

    // 2. Count occurrences of valid experts
    for (int i = tid; i < m; i += nthr) {
        int32_t e = flat[i];
        if (e >= 0 && e < num_experts) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    // 3. Prefix sum padded counts (serial in thread 0: num_experts <= 512 in SMEM)
    if (tid == 0) {
        int32_t acc = 0;
        for (int e = 0; e < num_experts; ++e) {
            offsets[e] = acc;
            int32_t c = counts[e];
            if (c > 0) {
                acc += ((c + block_size - 1) / block_size) * block_size;
            }
        }
        total_out[0] = acc;
    }
    __syncthreads();

    // 4. Fill expert_ids per block
    for (int e = tid; e < num_experts; e += nthr) {
        int32_t c = counts[e];
        if (c > 0) {
            int32_t first = offsets[e] / block_size;
            int32_t nb = (c + block_size - 1) / block_size;
            for (int k = 0; k < nb; ++k) {
                expert_ids[first + k] = e;
            }
        }
    }

    // 5. Place rows in exact ascending row order (identical to Triton cumsum order)
    if (tid == 0) {
        for (int i = 0; i < m; ++i) {
            int32_t e = flat[i];
            if (e >= 0 && e < num_experts) {
                int32_t pos = offsets[e] + cur[e]++;
                sorted_ids[pos] = i;
            }
        }
    }
}
}  // namespace

extern "C" int paged_align_small(
    const int32_t* flat,
    int32_t* sorted_ids,
    int32_t* expert_ids,
    int32_t* total_out,
    int m,
    int size,
    int num_blocks,
    int num_experts,
    int block_size,
    cudaStream_t stream
) {
    if (num_experts > MAX_E || m < 0) return static_cast<int>(cudaErrorInvalidValue);
    align_small_kernel<<<1, 256, 0, stream>>>(
        flat, sorted_ids, expert_ids, total_out,
        m, size, num_blocks, num_experts, block_size
    );
    return static_cast<int>(cudaGetLastError());
}
