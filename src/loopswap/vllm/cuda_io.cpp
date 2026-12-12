// All buffers and the events are owned by Python and remain live until DMA completes.
#include <array>
#include <cstddef>
#include <cuda_runtime_api.h>

struct PageTensor {
    const char* host;
    char* device;
    size_t host_stride;
    size_t device_stride;
    size_t size;
};

extern "C" int paged_read_packet(void* host, const void* device, size_t bytes,
                                 cudaStream_t stream, cudaEvent_t ready) {
    auto status = cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return status;
    status = cudaEventRecord(ready, stream);
    if (status != cudaSuccess) return status;
    // This is the causal GPU-to-host boundary for the routing decision.
    return cudaEventSynchronize(ready);
}

extern "C" int paged_copy_pages(const PageTensor* tensors, int fields,
        const int* actions, int count, int layer, int* contents, int capacity,
        cudaStream_t stream, int* copied) {
    constexpr int max_pages = 128, max_fields = 8;
    if (count < 0 || count > max_pages || fields < 1 || fields > max_fields)
        return cudaErrorInvalidValue;
    std::array<void*, max_pages * max_fields> dst;
    std::array<const void*, max_pages * max_fields> src;
    std::array<size_t, max_pages * max_fields> bytes;
    // Last use of a GPU slot is ordered by the caller's stream event.
    std::array<int, max_pages> experts, slots;
    int pages = 0, n = 0;
    for (int k = 0; k < count; ++k) {
        const int expert = actions[2*k], slot = actions[2*k+1];
        if (expert < 0 || expert >= max_pages || slot < 0 || slot >= capacity)
            return cudaErrorInvalidValue;
        if (contents[slot] == layer * max_pages + expert) continue;
        experts[pages] = expert;
        slots[pages++] = slot;
        for (int i = 0; i < fields; ++i) {
            const auto& tensor = tensors[i];
            src[n] = tensor.host + expert * tensor.host_stride;
            dst[n] = tensor.device + slot * tensor.device_stride;
            bytes[n++] = tensor.size;
        }
    }
    *copied = pages;
    if (!n) return cudaSuccess;
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t first = 0;
    const auto status = cudaMemcpyBatchAsync(dst.data(), src.data(), bytes.data(), n,
                                             &attr, &first, 1, stream);
    if (status != cudaSuccess) return status;
    for (int k = 0; k < pages; ++k) contents[slots[k]] = layer * max_pages + experts[k];
    return cudaSuccess;
}

extern "C" const char* paged_cuda_error(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}
