#include "potatoforge_cuda.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr std::uint32_t ABI_VERSION = 1;
constexpr int THREADS_PER_BLOCK = 256;
thread_local char last_error[256] = "success";

void set_last_error(const char* message) {
    std::snprintf(last_error, sizeof(last_error), "%s", message);
}

int32_t invalid_argument(const char* message) {
    set_last_error(message);
    return POTATOFORGE_CUDA_INVALID_ARGUMENT;
}

int32_t cuda_status(cudaError_t error) {
    if (error == cudaSuccess) {
        set_last_error("success");
        return POTATOFORGE_CUDA_SUCCESS;
    }
    set_last_error(cudaGetErrorString(error));
    return POTATOFORGE_CUDA_LAUNCH_ERROR;
}

__device__ __forceinline__ std::int32_t sign_extend_int6(
    std::uint32_t value
) {
    return static_cast<std::int32_t>((value ^ 0x20u) - 0x20u);
}

template <bool AlignedOutput>
__global__ void unpack_int6_kernel(
    const std::uint8_t* __restrict__ packed,
    std::int8_t* __restrict__ output,
    std::uint32_t total_groups
) {
    const std::uint32_t group_index =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (group_index >= total_groups) {
        return;
    }

    const std::size_t input_offset = static_cast<std::size_t>(group_index) * 3u;
    const std::uint8_t* bytes = packed + input_offset;
    const std::uint32_t word =
        static_cast<std::uint32_t>(bytes[0]) |
        (static_cast<std::uint32_t>(bytes[1]) << 8) |
        (static_cast<std::uint32_t>(bytes[2]) << 16);

    const std::uint32_t output_word =
        static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            sign_extend_int6(word & 0x3Fu)
        )) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            sign_extend_int6((word >> 6) & 0x3Fu)
        )) << 8) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            sign_extend_int6((word >> 12) & 0x3Fu)
        )) << 16) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            sign_extend_int6((word >> 18) & 0x3Fu)
        )) << 24);

    if constexpr (AlignedOutput) {
        reinterpret_cast<std::uint32_t*>(output)[group_index] = output_word;
    } else {
        const std::size_t output_offset =
            static_cast<std::size_t>(group_index) * 4u;
        output[output_offset + 0] = static_cast<std::int8_t>(output_word);
        output[output_offset + 1] = static_cast<std::int8_t>(output_word >> 8);
        output[output_offset + 2] = static_cast<std::int8_t>(output_word >> 16);
        output[output_offset + 3] = static_cast<std::int8_t>(output_word >> 24);
    }
}

}  // namespace

extern "C" {

uint32_t POTATOFORGE_CUDA_CALL potatoforge_cuda_abi_version(void) {
    return ABI_VERSION;
}

const char* POTATOFORGE_CUDA_CALL potatoforge_cuda_last_error(void) {
    return last_error;
}

int32_t POTATOFORGE_CUDA_CALL potatoforge_noop(
    const void* input,
    void* output,
    uint32_t n,
    potatoforge_cuda_stream_t stream
) {
    (void)input;
    (void)output;
    (void)n;
    (void)stream;
    set_last_error("success");
    return POTATOFORGE_CUDA_SUCCESS;
}

int32_t POTATOFORGE_CUDA_CALL potatoforge_unpack_int6(
    const uint8_t* packed,
    int8_t* output,
    uint32_t total_groups,
    potatoforge_cuda_stream_t stream
) {
    if (packed == nullptr || output == nullptr || total_groups == 0) {
        return invalid_argument(
            "packed, output, and total_groups must be non-zero"
        );
    }

    const std::uint64_t block_count =
        (static_cast<std::uint64_t>(total_groups) + THREADS_PER_BLOCK - 1) /
        THREADS_PER_BLOCK;
    const auto blocks = static_cast<unsigned int>(block_count);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if ((reinterpret_cast<std::uintptr_t>(output) & 0x3u) == 0) {
        unpack_int6_kernel<true><<<
            blocks,
            THREADS_PER_BLOCK,
            0,
            cuda_stream
        >>>(packed, output, total_groups);
    } else {
        unpack_int6_kernel<false><<<
            blocks,
            THREADS_PER_BLOCK,
            0,
            cuda_stream
        >>>(packed, output, total_groups);
    }

    return cuda_status(cudaGetLastError());
}

}  // extern "C"
