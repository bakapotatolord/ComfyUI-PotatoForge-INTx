#include "potatoforge_cuda.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr std::uint32_t ABI_VERSION = 3;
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

template <int Bits>
__device__ __forceinline__ std::int32_t sign_extend(
    std::uint32_t value
) {
    constexpr std::uint32_t sign_bit = 1u << (Bits - 1);
    return static_cast<std::int32_t>((value ^ sign_bit) - sign_bit);
}

template <bool AlignedOutput>
__global__ void unpack_int7_kernel(
    const std::uint8_t* __restrict__ packed,
    std::int8_t* __restrict__ output,
    std::uint32_t total_groups
) {
    const std::uint32_t group_index =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (group_index >= total_groups) {
        return;
    }

    const std::size_t input_offset = static_cast<std::size_t>(group_index) * 7u;
    const std::uint8_t* bytes = packed + input_offset;
    const std::uint64_t word =
        static_cast<std::uint64_t>(bytes[0]) |
        (static_cast<std::uint64_t>(bytes[1]) << 8) |
        (static_cast<std::uint64_t>(bytes[2]) << 16) |
        (static_cast<std::uint64_t>(bytes[3]) << 24) |
        (static_cast<std::uint64_t>(bytes[4]) << 32) |
        (static_cast<std::uint64_t>(bytes[5]) << 40) |
        (static_cast<std::uint64_t>(bytes[6]) << 48);

    std::uint64_t output_word = 0;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<7>(static_cast<std::uint32_t>(word & 0x7Fu))
    ));
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<7>(static_cast<std::uint32_t>((word >> 7) & 0x7Fu))
    )) << 8;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<7>(static_cast<std::uint32_t>((word >> 14) & 0x7Fu))
    )) << 16;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<7>(static_cast<std::uint32_t>((word >> 21) & 0x7Fu))
    )) << 24;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<7>(static_cast<std::uint32_t>((word >> 28) & 0x7Fu))
    )) << 32;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<7>(static_cast<std::uint32_t>((word >> 35) & 0x7Fu))
    )) << 40;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<7>(static_cast<std::uint32_t>((word >> 42) & 0x7Fu))
    )) << 48;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<7>(static_cast<std::uint32_t>((word >> 49) & 0x7Fu))
    )) << 56;

    if constexpr (AlignedOutput) {
        const std::size_t output_word_index =
            static_cast<std::size_t>(group_index) * 2u;
        auto* output_words = reinterpret_cast<std::uint32_t*>(output);
        output_words[output_word_index] = static_cast<std::uint32_t>(output_word);
        output_words[output_word_index + 1] =
            static_cast<std::uint32_t>(output_word >> 32);
    } else {
        const std::size_t output_offset =
            static_cast<std::size_t>(group_index) * 8u;
        output[output_offset + 0] = static_cast<std::int8_t>(output_word);
        output[output_offset + 1] = static_cast<std::int8_t>(output_word >> 8);
        output[output_offset + 2] = static_cast<std::int8_t>(output_word >> 16);
        output[output_offset + 3] = static_cast<std::int8_t>(output_word >> 24);
        output[output_offset + 4] = static_cast<std::int8_t>(output_word >> 32);
        output[output_offset + 5] = static_cast<std::int8_t>(output_word >> 40);
        output[output_offset + 6] = static_cast<std::int8_t>(output_word >> 48);
        output[output_offset + 7] = static_cast<std::int8_t>(output_word >> 56);
    }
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
            sign_extend<6>(word & 0x3Fu)
        )) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            sign_extend<6>((word >> 6) & 0x3Fu)
        )) << 8) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            sign_extend<6>((word >> 12) & 0x3Fu)
        )) << 16) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            sign_extend<6>((word >> 18) & 0x3Fu)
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

template <bool AlignedOutput>
__global__ void unpack_int5_kernel(
    const std::uint8_t* __restrict__ packed,
    std::int8_t* __restrict__ output,
    std::uint32_t total_groups
) {
    const std::uint32_t group_index =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (group_index >= total_groups) {
        return;
    }

    const std::size_t input_offset = static_cast<std::size_t>(group_index) * 5u;
    const std::uint8_t* bytes = packed + input_offset;
    const std::uint64_t word =
        static_cast<std::uint64_t>(bytes[0]) |
        (static_cast<std::uint64_t>(bytes[1]) << 8) |
        (static_cast<std::uint64_t>(bytes[2]) << 16) |
        (static_cast<std::uint64_t>(bytes[3]) << 24) |
        (static_cast<std::uint64_t>(bytes[4]) << 32);

    std::uint64_t output_word = 0;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<5>(static_cast<std::uint32_t>(word & 0x1Fu))
    ));
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<5>(static_cast<std::uint32_t>((word >> 5) & 0x1Fu))
    )) << 8;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<5>(static_cast<std::uint32_t>((word >> 10) & 0x1Fu))
    )) << 16;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<5>(static_cast<std::uint32_t>((word >> 15) & 0x1Fu))
    )) << 24;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<5>(static_cast<std::uint32_t>((word >> 20) & 0x1Fu))
    )) << 32;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<5>(static_cast<std::uint32_t>((word >> 25) & 0x1Fu))
    )) << 40;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<5>(static_cast<std::uint32_t>((word >> 30) & 0x1Fu))
    )) << 48;
    output_word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(
        sign_extend<5>(static_cast<std::uint32_t>((word >> 35) & 0x1Fu))
    )) << 56;

    if constexpr (AlignedOutput) {
        const std::size_t output_word_index =
            static_cast<std::size_t>(group_index) * 2u;
        auto* output_words = reinterpret_cast<std::uint32_t*>(output);
        output_words[output_word_index] = static_cast<std::uint32_t>(output_word);
        output_words[output_word_index + 1] =
            static_cast<std::uint32_t>(output_word >> 32);
    } else {
        const std::size_t output_offset =
            static_cast<std::size_t>(group_index) * 8u;
        output[output_offset + 0] = static_cast<std::int8_t>(output_word);
        output[output_offset + 1] = static_cast<std::int8_t>(output_word >> 8);
        output[output_offset + 2] = static_cast<std::int8_t>(output_word >> 16);
        output[output_offset + 3] = static_cast<std::int8_t>(output_word >> 24);
        output[output_offset + 4] = static_cast<std::int8_t>(output_word >> 32);
        output[output_offset + 5] = static_cast<std::int8_t>(output_word >> 40);
        output[output_offset + 6] = static_cast<std::int8_t>(output_word >> 48);
        output[output_offset + 7] = static_cast<std::int8_t>(output_word >> 56);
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

int32_t POTATOFORGE_CUDA_CALL potatoforge_unpack_int7(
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
        unpack_int7_kernel<true><<<
            blocks,
            THREADS_PER_BLOCK,
            0,
            cuda_stream
        >>>(packed, output, total_groups);
    } else {
        unpack_int7_kernel<false><<<
            blocks,
            THREADS_PER_BLOCK,
            0,
            cuda_stream
        >>>(packed, output, total_groups);
    }

    return cuda_status(cudaGetLastError());
}

int32_t POTATOFORGE_CUDA_CALL potatoforge_unpack_int5(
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
        unpack_int5_kernel<true><<<
            blocks,
            THREADS_PER_BLOCK,
            0,
            cuda_stream
        >>>(packed, output, total_groups);
    } else {
        unpack_int5_kernel<false><<<
            blocks,
            THREADS_PER_BLOCK,
            0,
            cuda_stream
        >>>(packed, output, total_groups);
    }

    return cuda_status(cudaGetLastError());
}

}  // extern "C"
