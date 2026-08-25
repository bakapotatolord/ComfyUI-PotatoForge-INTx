#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#line 1 "int6_unpack.cu"

namespace {

__device__ __forceinline__ std::int32_t sign_extend_int6(
    std::uint32_t value
) {
    return static_cast<std::int32_t>((value ^ 0x20u) - 0x20u);
}

__global__ void unpack_int6_kernel(
    const std::uint8_t* __restrict__ packed,
    std::uint32_t* __restrict__ output,
    std::uint32_t total_groups
) {
    const std::uint32_t group_index =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (group_index >= total_groups) {
        return;
    }

    const std::uint8_t* bytes = packed + group_index * 3u;
    const std::uint32_t word =
        static_cast<std::uint32_t>(bytes[0]) |
        (static_cast<std::uint32_t>(bytes[1]) << 8) |
        (static_cast<std::uint32_t>(bytes[2]) << 16);

    const std::int32_t v0 = sign_extend_int6(word & 0x3Fu);
    const std::int32_t v1 = sign_extend_int6((word >> 6) & 0x3Fu);
    const std::int32_t v2 = sign_extend_int6((word >> 12) & 0x3Fu);
    const std::int32_t v3 = sign_extend_int6((word >> 18) & 0x3Fu);

    output[group_index] =
        static_cast<std::uint32_t>(static_cast<std::uint8_t>(v0)) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v1)) << 8) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v2)) << 16) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v3)) << 24);
}

}  // namespace

at::Tensor unpack_int6_cuda(const at::Tensor& packed) {
    TORCH_CHECK(packed.is_cuda(), "packed INT6 input must be on CUDA");
    TORCH_CHECK(
        packed.scalar_type() == at::kByte,
        "packed INT6 input must use torch.uint8"
    );
    TORCH_CHECK(packed.dim() == 2, "packed INT6 input must be rank 2");
    TORCH_CHECK(packed.is_contiguous(), "packed INT6 input must be contiguous");
    TORCH_CHECK(packed.size(0) > 0, "packed INT6 input must have rows");
    TORCH_CHECK(
        packed.size(1) > 0 && packed.size(1) % 3 == 0,
        "packed INT6 width must be a positive multiple of 3"
    );

    const std::int64_t out_features = packed.size(0);
    const std::int64_t groups_per_row = packed.size(1) / 3;
    const std::int64_t in_features = groups_per_row * 4;

    const std::int64_t total_groups_64 =
        packed.size(0) * groups_per_row;
    TORCH_CHECK(
        total_groups_64 <= std::numeric_limits<std::uint32_t>::max(),
        "packed INT6 tensor is too large for the optimized CUDA decoder"
    );
    const auto total_groups =
        static_cast<std::uint32_t>(total_groups_64);

    auto output = at::empty(
        {out_features, in_features},
        packed.options().dtype(at::kChar)
    );

    constexpr int threads = 256;
    const unsigned int blocks =
        static_cast<unsigned int>(
            (total_groups_64 + threads - 1) / threads
        );
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(packed.device().index()).stream();

    unpack_int6_kernel<<<blocks, threads, 0, stream>>>(
        packed.data_ptr<std::uint8_t>(),
        reinterpret_cast<std::uint32_t*>(
            output.data_ptr<std::int8_t>()
        ),
        total_groups
    );
    const cudaError_t error = cudaGetLastError();
    TORCH_CHECK(
        error == cudaSuccess,
        "INT6 unpack kernel launch failed: ",
        cudaGetErrorString(error)
    );
    return output;
}
