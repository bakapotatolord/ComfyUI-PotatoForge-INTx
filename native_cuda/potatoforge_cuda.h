#ifndef POTATOFORGE_CUDA_H
#define POTATOFORGE_CUDA_H

#include <stdint.h>

#ifdef _WIN32
#define POTATOFORGE_CUDA_API __declspec(dllexport)
#define POTATOFORGE_CUDA_CALL __cdecl
#else
#define POTATOFORGE_CUDA_API __attribute__((visibility("default")))
#define POTATOFORGE_CUDA_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void* potatoforge_cuda_stream_t;

enum PotatoForgeCudaStatus {
    POTATOFORGE_CUDA_SUCCESS = 0,
    POTATOFORGE_CUDA_INVALID_ARGUMENT = 1,
    POTATOFORGE_CUDA_LAUNCH_ERROR = 2,
};

POTATOFORGE_CUDA_API uint32_t POTATOFORGE_CUDA_CALL
potatoforge_cuda_abi_version(void);

POTATOFORGE_CUDA_API const char* POTATOFORGE_CUDA_CALL
potatoforge_cuda_last_error(void);

POTATOFORGE_CUDA_API int32_t POTATOFORGE_CUDA_CALL
potatoforge_unpack_int5(
    const uint8_t* packed,
    int8_t* output,
    uint32_t total_groups,
    potatoforge_cuda_stream_t stream
);

POTATOFORGE_CUDA_API int32_t POTATOFORGE_CUDA_CALL
potatoforge_unpack_int6(
    const uint8_t* packed,
    int8_t* output,
    uint32_t total_groups,
    potatoforge_cuda_stream_t stream
);

POTATOFORGE_CUDA_API int32_t POTATOFORGE_CUDA_CALL
potatoforge_unpack_int7(
    const uint8_t* packed,
    int8_t* output,
    uint32_t total_groups,
    potatoforge_cuda_stream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
