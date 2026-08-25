#include <ATen/ATen.h>
#include <torch/library.h>

#line 1 "int6_unpack.cpp"

// The CUDA implementation lives in int6_unpack.cu.
at::Tensor unpack_int6_cuda(const at::Tensor& packed);

// Declare the operator name and its schema.
TORCH_LIBRARY(potatoforge_int6, m) {
    m.def("unpack(Tensor packed) -> Tensor");
}

// Attach the CUDA implementation to that operator.
TORCH_LIBRARY_IMPL(potatoforge_int6, CUDA, m) {
    m.impl("unpack", &unpack_int6_cuda);
}
