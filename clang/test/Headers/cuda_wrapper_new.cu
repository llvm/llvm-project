// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -fcuda-is-device -std=c++26 \
// RUN:   -internal-isystem %S/../../lib/Headers/cuda_wrappers \
// RUN:   -internal-isystem %S/Inputs/include -fsyntax-only \
// RUN:   -D_LIBCPP_VERSION=230000 -D_LIBCPP_STD_VER=26 -DQUALIFIER=constexpr %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -fcuda-is-device -std=c++26 \
// RUN:   -internal-isystem %S/../../lib/Headers/cuda_wrappers \
// RUN:   -internal-isystem %S/Inputs/include -fsyntax-only \
// RUN:   -D_LIBCPP_VERSION=220000 -D_LIBCPP_STD_VER=26 -DQUALIFIER=inline %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -fcuda-is-device -std=c++23 \
// RUN:   -internal-isystem %S/../../lib/Headers/cuda_wrappers \
// RUN:   -internal-isystem %S/Inputs/include -fsyntax-only \
// RUN:   -D_LIBCPP_VERSION=230000 -D_LIBCPP_STD_VER=23 -DQUALIFIER=inline %s

#define __device__ __attribute__((device))
__device__ void *malloc(__SIZE_TYPE__);
__device__ void free(void *);

QUALIFIER void operator delete(void *, void *) noexcept {}
QUALIFIER void operator delete[](void *, void *) noexcept {}

#include <new>

__device__ void test(void *p) {
  ::operator delete(p, p);
  ::operator delete[](p, p);
}
