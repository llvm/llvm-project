// RUN: %clang_cc1 -std=c++20 -fsycl-is-device -triple spirv64-amd-amdhsa -fclangir -fclangir-call-conv-lowering -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c++20 -fsycl-is-device -triple spirv64-amd-amdhsa -fclangir -fclangir-call-conv-lowering -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c++20 -fsycl-is-device -triple spirv64-amd-amdhsa -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// Checks that AMDGCN SPIR-V passes a generic pointer kernel argument as a
// CrossWorkgroup pointer in any device compile, not only in HIP.

template <typename KernelName, typename... Ts>
void sycl_kernel_launch(const char *, Ts...) {}

template <typename KernelName, typename KernelType>
[[clang::sycl_kernel_entry_point(KernelName)]]
void kernel_single_task(KernelType kf) { kf(); }

struct KN;
struct PtrFunctor {
  int *p;
  void operator()() const { *p = 1; }
};

void test(int *p) { kernel_single_task<KN>(PtrFunctor{p}); }

// CIR: cir.func {{.*}}@_ZTS2KN(%arg0: !cir.ptr<!void, target_address_space(1)>{{.*}}cc(spir_kernel)
// LLVM: define {{.*}}spir_kernel void @_ZTS2KN(ptr addrspace(1) %{{.*}})
