// RUN: %clang_cc1 -verify -fopenmp -triple x86_64-unknown-linux -fopenmp-targets=spirv64-intel -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp -triple spirv64-intel -fopenmp-targets=spirv64-intel -fexperimental-abi-lowering -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s

// expected-no-diagnostics

// CHECK-LABEL: define weak_odr protected spir_kernel void @__omp_offloading_{{.*}}_main_l{{[0-9]+}}(
// CHECK-SAME:     i64 noundef [[FP:%.*]],
// CHECK:          [[FPP:%.*]] = inttoptr i64 [[FP]] to ptr addrspace(9)
// CHECK:          store ptr addrspace(9) [[FPP]],
// CHECK:          call spir_func addrspace(9) ptr addrspace(9) @__llvm_omp_indirect_call_lookup(
// CHECK-LABEL: define weak_odr protected spir_kernel void @__omp_offloading_{{.*}}_main_l{{[0-9]+}}(
// CHECK-SAME:     i64 noundef [[FP:%.*]],
// CHECK:          [[FPP:%.*]] = inttoptr i64 [[FP]] to ptr addrspace(9)
// CHECK:          store ptr addrspace(9) [[FPP]],
// CHECK:          call spir_func addrspace(9) ptr addrspace(9) @__llvm_omp_indirect_call_lookup(

#pragma omp declare target indirect
int f(int x) { return -x; }
#pragma omp end declare target

int (*gfp)(int) = f;

int main() {
  int (*fp)(int) = f;
  int r1, r2;

#pragma omp target map(from : r1) firstprivate(fp)
  r1 = fp(5);

#pragma omp target map(from : r2)
  r2 = gfp(5);

  return r1 + r2;
}
