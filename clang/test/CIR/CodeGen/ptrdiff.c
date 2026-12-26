// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -fclangir -emit-cir %s -o - | FileCheck --check-prefix=WRAP-CIR %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -fclangir -emit-llvm %s -o - | FileCheck --check-prefix=WRAP-LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -emit-llvm %s -o - | FileCheck --check-prefix=WRAP-LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

int addrcmp(const void* a, const void* b) {
  // CIR-LABEL: addrcmp
  // CIR: %[[R:.*]] = cir.ptr_diff {{.*}} no_provenance :
  // CIR: cir.cast integral %[[R]] : !s64i -> !s32i

  // LLVM-LABEL: define dso_local i32 @addrcmp(
  // LLVM: %[[PTR_A:.*]] = ptrtoaddr ptr {{.*}} to i64
  // LLVM: %[[PTR_B:.*]] = ptrtoaddr ptr {{.*}} to i64
  // LLVM: %[[SUB:.*]] = sub i64 %[[PTR_A]], %[[PTR_B]]
  // LLVM-NOT: sdiv
  // LLVM: trunc i64 %[[SUB]] to i32
  return *(const void**)a - *(const void**)b;
}

unsigned long long test_ptr_diff(int *a, int* b) {
  // CIR-LABEL: test_ptr_diff
  // CIR: %[[D:.*]] = cir.ptr_diff {{.*}} no_provenance : !cir.ptr<!s32i> -> !s64i
  // CIR: %[[U:.*]] = cir.cast integral %[[D]] : !s64i -> !u64i
  // CIR: cir.return {{.*}} : !u64i

  // LLVM-LABEL: define dso_local i64 @test_ptr_diff(
  // LLVM: %[[IA:.*]] = ptrtoaddr ptr %{{.*}} to i64
  // LLVM: %[[IB:.*]] = ptrtoaddr ptr %{{.*}} to i64
  // LLVM: %[[SUB:.*]] = sub i64 %[[IA]], %[[IB]]
  // LLVM: %[[Q:.*]] = sdiv exact i64 %[[SUB]], 4
  // LLVM: ret i64 %[[Q]]
  return a - b;
}

typedef int __attribute__((address_space(270))) addr32_int;

long diff_addr32(addr32_int *a, addr32_int *b) {
  // CIR-LABEL: cir.func {{.*}} @diff_addr32(
  // CIR: cir.ptr_diff %{{[^,]+}}, %{{[^ ]+}} no_provenance :
  // WRAP-CIR-LABEL: cir.func {{.*}} @diff_addr32(
  // WRAP-CIR: cir.ptr_diff %{{[^,]+}}, %{{[^ ]+}} :

  // LLVM-LABEL: define dso_local i64 @diff_addr32(
  // LLVM-DAG: %[[ADDR_A:.*]] = ptrtoaddr ptr addrspace(270) %{{.*}} to i32
  // LLVM-DAG: %[[ADDR_B:.*]] = ptrtoaddr ptr addrspace(270) %{{.*}} to i32
  // LLVM-DAG: %[[EXT_A:.*]] = zext i32 %[[ADDR_A]] to i64
  // LLVM-DAG: %[[EXT_B:.*]] = zext i32 %[[ADDR_B]] to i64
  // LLVM: %[[SUB:.*]] = sub i64 %[[EXT_A]], %[[EXT_B]]
  // LLVM: %[[Q:.*]] = sdiv exact i64 %[[SUB]], 4
  // LLVM: ret i64 %[[Q]]

  // WRAP-LLVM-LABEL: define dso_local i64 @diff_addr32(
  // WRAP-LLVM: %[[IA:.*]] = ptrtoint ptr addrspace(270) %{{.*}} to i64
  // WRAP-LLVM: %[[IB:.*]] = ptrtoint ptr addrspace(270) %{{.*}} to i64
  // WRAP-LLVM: %[[SUB:.*]] = sub i64 %[[IA]], %[[IB]]
  // WRAP-LLVM: %[[Q:.*]] = sdiv exact i64 %[[SUB]], 4
  // WRAP-LLVM: ret i64 %[[Q]]
  return a - b;
}
