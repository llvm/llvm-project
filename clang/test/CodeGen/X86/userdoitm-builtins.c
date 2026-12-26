// RUN: %clang_cc1 -ffreestanding %s -Wall -Wextra -Wno-unused-parameter -Werror -pedantic -triple=i386-unknown-unknown -target-feature +userdoitm -emit-llvm -o - | FileCheck %s
// RUN: %clang_cc1 -ffreestanding %s -Wall -Wextra -Wno-unused-parameter -Werror -pedantic -triple=x86_64-unknown-unknown -target-feature +userdoitm -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK,X64

#include <x86gprintrin.h>

unsigned int test_readdoitm_u32(void) {
  // CHECK-LABEL: @test_readdoitm_u32(
  // CHECK: call i32 @llvm.x86.rddoitm.32()
  return _readdoitm_u32();
}

void test_writedoitm_u32(unsigned int A) {
  // CHECK-LABEL: @test_writedoitm_u32(
  // CHECK: call void @llvm.x86.wrdoitm.32(i32 %{{.*}})
  _writedoitm_u32(A);
}

void test_setdoitm(void) {
  // CHECK-LABEL: @test_setdoitm(
  // CHECK: call void @llvm.x86.setdoitm()
  _setdoitm();
}

#ifdef __x86_64__
unsigned long long test_readdoitm_u64(void) {
  // X64-LABEL: @test_readdoitm_u64(
  // X64: call i64 @llvm.x86.rddoitm.64()
  return _readdoitm_u64();
}

void test_writedoitm_u64(unsigned long long A) {
  // X64-LABEL: @test_writedoitm_u64(
  // X64: call void @llvm.x86.wrdoitm.64(i64 %{{.*}})
  _writedoitm_u64(A);
}
#endif
