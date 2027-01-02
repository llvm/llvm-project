// RUN: %clang_cc1 -ffreestanding %s -triple=i386-unknown-unknown -target-feature +userdoitm -fsyntax-only -fno-spell-checking -verify=x86
// RUN: %clang_cc1 -ffreestanding %s -triple=i386-unknown-unknown -emit-llvm -o /dev/null -verify=nofeature
// RUN: %clang_cc1 -ffreestanding %s -triple=x86_64-unknown-unknown -emit-llvm -o /dev/null -verify=nofeature,nofeature64

#include <x86gprintrin.h>

#ifdef __USER_DOITM__
// The 64-bit forms are not available on 32-bit targets.
unsigned long long test_readdoitm_u64(void) {
  return _readdoitm_u64(); // x86-error {{call to undeclared function '_readdoitm_u64'}}
}

void test_writedoitm_u64(unsigned long long A) {
  _writedoitm_u64(A); // x86-error {{call to undeclared function '_writedoitm_u64'}}
}

unsigned long long test_rddoitm64(void) {
  return __builtin_ia32_rddoitm64(); // x86-error {{use of unknown builtin '__builtin_ia32_rddoitm64'}}
}

void test_wrdoitm64(unsigned long long A) {
  __builtin_ia32_wrdoitm64(A); // x86-error {{use of unknown builtin '__builtin_ia32_wrdoitm64'}}
}
#else
// CodeGen stops after the first function with an error, so keep all the calls
// in one function.
void test_no_feature(void) {
  (void)_readdoitm_u32(); // nofeature-error {{always_inline function '_readdoitm_u32' requires target feature 'userdoitm'}}
  _writedoitm_u32(1); // nofeature-error {{always_inline function '_writedoitm_u32' requires target feature 'userdoitm'}}
  _setdoitm(); // nofeature-error {{always_inline function '_setdoitm' requires target feature 'userdoitm'}}
#ifdef __x86_64__
  (void)_readdoitm_u64(); // nofeature64-error {{always_inline function '_readdoitm_u64' requires target feature 'userdoitm'}}
  _writedoitm_u64(1); // nofeature64-error {{always_inline function '_writedoitm_u64' requires target feature 'userdoitm'}}
#endif
}
#endif
