// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexceptions -fcxx-exceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexceptions -fcxx-exceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexceptions -fcxx-exceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

struct S {
  ~S();
};

void callee();

void (*fptr)(void) = &callee;

void caller() {
  // CIR-LABEL: cir.func{{.*}}@_Z6callerv()
  S s;

  [[clang::always_inline]]
  callee();
  // CIR: cir.call @_Z6calleev() {inline_kind = #cir.inline<always_inline>}
  // LLVM: invoke void @_Z6calleev() #[[ALWAYSINLINE:[0-9]+]]
  [[clang::noinline]]
  callee();
  // CIR: cir.call @_Z6calleev() {inline_kind = #cir.inline<no_inline>}
  // LLVM: invoke void @_Z6calleev() #[[NOINLINE:[0-9]+]]

  [[clang::always_inline]]
  fptr();
  // CIR: cir.call %{{.*}}() {inline_kind = #cir.inline<always_inline>}
  // LLVM: invoke void %{{.*}}() #[[ALWAYSINLINE]]
  [[clang::noinline]]
  fptr();
  // CIR: cir.call %{{.*}}() {inline_kind = #cir.inline<no_inline>}
  // LLVM: invoke void %{{.*}}() #[[NOINLINE]]
}

// LLVM: attributes #[[ALWAYSINLINE]] = { alwaysinline }
// LLVM: attributes #[[NOINLINE]] = { noinline }
