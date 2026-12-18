// Test that -disable-llvm-verifier is honored by the ThinLTO backend, matching
// the non-LTO pipeline.
// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -O2 -o %t.o -flto=thin -triple x86_64-unknown-linux-gnu -emit-llvm-bc %s
// RUN: llvm-lto -thinlto -o %t %t.o

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -O2 -o %t2.o -x ir %t.o -fthinlto-index=%t.thinlto.bc -fdebug-pass-manager 2>&1 | FileCheck %s --check-prefix=VERIFY
// VERIFY: Running pass: VerifierPass

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -O2 -o %t2.o -x ir %t.o -fthinlto-index=%t.thinlto.bc -fdebug-pass-manager -disable-llvm-verifier 2>&1 | FileCheck %s --check-prefix=NOVERIFY
// NOVERIFY-NOT: Running pass: VerifierPass
// NOVERIFY: Running pass: LoopVectorizePass
// NOVERIFY-NOT: Running pass: VerifierPass

void foo(void) {
}
