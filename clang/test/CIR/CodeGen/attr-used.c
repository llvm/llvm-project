// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR --implicit-check-not='@llvm.used ='
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM --implicit-check-not='@llvm.used ='
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM --implicit-check-not='@llvm.used ='
// RUN: %clang_cc1 -triple x86_64-apple-darwin -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR-DARWIN --implicit-check-not='@llvm.compiler.used ='
// RUN: %clang_cc1 -triple x86_64-apple-darwin -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM-DARWIN --implicit-check-not='@llvm.compiler.used ='
// RUN: %clang_cc1 -triple x86_64-apple-darwin -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM-DARWIN --implicit-check-not='@llvm.compiler.used ='

int g0 __attribute__((used));

static void __attribute__((used)) f0(void) {
}

void f1(void) {
  static int l0 __attribute__((used)) = 5225;
}

__attribute__((used)) int a0;
void pr27535(void) { (void)a0; }

// CIR: cir.global "private" appending @llvm.compiler.used = #cir.const_array<[#cir.global_view<@f0> : !cir.ptr<!void>, #cir.global_view<@f1.l0> : !cir.ptr<!void>, #cir.global_view<@g0> : !cir.ptr<!void>, #cir.global_view<@a0> : !cir.ptr<!void>]> : !cir.array<!cir.ptr<!void> x 4>
// LLVM: @llvm.compiler.used = appending global [4 x ptr] [ptr @f0, ptr @f1.l0, ptr @g0, ptr @a0], section "llvm.metadata"

// CIR-DARWIN: cir.global "private" appending @llvm.used = #cir.const_array<[#cir.global_view<@f0> : !cir.ptr<!void>, #cir.global_view<@f1.l0> : !cir.ptr<!void>, #cir.global_view<@g0> : !cir.ptr<!void>, #cir.global_view<@a0> : !cir.ptr<!void>]> : !cir.array<!cir.ptr<!void> x 4>
// LLVM-DARWIN: @llvm.used = appending global [4 x ptr] [ptr @f0, ptr @f1.l0, ptr @g0, ptr @a0], section "llvm.metadata"
