// REQUIRES: x86-registered-target

/// -falign-loops=N adds the "align-loops" function attribute, which replaces
/// the target's preferred loop alignment and applies to every loop the backend
/// sees. It does not add llvm.loop.align metadata.
// RUN: %clang_cc1 -triple=x86_64 -emit-llvm %s -falign-loops=32 -O -o - | FileCheck %s --check-prefix=IR32
// RUN: %clang_cc1 -triple=x86_64 -emit-llvm %s -O -o - | FileCheck %s --check-prefix=NOATTR

// RUN: %clang_cc1 -triple=x86_64 -S %s -falign-loops=1 -O -o - | FileCheck %s --check-prefix=ASM1
// RUN: %clang_cc1 -triple=x86_64 -S %s -falign-loops=8 -O -o - | FileCheck %s --check-prefix=ASM8
// RUN: %clang_cc1 -triple=x86_64 -S %s -falign-loops=32 -O -o - | FileCheck %s --check-prefix=ASM32
// RUN: %clang_cc1 -triple=x86_64 -S %s -falign-loops=64 -O -o - | FileCheck %s --check-prefix=ASM64

// IR32: define {{.*}} @foo() {{.*}}[[FOO_ATTRS:#[0-9]+]]
// IR32-NOT: !{!"llvm.loop.align", i32 32}
// IR32: attributes [[FOO_ATTRS]] = { {{.*}}"align-loops"="32"
// IR32-NOT: !{!"llvm.loop.align", i32 32}
// IR32: !{!"llvm.loop.align", i32 16}
// IR32-NOT: !{!"llvm.loop.align", i32 32}

// NOATTR-NOT: "align-loops"

// ASM1-LABEL: foo:
// ASM1-NOT: .p2align
// ASM1-LABEL: gotoloop:
// ASM1-NOT: .p2align
// ASM1-LABEL: baz:
// ASM1: .p2align 4

// ASM8-LABEL: foo:
// ASM8: .p2align 3
// ASM8-LABEL: gotoloop:
// ASM8: .p2align 3
// ASM8-LABEL: baz:
// ASM8: .p2align 4

// ASM32-LABEL: foo:
// ASM32: .p2align 5
// ASM32-LABEL: gotoloop:
// ASM32: .p2align 5
// ASM32-LABEL: baz:
// ASM32: .p2align 5

// ASM64-LABEL: foo:
// ASM64: .p2align 6
// ASM64-LABEL: gotoloop:
// ASM64: .p2align 6
// ASM64-LABEL: baz:
// ASM64: .p2align 6

void bar(void);
void foo(void) {
  for (int i = 0; i < 64; ++i)
    bar();
}

void gotoloop(int n) {
  int i = 0;
top:
  bar();
  if (++i < n)
    goto top;
}

/// [[clang::code_align]] metadata can raise the alignment above -falign-loops.
void baz(void) {
  [[clang::code_align(16)]]
  for (int i = 0; i < 64; ++i)
    bar();
}
