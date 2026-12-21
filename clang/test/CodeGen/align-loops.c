// REQUIRES: x86-registered-target

/// -falign-loops=N emits per-loop !{!"llvm.loop.align", i32 N} metadata.
// RUN: %clang_cc1 -triple=x86_64 -emit-llvm %s -falign-loops=8 -O -o - | FileCheck %s --check-prefix=MD8
// RUN: %clang_cc1 -triple=x86_64 -emit-llvm %s -falign-loops=32 -O -o - | FileCheck %s --check-prefix=MD32

/// End-to-end: the loops are aligned to N in the backend.
// RUN: %clang_cc1 -triple=x86_64 -S %s -falign-loops=32 -O -o - | FileCheck %s --check-prefix=ASM32
// RUN: %clang_cc1 -triple=x86_64 -S %s -falign-loops=64 -O -o - | FileCheck %s --check-prefix=ASM64

// MD8: !{!"llvm.loop.align", i32 8}
// MD32: !{!"llvm.loop.align", i32 32}

// ASM32-LABEL: foo:
// ASM32: .p2align 5
// ASM64-LABEL: foo:
// ASM64: .p2align 6

/// -falign-loops=N also adds the "align-loops" function attribute, which
/// replaces the target's preferred loop alignment and applies to loops the
/// frontend does not see.
// RUN: %clang_cc1 -triple=x86_64 -emit-llvm %s -falign-loops=8 -O -o - | FileCheck %s --check-prefix=ATTR8
// RUN: %clang_cc1 -triple=x86_64 -emit-llvm %s -O -o - | FileCheck %s --check-prefix=NOATTR
// RUN: %clang_cc1 -triple=x86_64 -S %s -falign-loops=8 -O -o - | FileCheck %s --check-prefix=ASM8
// RUN: %clang_cc1 -triple=x86_64 -S %s -falign-loops=1 -O -o - | FileCheck %s --check-prefix=ASM1

// ATTR8: define {{.*}} @foo() {{.*}}[[FOO_ATTRS:#[0-9]+]]
// ATTR8: attributes [[FOO_ATTRS]] = { {{.*}}"align-loops"="8"
// NOATTR-NOT: "align-loops"

// ASM8-LABEL: foo:
// ASM8: .p2align 3
// ASM8-LABEL: gotoloop:
// ASM8: .p2align 3

// ASM1-LABEL: foo:
// ASM1-NOT: .p2align
// ASM1-LABEL: gotoloop:
// ASM1-NOT: .p2align
// ASM1-LABEL: baz:

// ASM64-LABEL: gotoloop:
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

/// A source-level [[clang::code_align]] takes precedence over -falign-loops.
/// The attribute value 16 (not the flag's 32) proves the attribute wins; 16 has
/// no other source in this module.
// RUN: %clang_cc1 -triple=x86_64 -emit-llvm %s -falign-loops=32 -O -o - | FileCheck %s --check-prefix=OVERRIDE

// OVERRIDE-LABEL: @baz
// OVERRIDE: br {{.*}}!llvm.loop
// OVERRIDE: !{!"llvm.loop.align", i32 16}

void baz(void) {
  [[clang::code_align(16)]]
  for (int i = 0; i < 64; ++i)
    bar();
}
