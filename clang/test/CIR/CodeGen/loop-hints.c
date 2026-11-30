// RUN: %clang_cc1 -std=c99 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t-c99.cir
// RUN: FileCheck --input-file=%t-c99.cir %s --check-prefixes=CIR,C99
// RUN: %clang_cc1 -std=c11 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t-c11.cir
// RUN: FileCheck --input-file=%t-c11.cir %s --check-prefixes=CIR,C11
// RUN: %clang_cc1 -std=c99 -ffinite-loops -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t-finite.cir
// RUN: FileCheck --input-file=%t-finite.cir %s --check-prefixes=CIR,FINITE
// RUN: %clang_cc1 -std=c11 -fno-finite-loops -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t-nofinite.cir
// RUN: FileCheck --input-file=%t-nofinite.cir %s --check-prefixes=CIR,NOFINITE
// RUN: %clang_cc1 -std=c99 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-c99-cir.ll
// RUN: FileCheck --input-file=%t-c99-cir.ll %s --check-prefix=C99-IR
// RUN: %clang_cc1 -std=c99 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t-c99-ogcg.ll
// RUN: FileCheck --input-file=%t-c99-ogcg.ll %s --check-prefix=C99-IR
// RUN: %clang_cc1 -std=c11 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-c11-cir.ll
// RUN: FileCheck --input-file=%t-c11-cir.ll %s --check-prefix=C11-IR
// RUN: %clang_cc1 -std=c11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t-c11-ogcg.ll
// RUN: FileCheck --input-file=%t-c11-ogcg.ll %s --check-prefix=C11-IR
// RUN: %clang_cc1 -std=c99 -ffinite-loops -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-finite-cir.ll
// RUN: FileCheck --input-file=%t-finite-cir.ll %s --check-prefix=FINITE-IR
// RUN: %clang_cc1 -std=c99 -ffinite-loops -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t-finite-ogcg.ll
// RUN: FileCheck --input-file=%t-finite-ogcg.ll %s --check-prefix=FINITE-IR
// RUN: %clang_cc1 -std=c11 -fno-finite-loops -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-nofinite-cir.ll
// RUN: FileCheck --input-file=%t-nofinite-cir.ll %s --check-prefix=NOFINITE-IR
// RUN: %clang_cc1 -std=c11 -fno-finite-loops -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t-nofinite-ogcg.ll
// RUN: FileCheck --input-file=%t-nofinite-ogcg.ll %s --check-prefix=NOFINITE-IR

// In C11 a loop must make progress unless its controlling expression is a
// constant. C99 loops don't, unless -ffinite-loops says so, and
// -fno-finite-loops turns it off. A trivial infinite loop never does.

void use(int);

void f(int n) {
  // CIR-LABEL: cir.func {{.*}} @f
  // CIR: cir.for
  for (int i = 0; i < n; ++i)
    use(i);
  // C99-NOT: loop_hints
  // C11: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // FINITE: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // NOFINITE-NOT: loop_hints
  // C11-IR: br {{.*}}!llvm.loop ![[L1:[0-9]+]]
  // FINITE-IR: br {{.*}}!llvm.loop ![[L1:[0-9]+]]
  // C99-IR-NOT: !llvm.loop
  // NOFINITE-IR-NOT: !llvm.loop

  // CIR: cir.while
  while (n)
    --n;
  // C11: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // FINITE: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // C11-IR: br {{.*}}!llvm.loop ![[L2:[0-9]+]]
  // FINITE-IR: br {{.*}}!llvm.loop ![[L2:[0-9]+]]

  // CIR: cir.do
  do {
    --n;
  } while (n > 0);
  // C11: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // FINITE: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // C11-IR: br {{.*}}!llvm.loop ![[L3:[0-9]+]]
  // FINITE-IR: br {{.*}}!llvm.loop ![[L3:[0-9]+]]

  // With a constant condition, only -ffinite-loops marks the loops, unless they
  // are trivially empty.
  // CIR: cir.while
  while (1)
    use(n);
  // FINITE: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // FINITE-IR: br {{.*}}!llvm.loop ![[L4:[0-9]+]]

  // CIR: cir.for
  for (;;)
    use(n);
  // FINITE: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // This loop is dead code after the infinite loop above, so classic codegen
  // does not emit it, and there is nothing to compare it with.

  // CIR: cir.while
  while (1) {
  }
  // A loop without any hints doesn't have a loop id either.
  // CIR-NOT: loop_id
  // CIR-NOT: loop_hints
  // CIR: cir.return
}

// The loops that are marked as making progress get a node of their own that
// is the same in CIR and classic codegen.
// C11-IR: ![[L1]] = distinct !{![[L1]], ![[MP:[0-9]+]]}
// C11-IR: ![[MP]] = !{!"llvm.loop.mustprogress"}
// C11-IR: ![[L2]] = distinct !{![[L2]], ![[MP]]}
// C11-IR: ![[L3]] = distinct !{![[L3]], ![[MP]]}
// FINITE-IR: ![[L1]] = distinct !{![[L1]], ![[MP:[0-9]+]]}
// FINITE-IR: ![[MP]] = !{!"llvm.loop.mustprogress"}
// FINITE-IR: ![[L2]] = distinct !{![[L2]], ![[MP]]}
// FINITE-IR: ![[L3]] = distinct !{![[L3]], ![[MP]]}
// FINITE-IR: ![[L4]] = distinct !{![[L4]], ![[MP]]}
