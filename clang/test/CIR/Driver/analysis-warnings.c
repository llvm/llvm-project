// RUN: %clang -### -fclangir -fclangir-analysis-warnings=return-type -c %s 2>&1 | FileCheck %s
// CHECK-NOT: argument unused
// CHECK: "-cc1"
// CHECK-SAME: "-fclangir-analysis-warnings=return-type"

// -fclangir-analysis-warnings lists all of them. The driver forwards
// -fno-clangir-analysis-warnings in order, and cc1 drops the ones before it.
// RUN: %clang -### -fclangir -fclangir-analysis-warnings -c %s 2>&1 | FileCheck %s
// RUN: %clang -### -fclangir -fclangir-analysis-warnings -fno-clangir-analysis-warnings -fclangir-analysis-warnings=return-type -c %s 2>&1 | FileCheck %s --check-prefix=ORDER
// ORDER-NOT: argument unused
// ORDER: "-cc1"
// ORDER-SAME: "-fclangir-analysis-warnings=return-type" "-fno-clangir-analysis-warnings" "-fclangir-analysis-warnings=return-type"
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -fno-clangir-analysis-warnings -Wreturn-type -Wunused-variable -emit-llvm %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CFG
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fno-clangir-analysis-warnings -fclangir-analysis-warnings=return-type -Wreturn-type -Wunused-variable -emit-llvm %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR

// RUN: not %clang -fclangir -fclangir-analysis-warnings=return-type,unknown -fsyntax-only %s 2>&1 | FileCheck %s --check-prefix=INVALID
// INVALID: error: invalid value 'unknown' in '-fclangir-analysis-warnings=return-type,unknown'

// Every action that runs CIRGen gets -Wreturn-type from ClangIR. The unused
// variable is only there to show which path issued it: the CFG check warns as
// each function is finished, before the unused variable, and ClangIR after the
// translation unit, so after it.
// RUN: %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -Wunused-variable -emit-cir %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR
// RUN: %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -Wunused-variable -emit-cir -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR
// RUN: %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -Wunused-variable -emit-llvm -S %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR
// RUN: %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -Wunused-variable -emit-llvm -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR
// RUN: %if x86-registered-target %{ %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -Wunused-variable -S %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR %}
// RUN: %if x86-registered-target %{ %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -Wunused-variable -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR %}
// The same, end to end.
// RUN: %if x86-registered-target %{ %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings -Wunused-variable -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR %}
// RUN: %if x86-registered-target %{ %clang --target=x86_64-unknown-linux-gnu -fclangir -fno-clangir-analysis-warnings -fclangir-analysis-warnings=return-type -Wunused-variable -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR %}
// RUN: %if x86-registered-target %{ %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings -fno-clangir-analysis-warnings -Wunused-variable -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CFG %}
// RUN: %if x86-registered-target %{ %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -fno-clangir-analysis-warnings -Wunused-variable -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CFG %}
// CIR: warning: unused variable 'u'
// CIR: warning: non-void function does not return a value in all control paths
// CIR-NOT: warning:

// Without -fclangir, the CFG check issues them.
// RUN: %if x86-registered-target %{ %clang --target=x86_64-unknown-linux-gnu -fclangir-analysis-warnings=return-type -Wunused-variable -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CFG %}
// CFG: warning: non-void function does not return a value in all control paths
// CFG: warning: unused variable 'u'
// CFG-NOT: warning:

int maybe(int x) {
  if (x)
    return 1;
}

void unused(void) { int u; }
