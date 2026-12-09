// RUN: %clang -### -fclangir -fclangir-analysis-warnings=return-type -c %s 2>&1 | FileCheck %s
// CHECK-NOT: argument unused
// CHECK: "-cc1"
// CHECK-SAME: "-fclangir-analysis-warnings=return-type"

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
// RUN: %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -Wunused-variable -S %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR
// RUN: %clang --target=x86_64-unknown-linux-gnu -fclangir -fclangir-analysis-warnings=return-type -Wunused-variable -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CIR
// CIR: warning: unused variable 'u'
// CIR: warning: non-void function does not return a value in all control paths
// CIR-NOT: warning:

// Without -fclangir, the CFG check issues them.
// RUN: %clang --target=x86_64-unknown-linux-gnu -fclangir-analysis-warnings=return-type -Wunused-variable -c %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CFG
// CFG: warning: non-void function does not return a value in all control paths
// CFG: warning: unused variable 'u'
// CFG-NOT: warning:

int maybe(int x) {
  if (x)
    return 1;
}

void unused(void) { int u; }
