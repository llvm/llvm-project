// RUN: %clang -### -c %s -lifetime-safety-max-cfg-blocks=42 \
// RUN:   -lifetime-safety-lifetimebound-macro=MY_MACRO 2>&1 | \
// RUN:   FileCheck %s --implicit-check-not='argument unused'
// CHECK-DAG: "-lifetime-safety-max-cfg-blocks=42"
// CHECK-DAG: "-lifetime-safety-lifetimebound-macro=MY_MACRO"

// When an option is passed multiple times, only the last value is forwarded
// to cc1, but all occurrences must be claimed.
// RUN: %clang -### -c %s -lifetime-safety-lifetimebound-macro=FIRST_MACRO \
// RUN:   -lifetime-safety-lifetimebound-macro=SECOND_MACRO 2>&1 | \
// RUN:   FileCheck %s --check-prefix=LAST --implicit-check-not='argument unused'
// LAST: "-lifetime-safety-lifetimebound-macro=SECOND_MACRO"

// https://github.com/llvm/llvm-project/issues/258320.
char *return_arg(char *p) { return p; }

// RUN: %clang -fsyntax-only -Wlifetime-safety-intra-tu-suggestions \
// RUN:   -lifetime-safety-lifetimebound-macro=CONFIGURED_MACRO \
// RUN:   -fdiagnostics-parseable-fixits %s 2>&1 | \
// RUN:   FileCheck %s --check-prefix=E2E --implicit-check-not='argument unused'
// E2E: warning: parameter in intra-TU function should be marked {{\[\[}}clang::lifetimebound]]
// E2E: CONFIGURED_MACRO
