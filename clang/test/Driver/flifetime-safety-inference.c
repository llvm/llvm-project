// RUN: %clang -### -c %s -flifetime-safety-inference 2>&1 | \
// RUN:   FileCheck %s --implicit-check-not='argument unused'
// CHECK: "-flifetime-safety-inference"

// RUN: %clang -### -c %s -fno-lifetime-safety-inference 2>&1 | \
// RUN:   FileCheck --check-prefix=NEG %s --implicit-check-not='argument unused'
// NEG: "-fno-lifetime-safety-inference"

// RUN: %clang -### -c %s -fno-lifetime-safety-inference \
// RUN:   -flifetime-safety-inference 2>&1 | \
// RUN:   FileCheck --check-prefix=LAST %s --implicit-check-not='argument unused'
// LAST: "-flifetime-safety-inference"

// cc1 must accept both forms.
// RUN: %clang -fsyntax-only %s -flifetime-safety-inference
// RUN: %clang -fsyntax-only %s -fno-lifetime-safety-inference

int main(void) { return 0; }
