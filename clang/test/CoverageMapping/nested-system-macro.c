// RUN: %clang_cc1 -triple %itanium_abi_triple -std=c11 -mllvm -emptyline-comment-coverage=false \
// RUN:   -fprofile-instrument=clang -fcoverage-mapping -dump-coverage-mapping \
// RUN:   -emit-llvm-only -main-file-name nested-system-macro.c %s | FileCheck %s
// RUN: %clang_cc1 -triple %itanium_abi_triple -std=c11 -mllvm -system-headers-coverage \
// RUN:   -fprofile-instrument=clang -fcoverage-mapping -dump-coverage-mapping \
// RUN:   -emit-llvm-only %s | FileCheck %s --check-prefix=SYS
// RUN: %clang_cc1 -triple %itanium_abi_triple -std=c11 -fcoverage-mcdc \
// RUN:   -fprofile-instrument=clang -fcoverage-mapping -dump-coverage-mapping \
// RUN:   -emit-llvm-only %s | FileCheck %s --check-prefix=MCDC

// A system macro nested in a user macro must stay in the enclosing macro's
// virtual file. In particular, do not introduce a disconnected zero-length
// code region at the invocation of a macro which defines a function.
#include "Inputs/nested-system-macro/user.h"
typedef struct object { int value; } object;
DECLARE_CLASS(object)

// CHECK-LABEL: direct:
// CHECK-NEXT: File 0, [[@LINE+1]]:19 -> [[@LINE+4]]:2 = #0
void direct(void) {
  // CHECK-NEXT: Expansion,File 0, [[@LINE+1]]:3 -> [[@LINE+1]]:11 = #0 (Expanded file = 1)
  USER_NOP();
}
// CHECK: Branch,File 1, 2:33 -> 2:45 = 0, #0

int before(int a, int b) { return APPLY_BEFORE(a, b); }
int after(int a, int b) { return APPLY_AFTER(a, b); }
int wrapped(int a, int b) { return USER_MAX(a, b); }
int alias(int a, int b) { return USER_ALIAS(a, b); }
int pasted(int a, int b) { return PASTE(SYSTEM_, MAX)(a, b); }
int forwarded(int a, int b) { return FORWARD(a, b); }
int guarded(int a, int b) { return a && FORWARD(a, b); }

int main(void) {
  object o = {0};
  return object_cast(&o)->value;
}

// The name SYSTEM_MAX is an argument of APPLY, but the closing parenthesis
// is in APPLY's body. Cover just the argument in either definition order.
// CHECK-LABEL: before:
// CHECK: Expansion,File 2, 13:24 -> 13:25 = #0 (Expanded file = 3)
// CHECK-NEXT: File 3, 12:34 -> 12:44 = #0
// CHECK-NEXT: Branch,File 3, 12:34 -> 12:44 = #1, (#0 - #1)
// CHECK-LABEL: after:
// CHECK: Expansion,File 2, 13:24 -> 13:25 = #0 (Expanded file = 3)
// CHECK-NEXT: File 3, 14:33 -> 14:43 = #0
// CHECK-NEXT: Branch,File 3, 14:33 -> 14:43 = #1, (#0 - #1)

// Keep the whole invocation if both endpoints are in the wrapper. Its
// count must appear only once, even though the conditional has two arms.
// CHECK-LABEL: wrapped:
// CHECK: Expansion,File 0, {{.*}} (Expanded file = 1)
// CHECK-NEXT: File 1, 15:24 -> 15:40 = #0
// CHECK-NEXT: Branch,File 1, 15:24 -> 15:40 = #1, (#0 - #1)

// Here the closing parenthesis is in the physical source file.
// CHECK-LABEL: alias:
// CHECK: Branch,File 1, 16:20 -> 16:30 = #1, (#0 - #1)

// A pasted macro name is spelled in the scratch buffer.
// CHECK-LABEL: pasted:
// CHECK: Branch,File 1, 17:21 -> 17:25 = #1, (#0 - #1)

// When SYSTEM_APPLY is omitted, its argument still needs an expansion
// connecting it to FORWARD. With system headers enabled, keep both macros.
// CHECK-LABEL: forwarded:
// CHECK: Expansion,File 1, 18:23 -> 18:35 = #0 (Expanded file = 2)
// CHECK-NEXT: File 2, 18:36 -> 18:46 = #0
// CHECK-NEXT: Branch,File 2, 18:36 -> 18:46 = #1, (#0 - #1)
// SYS-LABEL: forwarded:
// SYS: Expansion,File 2, 5:31 -> 5:32 = #0 (Expanded file = 3)
// SYS-NEXT: Expansion,File 3, 18:36 -> 18:46 = #0 (Expanded file = 4)
// SYS: Branch,File 4, 4:27 -> 4:36 = #1, (#0 - #1)

// The argument runs only when a is true. The MC/DC decision must reach
// its second condition through the expansion of the argument.
// CHECK-LABEL: guarded:
// CHECK: File 2, 18:36 -> 18:46 = #1
// CHECK-NEXT: Branch,File 2, 18:36 -> 18:46 = #3, (#1 - #3)
// MCDC-LABEL: guarded:
// MCDC: Decision,File 0, {{.*}} = M:3, C:2
// MCDC: Expansion,File 0, {{.*}} = #1 (Expanded file = 1)
// MCDC-NEXT: Expansion,File 1, 18:23 -> 18:35 = #1 (Expanded file = 2)
// MCDC-NEXT: File 2, 18:36 -> 18:46 = #1
// MCDC: Branch,File 2, 18:36 -> 18:46 = #2, (#1 - #2) [2,0,0]

// CHECK-LABEL: nested-system-macro.c:object_cast:
// CHECK-NEXT: File 0, 6:38 -> 9:4 = #0
// CHECK-NEXT: Expansion,File 0, 7:5 -> 7:16 = #0 (Expanded file = 1)
// CHECK-NEXT: File 1, 4:27 -> 4:43 = #0
// CHECK-NEXT: Expansion,File 1, 4:27 -> 4:41 = #0 (Expanded file = 2)
// CHECK: Branch,File 2, 3:39 -> 3:57 = 0, #0
