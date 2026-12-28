; RUN: sed 's/OP1/store i32 0/g' %s | not llubi --verbose 2>&1 | FileCheck %s --check-prefix=STORE
; RUN: sed 's/OP1/%res = load i32/g' %s | not llubi --verbose 2>&1 | FileCheck %s --check-prefix=LOAD

define void @main() {
  OP1, ptr null
  ret void
}
; STORE: Entering function: main
; STORE-NEXT: Stacktrace:
; STORE-NEXT: #0   store i32 0, ptr null, align 4 at @main <stdin>:5
; STORE-NEXT: Immediate UB detected: Invalid memory access via ptr 0x0 [nullary]: missing mod capability.
; STORE-NEXT: error: Execution of function 'main' failed.
; LOAD: Entering function: main
; LOAD-NEXT: Stacktrace:
; LOAD-NEXT: #0   %res = load i32, ptr null, align 4 at @main <stdin>:5
; LOAD-NEXT: Immediate UB detected: Invalid memory access via ptr 0x0 [nullary]: missing ref capability.
; LOAD-NEXT: error: Execution of function 'main' failed.
