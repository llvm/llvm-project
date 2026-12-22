; RUN: not llubi --verbose --entry-function=misaligned < %s 2>&1 | FileCheck %s --check-prefix=MISALIGNED
; RUN: not llubi --verbose --entry-function=out_of_bounds < %s 2>&1 | FileCheck %s --check-prefix=OOB
; RUN: not llubi --verbose --entry-function=poison_pointer < %s 2>&1 | FileCheck %s --check-prefix=POISON-PTR
; RUN: not llubi --verbose --entry-function=poison_offset < %s 2>&1 | FileCheck %s --check-prefix=POISON-OFFSET

@table = private global [4 x i32] [i32 0, i32 4, i32 8, i32 12], align 4

define void @misaligned() {
; MISALIGNED: Entering function: misaligned
; MISALIGNED-NEXT: %p = getelementptr i8, ptr @table, i64 2 => ptr 0xA [@table + 2]
; MISALIGNED-NEXT: Stacktrace:
; MISALIGNED-NEXT: #0   %r = call ptr @llvm.load.relative.i32(ptr %p, i32 0) at @misaligned <stdin>:{{[0-9]+}}
; MISALIGNED-NEXT: Immediate UB detected: Misaligned memory access. Address: 0xA, Required alignment: 4.
; MISALIGNED-NEXT: error: Execution of function 'misaligned' failed.
  %p = getelementptr i8, ptr @table, i64 2
  %r = call ptr @llvm.load.relative.i32(ptr %p, i32 0)
  ret void
}

define void @out_of_bounds() {
; OOB: Entering function: out_of_bounds
; OOB-NEXT: Stacktrace:
; OOB-NEXT: #0   %r = call ptr @llvm.load.relative.i32(ptr @table, i32 16) at @out_of_bounds <stdin>:{{[0-9]+}}
; OOB-NEXT: Immediate UB detected: Memory access is out of bounds. Accessed size: 4, Address: 0x18, Object base: 0x8, Object size: 16.
; OOB-NEXT: error: Execution of function 'out_of_bounds' failed.
  %r = call ptr @llvm.load.relative.i32(ptr @table, i32 16)
  ret void
}

define void @poison_pointer() {
; POISON-PTR: Entering function: poison_pointer
; POISON-PTR-NEXT: Stacktrace:
; POISON-PTR-NEXT: #0   %r = call ptr @llvm.load.relative.i32(ptr poison, i32 0) at @poison_pointer <stdin>:{{[0-9]+}}
; POISON-PTR-NEXT: Immediate UB detected: Invalid memory access with a poison pointer.
; POISON-PTR-NEXT: error: Execution of function 'poison_pointer' failed.
  %r = call ptr @llvm.load.relative.i32(ptr poison, i32 0)
  ret void
}

define void @poison_offset() {
; POISON-OFFSET: Entering function: poison_offset
; POISON-OFFSET-NEXT: Stacktrace:
; POISON-OFFSET-NEXT: #0   %r = call ptr @llvm.load.relative.i32(ptr @table, i32 poison) at @poison_offset <stdin>:{{[0-9]+}}
; POISON-OFFSET-NEXT: Immediate UB detected: Invalid memory access with a poison pointer.
; POISON-OFFSET-NEXT: error: Execution of function 'poison_offset' failed.
  %r = call ptr @llvm.load.relative.i32(ptr @table, i32 poison)
  ret void
}
