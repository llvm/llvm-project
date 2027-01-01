; RUN: not llc < %s -mtriple=x86_64-unknown-unknown -mattr=+amx-tile -o /dev/null 2>&1 | FileCheck %s

@row = dso_local global i16 8, align 2
@col = dso_local global i16 8, align 2

define dso_local void @add() {
entry:
  ; CHECK: Failed to config tile register
  %t0 = load i16, ptr @row, align 2
  %t1 = call x86_amx @llvm.x86.tilezero.internal(i16 %t0, i16 64)
  %t2 = load i16, ptr @col, align 2
  %t3 = call x86_amx @llvm.x86.tilezero.internal(i16 16, i16 %t2)
  ret void
}

; The shape of the second tileloadd is defined by an INC16r, but hoisting it
; above the first AMX instruction would cross a XOR32rr that defines $eflags,
; and the SETCC below reads those flags.  The hoist must be refused.
define dso_local void @blocked_eflags(ptr %a, ptr %b, ptr %c, i64 %stride, i32 %x, i32 %y) {
entry:
  ; CHECK: blocked_eflags: Failed to config tile register
  %t0 = call x86_amx @llvm.x86.tileloadd64.internal(i16 16, i16 16, ptr %a, i64 %stride)
  %ld = load i16, ptr %b, align 2
  %z = xor i32 %x, %y
  store i32 %z, ptr %c, align 4
  %ov = call { i16, i1 } @llvm.uadd.with.overflow.i16(i16 %ld, i16 1)
  %shape = extractvalue { i16, i1 } %ov, 0
  %flag = extractvalue { i16, i1 } %ov, 1
  %t1 = call x86_amx @llvm.x86.tileloadd64.internal(i16 %shape, i16 16, ptr %a, i64 %stride)
  call void @llvm.x86.tilestored64.internal(i16 16, i16 16, ptr %c, i64 %stride, x86_amx %t0)
  call void @llvm.x86.tilestored64.internal(i16 %shape, i16 16, ptr %c, i64 %stride, x86_amx %t1)
  %res = zext i1 %flag to i8
  store i8 %res, ptr %c, align 1
  ret void
}

declare x86_amx @llvm.x86.tilezero.internal(i16, i16)
declare x86_amx @llvm.x86.tileloadd64.internal(i16, i16, ptr, i64)
declare void @llvm.x86.tilestored64.internal(i16, i16, ptr, i64, x86_amx)
declare { i16, i1 } @llvm.uadd.with.overflow.i16(i16, i16)
