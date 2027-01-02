; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68000 -verify-machineinstrs -relocation-model=pic | FileCheck %s
; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68000 -verify-machineinstrs -relocation-model=static | FileCheck %s
; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68020 -verify-machineinstrs -relocation-model=pic -o /dev/null
; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68020 -verify-machineinstrs -relocation-model=static -o /dev/null
; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68020 -verify-machineinstrs -relocation-model=static -code-model=medium -o /dev/null

; A store to a global at an offset.

@b = internal global [8 x i8] zeroinitializer
@l = internal global [8 x i32] zeroinitializer
@q = internal global i64 0

define void @store_i8(i8 %v) nounwind {
; CHECK-LABEL: store_i8:
; CHECK: lea (b,%pc), %a0
; CHECK: add.l #3, %d0
; CHECK: move.b (7,%sp), (%a0)
  store i8 %v, ptr getelementptr (i8, ptr @b, i32 3)
  ret void
}

define void @store_i32(i32 %v) nounwind {
; CHECK-LABEL: store_i32:
; CHECK: lea (l,%pc), %a0
; CHECK: add.l #12, %d0
; CHECK: move.l (4,%sp), (%a0)
  store i32 %v, ptr getelementptr (i32, ptr @l, i32 3)
  ret void
}

define void @store_immediate() nounwind {
  store i8 0, ptr getelementptr (i8, ptr @b, i32 1)
  ret void
}

define void @store_i64(i64 %v) nounwind {
  store i64 %v, ptr @q
  ret void
}

define void @copy(ptr %p) nounwind {
  %v = load i8, ptr %p
  store i8 %v, ptr getelementptr (i8, ptr @b, i32 2)
  ret void
}

define void @modify(i32 %v) nounwind {
  %o = load i32, ptr getelementptr (i32, ptr @l, i32 2)
  %n = add i32 %o, %v
  store i32 %n, ptr getelementptr (i32, ptr @l, i32 2)
  ret void
}

define i32 @load() nounwind {
; CHECK-LABEL: load:
; CHECK: move.l (l+12,%pc), %d0
  %v = load i32, ptr getelementptr (i32, ptr @l, i32 3)
  ret i32 %v
}
