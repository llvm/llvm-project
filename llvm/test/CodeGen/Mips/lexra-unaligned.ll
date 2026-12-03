; RUN: llc -mtriple=mipsel-unknown-none -mcpu=lexra -mattr=+soft-float,+noabicalls < %s | FileCheck %s --check-prefixes=CHECK,SDAG --implicit-check-not='{{\b(lwl|lwr|swl|swr|ldl|ldr|sdl|sdr)\b}}'
; RUN: llc -mtriple=mips-unknown-none -mcpu=lexra -mattr=+soft-float,+noabicalls < %s | FileCheck %s --check-prefixes=CHECK,SDAG --implicit-check-not='{{\b(lwl|lwr|swl|swr|ldl|ldr|sdl|sdr)\b}}'
; RUN: llc -mtriple=mipsel-unknown-none -mcpu=mips1 -mattr=+lexra,+soft-float,+noabicalls < %s | FileCheck %s --check-prefixes=CHECK,SDAG --implicit-check-not='{{\b(lwl|lwr|swl|swr|ldl|ldr|sdl|sdr)\b}}'
; RUN: llc -mtriple=mips64el-unknown-none -mcpu=mips64r2 -mattr=+lexra,+soft-float,+noabicalls < %s | FileCheck %s --check-prefixes=CHECK,SDAG --implicit-check-not='{{\b(lwl|lwr|swl|swr|ldl|ldr|sdl|sdr)\b}}'
; RUN: llc -mtriple=mipsel-unknown-none -mcpu=lexra -mattr=+soft-float,+noabicalls -global-isel -global-isel-abort=1 < %s | FileCheck %s --check-prefixes=CHECK --implicit-check-not='{{\b(lwl|lwr|swl|swr|ldl|ldr|sdl|sdr)\b}}'
; RUN: llc -mtriple=mipsel-unknown-none -mcpu=mips32r6 -mattr=+lexra,+soft-float,+noabicalls -global-isel -global-isel-abort=1 < %s | FileCheck %s --check-prefix=GISEL-R6 --implicit-check-not='{{\b(lwl|lwr|swl|swr|ldl|ldr|sdl|sdr)\b}}'

; Lexra (RLX) MIPS-I derivatives omit lwl/lwr/swl/swr. Verify that unaligned
; loads, stores, extending loads, truncating stores, sub-byte accesses, and
; inline memcpy expand to aligned byte/halfword operations across SelectionDAG
; and GlobalISel, while mips32r6 +lexra preserves native unaligned lw.

; CHECK-LABEL: load_i32_align1:
; CHECK: lbu
; GISEL-R6-LABEL: load_i32_align1:
; GISEL-R6: lw
define i32 @load_i32_align1(ptr %p) {
  %v = load i32, ptr %p, align 1
  ret i32 %v
}

; CHECK-LABEL: load_i32_align2:
; CHECK: lhu
define i32 @load_i32_align2(ptr %p) {
  %v = load i32, ptr %p, align 2
  ret i32 %v
}

; CHECK-LABEL: store_i32_align1:
; CHECK: sb
define void @store_i32_align1(ptr %p, i32 %v) {
  store i32 %v, ptr %p, align 1
  ret void
}

; CHECK-LABEL: store_i32_align2:
; CHECK: sh
define void @store_i32_align2(ptr %p, i32 %v) {
  store i32 %v, ptr %p, align 2
  ret void
}

; CHECK-LABEL: load_i64_align1:
; CHECK: lbu
define i64 @load_i64_align1(ptr %p) {
  %v = load i64, ptr %p, align 1
  ret i64 %v
}

; CHECK-LABEL: store_i64_align1:
; CHECK: sb
define void @store_i64_align1(ptr %p, i64 %v) {
  store i64 %v, ptr %p, align 1
  ret void
}

; CHECK-LABEL: zextload_i32_to_i64_align1:
; CHECK: lbu
define i64 @zextload_i32_to_i64_align1(ptr %p) {
  %v = load i32, ptr %p, align 1
  %z = zext i32 %v to i64
  ret i64 %z
}

; CHECK-LABEL: truncstore_i64_to_i32_align1:
; CHECK: sb
define void @truncstore_i64_to_i32_align1(ptr %p, i64 %v) {
  %t = trunc i64 %v to i32
  store i32 %t, ptr %p, align 1
  ret void
}

; CHECK-LABEL: memcpy_inline_align1:
; SDAG: lbu
define void @memcpy_inline_align1(ptr %dst, ptr %src) {
  call void @llvm.memcpy.inline.p0.p0.i32(ptr align 1 %dst, ptr align 1 %src, i32 8, i1 false)
  ret void
}

; CHECK-LABEL: init_struct_with_nonzero_byte:
; CHECK: sb
define void @init_struct_with_nonzero_byte(ptr align 1 %p) {
  store i8 4, ptr %p, align 1
  %p1 = getelementptr inbounds i8, ptr %p, i32 1
  store i8 0, ptr %p1, align 1
  %p2 = getelementptr inbounds i8, ptr %p, i32 2
  store i8 0, ptr %p2, align 1
  %p3 = getelementptr inbounds i8, ptr %p, i32 3
  store i8 0, ptr %p3, align 1
  %p4 = getelementptr inbounds i8, ptr %p, i32 4
  store i8 0, ptr %p4, align 1
  ret void
}

; CHECK-LABEL: load_i3_align1:
; CHECK: lbu
; GISEL-R6-LABEL: load_i3_align1:
; GISEL-R6: lbu
define i32 @load_i3_align1(ptr %p) {
  %v = load i3, ptr %p, align 1
  %z = zext i3 %v to i32
  ret i32 %z
}

; CHECK-LABEL: store_i3_align1:
; CHECK: sb
; GISEL-R6-LABEL: store_i3_align1:
; GISEL-R6: sb
define void @store_i3_align1(ptr %p, i3 %v) {
  store i3 %v, ptr %p, align 1
  ret void
}

declare void @llvm.memcpy.inline.p0.p0.i32(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i32 immarg, i1 immarg)
