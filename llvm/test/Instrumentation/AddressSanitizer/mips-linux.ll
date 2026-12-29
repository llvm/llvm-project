; RUN: opt < %s -passes=asan -S -mtriple=mips-unknown-linux-gnu | FileCheck --check-prefix=CHECK-32 %s
; RUN: opt < %s -passes=asan -S -mtriple=mipsel-unknown-linux-gnu | FileCheck --check-prefix=CHECK-32 %s
; RUN: opt < %s -passes=asan -S -mtriple=mips64-unknown-linux-gnuabin32 | FileCheck --check-prefix=CHECK-32 %s
; RUN: opt < %s -passes=asan -S -mtriple=mips64el-unknown-linux-gnuabin32 | FileCheck --check-prefix=CHECK-32 %s
; RUN: opt < %s -passes=asan -S -mtriple=mips64-unknown-linux-gnu -data-layout=E-m:e-p:32:32-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128 | FileCheck --check-prefix=CHECK-32 %s
; RUN: opt < %s -passes=asan -S -mtriple=mips64-unknown-linux-gnuabi64 | FileCheck --check-prefix=CHECK-64 %s
; RUN: opt < %s -passes=asan -S -mtriple=mips64el-unknown-linux-gnuabi64 | FileCheck --check-prefix=CHECK-64 %s

;; N32 shares the o32 address space layout, so it uses the o32 offset, even if
;; only the data layout shows that the ABI is N32.

define i32 @read_4_bytes(ptr %a) sanitize_address {
  %tmp1 = load i32, ptr %a, align 4
  ret i32 %tmp1
}

; CHECK-32-LABEL: @read_4_bytes
; CHECK-32: lshr i32 {{.*}}, 3
; CHECK-32-NEXT: add i32 {{.*}}, 178913280

; CHECK-64-LABEL: @read_4_bytes
; CHECK-64: lshr i64 {{.*}}, 3
; CHECK-64-NEXT: or i64 {{.*}}, 137438953472
