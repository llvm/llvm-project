; RUN: mlir-translate -import-llvm -split-input-file %s | FileCheck %s

; Test the default data layout import.

; CHECK: dlti.dl_spec =
; CHECK: #dlti.dl_spec<
; CHECK-SAME:   i8 = dense<8> : vector<2xi64>
; CHECK-SAME:   i16 = dense<16> : vector<2xi64>
; CHECK-SAME:   i32 = dense<32> : vector<2xi64>
; CHECK-SAME:   i64 = dense<[32, 64]> : vector<2xi64>
; CHECK-SAME:   f16 = dense<16> : vector<2xi64>
; CHECK-SAME:   f32 = dense<32> : vector<2xi64>
; CHECK-SAME:   f64 = dense<64> : vector<2xi64>
; CHECK-SAME:   f128 = dense<128> : vector<2xi64>
; CHECK-SAME:   !llvm.ptr = dense<64> : vector<4xi64>
; CHECK-SAME:   !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>
; CHECK-SAME:   "dlti.endianness" = "little"
; CHECK: >
target datalayout = ""

; // -----

; CHECK: dlti.dl_spec =
; CHECK: #dlti.dl_spec<
; CHECK-SAME:   i8 = dense<8> : vector<2xi64>
; CHECK-SAME:   i64 = dense<64> : vector<2xi64>
; CHECK-SAME:   f80 = dense<128> : vector<2xi64>
; CHECK-SAME:   !llvm.ptr<270> = dense<[32, 64, 64, 32]> : vector<4xi64>
; CHECK-SAME:   !llvm.ptr<271> = dense<32> : vector<4xi64>
; CHECK-SAME:   !llvm.ptr<272> = dense<64> : vector<4xi64>
; CHECK-SAME:   "dlti.endianness" = "little"
; CHECK-SAME:   "dlti.mangling_mode" = "e"
; CHECK-SAME:   "dlti.stack_alignment" = 128 : i64
; CHECK-SAME:   "dlti.function_pointer_alignment" = #dlti.function_pointer_alignment<32, function_dependent = true>
; CHECK-SAME:   "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64>
target datalayout = "e-m:e-p270:32:64-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-Fn32"

; // -----

; CHECK: dlti.dl_spec =
; CHECK: #dlti.dl_spec<
; CHECK-SAME:   i64 = dense<[64, 128]> : vector<2xi64>
; CHECK-SAME:   !llvm.ptr<270> = dense<[16, 32, 64, 8]> : vector<4xi64>
; CHECK-SAME:   !llvm.ptr<271> = dense<[16, 32, 64, 16]> : vector<4xi64>
; CHECK-SAME:   "dlti.endianness" = "big"
; CHECK-SAME:   "dlti.alloca_memory_space" = 1 : ui64
target datalayout = "A1-E-p270:16:32:64:8-p271:16:32:64-i64:64:128"

; // -----

; CHECK: dlti.dl_spec =
; CHECK: #dlti.dl_spec<
; CHECK-NOT:   "dlti.alloca_memory_space" =
; CHECK-NOT:   "dlti.program_memory_space" =
; CHECK-NOT:   "dlti.global_memory_space" =
; CHECK: }
target datalayout = "A1-A0-P1-P0-G1-G0"

; // -----

; The legacy zero size is optional. A zero ABI alignment means one byte.
; CHECK: !llvm.struct<()> = dense<[8, 128]> : vector<2xi64>
target datalayout = "a0:0:128"

; // -----

; The last aggregate specification wins; preferred defaults to ABI.
; CHECK: !llvm.struct<()> = dense<32> : vector<2xi64>
target datalayout = "a:64:128-a:32"

; // -----

; The last explicit alignment wins for integer and floating-point types too.
; CHECK: i64 = dense<64> : vector<2xi64>
; CHECK-SAME: f80 = dense<32> : vector<2xi64>
target datalayout = "i64:32-f80:128-i64:64-f80:32"

; // -----

; LLVM accepts a zero aggregate size with leading zeros.
; CHECK: !llvm.struct<()> = dense<64> : vector<2xi64>
target datalayout = "a00:64"

; // -----

; Native widths accumulate across entries. Other settings take their last value.
; CHECK: !llvm.ptr<1> = dense<64> : vector<4xi64>
; CHECK-SAME: "dlti.endianness" = "big"
; CHECK-SAME: "dlti.mangling_mode" = "o"
; CHECK-SAME: "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64, 256>
target datalayout = "p1:32:32-p1:64:64-e-E-m:e-m:o-n8:16-n32:64:256"

; // -----

; Leave i1 implicit so its alignment follows the next larger integer width.
; CHECK: #dlti.dl_spec<
; CHECK-NOT: i1 =
; CHECK-SAME: i2 = dense<64> : vector<2xi64>
; CHECK-NOT: i1 =
; CHECK: "dlti.endianness"
target datalayout = "i2:64"

; // -----

; An explicit i1 specification still takes priority.
; CHECK: i1 = dense<8> : vector<2xi64>
; CHECK-SAME: i2 = dense<64> : vector<2xi64>
target datalayout = "i1:8-i2:64"

; // -----

; A zero null pointer is the default. Preserve the rest of the pointer spec.
; CHECK: !llvm.ptr<1> = dense<[32, 32, 64, 16]> : vector<4xi64>
target datalayout = "pz1:32:32:64:16"
