; RUN: split-file %s %t

; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/no-ext.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-NO-EXT
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %t/e4m3.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-E4M3
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %t/e5m2fnuz.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-E5M2FNUZ
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %t/e2m1.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-E2M1
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %t/rounding.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-ROUNDING
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %t/spv-encoding.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-SPV-ENCODING
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %t/spv-rounding.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-SPV-ROUNDING
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %t/spv-width.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-SPV-TYPES
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %t/spv-count.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-SPV-TYPES

; CHECK-NO-EXT: LLVM ERROR: OpTypeFloat type with an 8-bit encoding requires the following SPIR-V extension: SPV_EXT_float8
; CHECK-E4M3: error: {{.*}} unsupported floating-point format 'Float8E4M3' in llvm.convert.to.arbitrary.fp.i8.f16
; CHECK-E5M2FNUZ: error: {{.*}} unsupported floating-point format 'Float8E5M2FNUZ' in llvm.convert.from.arbitrary.fp.f16.i8
; CHECK-E2M1: error: {{.*}} unsupported floating-point format 'Float4E2M1FN' in llvm.convert.to.arbitrary.fp.i4.f16
; CHECK-ROUNDING: error: {{.*}} unsupported rounding mode 'round.tonearestaway' in llvm.convert.to.arbitrary.fp.i8.f16
; CHECK-SPV-ENCODING: error: {{.*}} unsupported floating-point encoding 0
; CHECK-SPV-ROUNDING: error: {{.*}} unsupported rounding mode 7
; CHECK-SPV-TYPES: error: {{.*}} unsupported operand types of an 8-bit floating-point conversion

;--- no-ext.ll
define spir_func half @f(i8 %x) {
  %r = call half @llvm.convert.from.arbitrary.fp.f16.i8(i8 %x, metadata !"Float8E5M2")
  ret half %r
}

;--- e4m3.ll
define spir_func i8 @f(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E4M3", metadata !"round.tonearest", i1 false)
  ret i8 %r
}

;--- e5m2fnuz.ll
define spir_func half @f(i8 %x) {
  %r = call half @llvm.convert.from.arbitrary.fp.f16.i8(i8 %x, metadata !"Float8E5M2FNUZ")
  ret half %r
}

;--- e2m1.ll
define spir_func i4 @f(half %x) {
  %r = call i4 @llvm.convert.to.arbitrary.fp.i4.f16(half %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 false)
  ret i4 %r
}

;--- rounding.ll
define spir_func i8 @f(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E4M3FN", metadata !"round.tonearestaway", i1 false)
  ret i8 %r
}

;--- spv-encoding.ll
define spir_func half @f(i8 %x) {
  %r = call half @llvm.spv.convert.from.arbitrary.fp.f16.i8(i8 %x, i32 0)
  ret half %r
}

;--- spv-rounding.ll
define spir_func i8 @f(half %x) {
  %r = call i8 @llvm.spv.convert.to.arbitrary.fp.i8.f16(half %x, i32 4214, i32 7, i1 false)
  ret i8 %r
}

;--- spv-width.ll
define spir_func half @f(i16 %x) {
  %r = call half @llvm.spv.convert.from.arbitrary.fp.f16.i16(i16 %x, i32 4215)
  ret half %r
}

;--- spv-count.ll
define spir_func <2 x i8> @f(<4 x half> %x) {
  %r = call <2 x i8> @llvm.spv.convert.to.arbitrary.fp.v2i8.v4f16(<4 x half> %x, i32 4214, i32 0, i1 false)
  ret <2 x i8> %r
}
