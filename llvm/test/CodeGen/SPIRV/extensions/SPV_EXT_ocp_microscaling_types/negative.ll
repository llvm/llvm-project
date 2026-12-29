; RUN: split-file %s %t

; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/no-ext.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-NO-EXT
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/scalar.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-SCALAR
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/vector.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-VECTOR
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/load-other-user.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-VECTOR
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/volatile-load.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-VECTOR
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/mixed-users.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-MIXED
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/rounding.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-ROUNDING --implicit-check-not="LLVM ERROR"
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/spv-size.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-SPV-SIZE

; CHECK-NO-EXT: LLVM ERROR: OpTypeFloat type with a 4-bit encoding requires the following SPIR-V extension: SPV_EXT_ocp_microscaling_types
; CHECK-SCALAR: error: {{.*}} 4-bit integer operand that is not packed in a wider integer requires SPV_INTEL_int4 or SPV_ALTERA_arbitrary_precision_integers in llvm.convert.to.arbitrary.fp.i4.f16
; CHECK-VECTOR: error: {{.*}} 4-bit integer operand that is not packed in a wider integer requires SPV_INTEL_int4 or SPV_ALTERA_arbitrary_precision_integers in llvm.convert.from.arbitrary.fp.v2f16.v2i4
; CHECK-MIXED: error: {{.*}} 4-bit integer operand that is not packed in a wider integer requires SPV_INTEL_int4 or SPV_ALTERA_arbitrary_precision_integers in llvm.convert.to.arbitrary.fp.v4i4.v4f16
; CHECK-ROUNDING: error: {{.*}} unsupported rounding mode 'round.tonearestaway' in llvm.convert.to.arbitrary.fp.v2i4.v2f16
; CHECK-SPV-SIZE: error: {{.*}} unsupported operand types of a conversion with floating-point encoding 4225

;--- no-ext.ll
define spir_func <2 x half> @f(i8 %x) {
  %v = bitcast i8 %x to <2 x i4>
  %r = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  ret <2 x half> %r
}

;--- scalar.ll
define spir_func i8 @f(half %x) {
  %v = call i4 @llvm.convert.to.arbitrary.fp.i4.f16(half %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  %r = zext i4 %v to i8
  ret i8 %r
}

;--- vector.ll
define spir_func <2 x half> @f(i4 %a, i4 %b) {
  %v0 = insertelement <2 x i4> poison, i4 %a, i32 0
  %v = insertelement <2 x i4> %v0, i4 %b, i32 1
  %r = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  ret <2 x half> %r
}

;--- load-other-user.ll
define spir_func <2 x half> @f(ptr addrspace(1) %p, ptr addrspace(1) %q) {
  %v = load <2 x i4>, ptr addrspace(1) %p
  store <2 x i4> %v, ptr addrspace(1) %q
  %r = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  ret <2 x half> %r
}

;--- volatile-load.ll
define spir_func <2 x half> @f(ptr addrspace(1) %p) {
  %v = load volatile <2 x i4>, ptr addrspace(1) %p
  %r = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  ret <2 x half> %r
}

;--- mixed-users.ll
define spir_func i16 @f(<4 x half> %x, ptr addrspace(1) %p) {
  %v = call <4 x i4> @llvm.convert.to.arbitrary.fp.v4i4.v4f16(<4 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  %a = bitcast <4 x i4> %v to i16
  %b = bitcast <4 x i4> %v to <2 x i8>
  store <2 x i8> %b, ptr addrspace(1) %p
  ret i16 %a
}

;--- rounding.ll
define spir_func i8 @f(<2 x half> %x) {
  %v = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearestaway", i1 true)
  %r = bitcast <2 x i4> %v to i8
  ret i8 %r
}

;--- spv-size.ll
define spir_func <2 x half> @f(i16 %x) {
  %r = call <2 x half> @llvm.spv.convert.from.arbitrary.fp.v2f16.i16(i16 %x, i32 4225)
  ret <2 x half> %r
}
