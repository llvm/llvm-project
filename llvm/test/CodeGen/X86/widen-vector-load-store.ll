; RUN: llc -o /dev/null %s -mtriple=x86_64-- -mcpu=x86-64-v3 \
; RUN:   -debug-only=legalize-types 2>&1 | FileCheck %s --check-prefix=CHECK-LEGALIZATION
; RUN: llc < %s -mtriple=x86_64-- -mcpu=x86-64-v3 -verify-machineinstrs | FileCheck %s
; REQUIRES: asserts

; Verify that widening smaller vector loads and stores does not trigger an
; assertion during legalization.
;
; The loaded <2 x i32> is widened to <4 x i32> by padding with poison lanes.
; CHECK-LEGALIZATION: Legalizing node: {{.*}}: v2i32,ch = load<
; CHECK-LEGALIZATION: Legalizing node: {{.*}}: v4i32 = concat_vectors {{.*}}, poison:v2i32
define <2 x i32> @widen_vector_load_v2i32(ptr %p) {
; CHECK-LABEL: widen_vector_load_v2i32:
; CHECK:       vmovsd (%rdi), %xmm0
; CHECK-NEXT:  retq
  %v = load <2 x i32>, ptr %p, align 64
  ret <2 x i32> %v
}

; The widened store value is reduced to <2 x i32> before the atomic store.
; CHECK-LEGALIZATION: Legalizing node: [[WIDE:t[0-9]+]]: v4i32,ch = CopyFromReg
; CHECK-LEGALIZATION: Legalizing node: {{.*}}: v2i32 = extract_subvector [[WIDE]], Constant:i64<0>
define void @widen_vector_store_v2i32(ptr %p, <2 x i32> %v) {
; CHECK-LABEL: widen_vector_store_v2i32:
; CHECK:       vmovlps %xmm0, (%rdi)
; CHECK-NEXT:  retq
  store atomic <2 x i32> %v, ptr %p release, align 8
  ret void
}
