; RUN: llc < %s -mtriple=x86_64-unknown-unknown -stop-after x86-expand-pseudo \
; RUN:   -mattr=+acev1,+amx-tile,+amx-int8,+avx512f -o - | FileCheck %s

; LDTILECFG and TILERELEASE run bsr_init() only when XCR0[SCALEDATA] is set,
; so the reset belongs to ACE alone. Both features are on here, which leaves
; the programming model, not the subtarget, to decide.

; CHECK-LABEL: name: ace_kernel
; CHECK: LDTILECFG {{.*}}implicit-def dead $bsr0
; CHECK: TILERELEASE {{.*}}implicit-def dead $bsr0
define void @ace_kernel(ptr %out, <64 x i8> %hi, <64 x i8> %lo) nounwind {
  %t = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d = call x86_amx @llvm.x86.acev1.top4mxbf8ps.internal(i16 16, i16 64, i8 0, x86_amx %t, <64 x i8> %hi, <64 x i8> %lo)
  %r = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d, i32 0)
  store volatile <16 x i32> %r, ptr %out, align 64
  ret void
}

; A plain AMX function has no scale register to reset, so its config and
; release must stay exactly as they are without ACE.
; CHECK-LABEL: name: amx_kernel
; CHECK-NOT: $bsr0
define i16 @amx_kernel(i16 %row, i16 %col) nounwind {
  %t0 = call x86_amx @llvm.x86.tilezero.internal(i16 %row, i16 %col)
  %t1 = call x86_amx @llvm.x86.tilezero.internal(i16 %row, i16 %col)
  %t2 = call x86_amx @llvm.x86.tilezero.internal(i16 %row, i16 %col)
  %d = call x86_amx @llvm.x86.tdpbssd.internal(i16 %row, i16 %col, i16 %col, x86_amx %t2, x86_amx %t0, x86_amx %t1)
  %r = add i16 %row, %col
  ret i16 %r
}

declare x86_amx @llvm.x86.tilezero.internal(i16, i16)
declare x86_amx @llvm.x86.tdpbssd.internal(i16, i16, i16, x86_amx, x86_amx, x86_amx)
declare x86_amx @llvm.x86.acev1.tilezero.internal(i16, i16)
declare x86_amx @llvm.x86.acev1.top4mxbf8ps.internal(i16, i16, i8, x86_amx, <64 x i8>, <64 x i8>)
declare <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16, i16, x86_amx, i32)
