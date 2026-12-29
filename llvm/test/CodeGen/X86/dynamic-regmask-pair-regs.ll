; RUN: split-file %s %t
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -mattr=+avx512f -stop-after=finalize-isel < %t/x86_64.ll | FileCheck %s --check-prefix=CHECK64
; RUN: llc -mtriple=i386-unknown-linux-gnu -stop-after=finalize-isel < %t/i386.ll | FileCheck %s --check-prefix=CHECK32

;--- x86_64.ll

; Check that disabling a register that is part of a RegisterTuples pair ($k1 in
; $k0_k1) removes $k1 and $k0_k1 from the call's CustomRegMask without removing
; its non-overlapping sibling $k0.

define intel_ocl_bicc void @callee_k1(<16 x i1> %m) "no_caller_saved_registers" nounwind {
  ret void
}
; CHECK64-LABEL: name: callee_k1
; CHECK64: calleeSavedRegisters:
; CHECK64-NOT: '$k1'
; CHECK64: '$k0', '$k2'
; CHECK64: body:

define void @caller_k1(<16 x i1> %m) nounwind {
  call intel_ocl_bicc void @callee_k1(<16 x i1> %m) "no_caller_saved_registers"
  ret void
}
; CHECK64-LABEL: name: caller_k1
; CHECK64: CALL64pcrel32 target-flags(x86-plt) @callee_k1, CustomRegMask({{.*}},$ymm15,$k0,$k2,$k3,$k4,$k5,$k6,$k7,{{.*}}$zmm31,$k2_k3,$k4_k5,$k6_k7), implicit $rsp, implicit $ssp, implicit $k1

; Check that disabling a GPR sub-register ($al) still removes non-aliasing
; sibling sub-registers ($ah, $hax) of the enclosing GPR CSR ($rax).
declare preserve_allcc i8 @callee_al() nounwind

define i8 @caller_al() nounwind {
  %r = call preserve_allcc i8 @callee_al()
  ret i8 %r
}
; CHECK64-LABEL: name: caller_al
; CHECK64: CALL64pcrel32 target-flags(x86-plt) @callee_al, CustomRegMask($bh,$bl,$bp,$bph,$bpl,$bx,$ch,$cl,$cx,$dh,$di,$dih,$dil,$dl,$dx,$ebp,$ebx,$ecx,$edi,$edx,$esi,$hbp,$hbx,$hcx,$hdi,$hdx,$hsi,$rbp,$rbx,$rcx,$rdi,$rdx,$rsi,$si,$sih,$sil,$r8,$r9,$r10,$r12,$r13,$r14,$r15,{{.*}}), implicit $rsp, implicit $ssp, implicit-def $rsp, implicit-def $ssp, implicit-def $al

;--- i386.ll

; Check that on 32-bit x86, disabling $al still removes all sibling
; sub-registers ($ah, $hax) of the enclosing 32-bit GPR CSR ($eax).
declare i8 @callee_al_32() "no_caller_saved_registers" nounwind

define i8 @caller_al_32() nounwind {
  %r = call i8 @callee_al_32() "no_caller_saved_registers"
  ret i8 %r
}
; CHECK32-LABEL: name: caller_al_32
; CHECK32: CALLpcrel32 target-flags(x86-plt) @callee_al_32, CustomRegMask($bh,$bl,$bp,$bph,$bpl,$bx,$ch,$cl,$cx,$dh,$di,$dih,$dil,$dl,$dx,$ebp,$ebx,$ecx,$edi,$edx,$esi,$hbp,$hbx,$hcx,$hdi,$hdx,$hsi,$si,$sih,$sil), implicit $esp, implicit $ssp, implicit-def $esp, implicit-def $ssp, implicit-def $al
