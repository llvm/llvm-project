; RUN: llc < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -filetype=obj < %s | llvm-readobj --codeview - | FileCheck %s --check-prefix=OBJ

; Make sure that llc can emit FPO data for functions that spill XMM
; callee-saved registers in the prologue. On 32-bit x86, these functions can
; spill such registers:
; - x86_regcallcc functions and cfguard_checkcc functions (XMM4-XMM7).
; - x86_intrcc functions and "no_caller_saved_registers" functions, without
;   AVX (XMM0-XMM7).
;
; FPO data cannot record an XMM register spill. Thus, a spill must not get a
; .cv_fpo_* directive. The spill slots are part of the frame memory, and the
; other directives include this memory in their data. There must be only one
; .cv_fpo_endprologue, after the spills. Before the correction, this input
; caused a failure of the assertion "SEH_SaveXMM incompatible with FPO data".
; Refer to https://github.com/llvm/llvm-project/issues/63958.

; C source:
; void g(void);
; __attribute__((regcall)) void regcall_xmm(void) {
;   g();
; }
; // -fno-omit-frame-pointer
; __attribute__((regcall)) void regcall_fp_csr(void) {
;   __asm__ volatile("" ::: "esi", "xmm6");
; }
; // -mavx2
; __attribute__((regcall)) void regcall_avx(void) {
;   __asm__ volatile("" ::: "xmm4");
; }
; __attribute__((interrupt)) void intr_xmm(int *frame) {
;   __asm__ volatile("" ::: "xmm0");
; }
; __attribute__((no_caller_saved_registers)) void ncsr_xmm(void) {
;   __asm__ volatile("" ::: "xmm1");
; }
; __attribute__((regcall)) void regcall_csr(void) {
;   __asm__ volatile("" ::: "ebx", "esi", "xmm6");
; }

target triple = "i686-pc-windows-msvc"

declare void @g()

; The call can change XMM4-XMM7. Thus, the function spills these four
; registers. The frame uses ESP. The spill slots are part of LocalSize, and
; SavedRegsSize is 0.

define x86_regcallcc void @regcall_xmm() #0 !dbg !6 {
entry:
  call void @g(), !dbg !7
  ret void, !dbg !7
}

; ASM-LABEL: _regcall_xmm:
; ASM:         .cv_fpo_proc    _regcall_xmm 0
; ASM:         subl    $64, %esp
; ASM-NEXT:    .cv_fpo_stackalloc      64
; ASM-NEXT:    movups  %xmm7, 48(%esp)
; ASM-NEXT:    movups  %xmm6, 32(%esp)
; ASM-NEXT:    movups  %xmm5, 16(%esp)
; ASM-NEXT:    movups  %xmm4, (%esp)
; ASM-NEXT:    .cv_fpo_endprologue
; ASM-NOT:     .cv_fpo_
; ASM:         calll   _g
; ASM-NEXT:    movups  (%esp), %xmm4
; ASM-NEXT:    movups  16(%esp), %xmm5
; ASM-NEXT:    movups  32(%esp), %xmm6
; ASM-NEXT:    movups  48(%esp), %xmm7
; ASM-NEXT:    addl    $64, %esp
; ASM-NEXT:    retl
; ASM-NOT:     .cv_fpo_
; ASM:         .cv_fpo_endproc

; OBJ-LABEL: SubSectionType: FrameData (0xF5)
; OBJ-NEXT: SubSectionSize:
; OBJ-NEXT: LinkageName: _regcall_xmm
; OBJ-NEXT: FrameData {
; OBJ-NEXT:   RvaStart: 0x0
; OBJ-NEXT:   CodeSize: 0x32
; OBJ-NEXT:   LocalSize: 0x0
; OBJ-NEXT:   ParamsSize: 0x0
; OBJ-NEXT:   MaxStackSize: 0x0
; OBJ-NEXT:   PrologSize: 0x16
; OBJ-NEXT:   SavedRegsSize: 0x0
; OBJ-NEXT:   Flags [ (0x4)
; OBJ-NEXT:     IsFunctionStart (0x4)
; OBJ-NEXT:   ]
; OBJ-NEXT:   FrameFunc [
; OBJ-NEXT:     $T0 .raSearch =
; OBJ-NEXT:     $eip $T0 ^ =
; OBJ-NEXT:     $esp $T0 4 + =
; OBJ-NEXT:   ]
; OBJ-NEXT: }
; OBJ-NEXT: FrameData {
; OBJ-NEXT:   RvaStart: 0x3
; OBJ-NEXT:   CodeSize: 0x2F
; OBJ-NEXT:   LocalSize: 0x40
; OBJ-NEXT:   ParamsSize: 0x0
; OBJ-NEXT:   MaxStackSize: 0x0
; OBJ-NEXT:   PrologSize: 0x13
; OBJ-NEXT:   SavedRegsSize: 0x0
; OBJ-NEXT:   Flags [ (0x0)
; OBJ-NEXT:   ]
; OBJ-NEXT:   FrameFunc [
; OBJ-NEXT:     $T0 .raSearch =
; OBJ-NEXT:     $eip $T0 ^ =
; OBJ-NEXT:     $esp $T0 4 + =
; OBJ-NEXT:   ]
; OBJ-NEXT: }
; OBJ-NOT: FrameData

; The frame uses EBP, and the function pushes a GPR before the XMM spill.
; SavedRegsSize includes only the pushes.

define x86_regcallcc void @regcall_fp_csr() #1 !dbg !8 {
entry:
  call void asm sideeffect "", "~{esi},~{xmm6}"(), !dbg !9
  ret void, !dbg !9
}

; ASM-LABEL: _regcall_fp_csr:
; ASM:         .cv_fpo_proc    _regcall_fp_csr 0
; ASM:         pushl   %ebp
; ASM-NEXT:    .cv_fpo_pushreg %ebp
; ASM-NEXT:    movl    %esp, %ebp
; ASM-NEXT:    .cv_fpo_setframe        %ebp
; ASM:         pushl   %esi
; ASM-NEXT:    .cv_fpo_pushreg %esi
; ASM-NEXT:    subl    $16, %esp
; ASM-NEXT:    .cv_fpo_stackalloc      16
; ASM-NEXT:    movups  %xmm6, -20(%ebp)
; ASM-NEXT:    .cv_fpo_endprologue
; ASM-NOT:     .cv_fpo_
; ASM:         movups  -20(%ebp), %xmm6
; ASM-NEXT:    addl    $16, %esp
; ASM-NEXT:    popl    %esi
; ASM-NEXT:    popl    %ebp
; ASM-NEXT:    retl
; ASM-NOT:     .cv_fpo_
; ASM:         .cv_fpo_endproc

; OBJ-LABEL: SubSectionType: FrameData (0xF5)
; OBJ-NEXT: SubSectionSize:
; OBJ-NEXT: LinkageName: _regcall_fp_csr
; OBJ-NEXT: FrameData {
; OBJ-NEXT:   RvaStart: 0x0
; OBJ-NEXT:   CodeSize: 0x15
; OBJ-NEXT:   LocalSize: 0x0
; OBJ-NEXT:   ParamsSize: 0x0
; OBJ-NEXT:   MaxStackSize: 0x0
; OBJ-NEXT:   PrologSize: 0xB
; OBJ-NEXT:   SavedRegsSize: 0x0
; OBJ-NEXT:   Flags [ (0x4)
; OBJ-NEXT:     IsFunctionStart (0x4)
; OBJ-NEXT:   ]
; OBJ-NEXT:   FrameFunc [
; OBJ-NEXT:     $T0 .raSearch =
; OBJ-NEXT:     $eip $T0 ^ =
; OBJ-NEXT:     $esp $T0 4 + =
; OBJ-NEXT:   ]
; OBJ-NEXT: }
; OBJ-NEXT: FrameData {
; OBJ-NEXT:   RvaStart: 0x1
; OBJ-NEXT:   CodeSize: 0x14
; OBJ-NEXT:   LocalSize: 0x0
; OBJ-NEXT:   ParamsSize: 0x0
; OBJ-NEXT:   MaxStackSize: 0x0
; OBJ-NEXT:   PrologSize: 0xA
; OBJ-NEXT:   SavedRegsSize: 0x4
; OBJ-NEXT:   Flags [ (0x0)
; OBJ-NEXT:   ]
; OBJ-NEXT:   FrameFunc [
; OBJ-NEXT:     $T0 .raSearch =
; OBJ-NEXT:     $eip $T0 ^ =
; OBJ-NEXT:     $esp $T0 4 + =
; OBJ-NEXT:     $ebp $T0 4 - ^ =
; OBJ-NEXT:   ]
; OBJ-NEXT: }
; OBJ-NEXT: FrameData {
; OBJ-NEXT:   RvaStart: 0x3
; OBJ-NEXT:   CodeSize: 0x12
; OBJ-NEXT:   LocalSize: 0x0
; OBJ-NEXT:   ParamsSize: 0x0
; OBJ-NEXT:   MaxStackSize: 0x0
; OBJ-NEXT:   PrologSize: 0x8
; OBJ-NEXT:   SavedRegsSize: 0x4
; OBJ-NEXT:   Flags [ (0x0)
; OBJ-NEXT:   ]
; OBJ-NEXT:   FrameFunc [
; OBJ-NEXT:     $T0 $ebp 4 + =
; OBJ-NEXT:     $eip $T0 ^ =
; OBJ-NEXT:     $esp $T0 4 + =
; OBJ-NEXT:     $ebp $T0 4 - ^ =
; OBJ-NEXT:   ]
; OBJ-NEXT: }
; OBJ-NEXT: FrameData {
; OBJ-NEXT:   RvaStart: 0x4
; OBJ-NEXT:   CodeSize: 0x11
; OBJ-NEXT:   LocalSize: 0x0
; OBJ-NEXT:   ParamsSize: 0x0
; OBJ-NEXT:   MaxStackSize: 0x0
; OBJ-NEXT:   PrologSize: 0x7
; OBJ-NEXT:   SavedRegsSize: 0x8
; OBJ-NEXT:   Flags [ (0x0)
; OBJ-NEXT:   ]
; OBJ-NEXT:   FrameFunc [
; OBJ-NEXT:     $T0 $ebp 4 + =
; OBJ-NEXT:     $eip $T0 ^ =
; OBJ-NEXT:     $esp $T0 4 + =
; OBJ-NEXT:     $ebp $T0 4 - ^ =
; OBJ-NEXT:     $esi $T0 8 - ^ =
; OBJ-NEXT:   ]
; OBJ-NEXT: }
; OBJ-NOT: FrameData

; With AVX, the spill instruction uses the VEX encoding, but the register is
; an XMM register.

define x86_regcallcc void @regcall_avx() #2 !dbg !10 {
entry:
  call void asm sideeffect "", "~{xmm4}"(), !dbg !11
  ret void, !dbg !11
}

; ASM-LABEL: _regcall_avx:
; ASM:         .cv_fpo_proc    _regcall_avx 0
; ASM:         subl    $16, %esp
; ASM-NEXT:    .cv_fpo_stackalloc      16
; ASM-NEXT:    vmovups %xmm4, (%esp)
; ASM-NEXT:    .cv_fpo_endprologue
; ASM-NOT:     .cv_fpo_
; ASM:         vmovups (%esp), %xmm4
; ASM-NEXT:    addl    $16, %esp
; ASM-NEXT:    retl
; ASM-NOT:     .cv_fpo_
; ASM:         .cv_fpo_endproc

; OBJ-LABEL: SubSectionType: FrameData (0xF5)
; OBJ-NEXT: SubSectionSize:
; OBJ-NEXT: LinkageName: _regcall_avx
; OBJ:        LocalSize: 0x10
; OBJ-NEXT:   ParamsSize: 0x0
; OBJ-NEXT:   MaxStackSize: 0x0
; OBJ-NEXT:   PrologSize: 0x5
; OBJ-NEXT:   SavedRegsSize: 0x0
; OBJ-NOT: FrameData

; An interrupt handler aligns the stack pointer in the prologue. Thus, the
; spill uses an EBP-relative address, and the spill follows .cv_fpo_stackalign.

define x86_intrcc void @intr_xmm(ptr byval(i32) %frame) #0 !dbg !12 {
entry:
  call void asm sideeffect "", "~{xmm0}"(), !dbg !13
  ret void, !dbg !13
}

; ASM-LABEL: _intr_xmm:
; ASM:         .cv_fpo_proc    _intr_xmm 20
; ASM:         pushl   %ebp
; ASM-NEXT:    .cv_fpo_pushreg %ebp
; ASM-NEXT:    movl    %esp, %ebp
; ASM-NEXT:    .cv_fpo_setframe        %ebp
; ASM-NEXT:    andl    $-16, %esp
; ASM-NEXT:    .cv_fpo_stackalign      16
; ASM-NEXT:    subl    $16, %esp
; ASM-NEXT:    .cv_fpo_stackalloc      16
; ASM-NEXT:    movups  %xmm0, -16(%ebp)
; ASM-NEXT:    .cv_fpo_endprologue
; ASM-NOT:     .cv_fpo_
; ASM:         movups  -16(%ebp), %xmm0
; ASM-NEXT:    movl    %ebp, %esp
; ASM-NEXT:    popl    %ebp
; ASM-NEXT:    iretl
; ASM-NOT:     .cv_fpo_
; ASM:         .cv_fpo_endproc

; OBJ-LABEL: SubSectionType: FrameData (0xF5)
; OBJ-NEXT: SubSectionSize:
; OBJ-NEXT: LinkageName: _intr_xmm
; OBJ:        RvaStart: 0x6
; OBJ:        PrologSize: 0x7
; OBJ-NEXT:   SavedRegsSize: 0x4
; OBJ:        FrameFunc [
; OBJ-NEXT:     $T1 $ebp 4 + =
; OBJ-NEXT:     $T0 $T1 4 - 16 @ =
; OBJ-NEXT:     $eip $T1 ^ =
; OBJ-NEXT:     $esp $T1 4 + =
; OBJ-NEXT:     $ebp $T1 4 - ^ =
; OBJ-NEXT:   ]
; OBJ-NEXT: }
; OBJ-NOT: FrameData

define void @ncsr_xmm() #3 !dbg !14 {
entry:
  call void asm sideeffect "", "~{xmm1}"(), !dbg !15
  ret void, !dbg !15
}

; ASM-LABEL: _ncsr_xmm:
; ASM:         .cv_fpo_proc    _ncsr_xmm 0
; ASM:         subl    $16, %esp
; ASM-NEXT:    .cv_fpo_stackalloc      16
; ASM-NEXT:    movups  %xmm1, (%esp)
; ASM-NEXT:    .cv_fpo_endprologue
; ASM-NOT:     .cv_fpo_
; ASM:         movups  (%esp), %xmm1
; ASM-NEXT:    addl    $16, %esp
; ASM-NEXT:    retl
; ASM-NOT:     .cv_fpo_
; ASM:         .cv_fpo_endproc

; OBJ-LABEL: SubSectionType: FrameData (0xF5)
; OBJ-NEXT: SubSectionSize:
; OBJ-NEXT: LinkageName: _ncsr_xmm
; OBJ:        LocalSize: 0x10
; OBJ-NEXT:   ParamsSize: 0x0
; OBJ-NEXT:   MaxStackSize: 0x0
; OBJ-NEXT:   PrologSize: 0x4
; OBJ-NEXT:   SavedRegsSize: 0x0
; OBJ-NOT: FrameData

; The frame uses ESP, and the function pushes two GPRs before the XMM spill.
; The unwinder adds LocalSize and SavedRegsSize to find the return address.
; LocalSize includes the XMM spill slot.

define x86_regcallcc void @regcall_csr() #0 !dbg !16 {
entry:
  call void asm sideeffect "", "~{ebx},~{esi},~{xmm6}"(), !dbg !17
  ret void, !dbg !17
}

; ASM-LABEL: _regcall_csr:
; ASM:         .cv_fpo_proc    _regcall_csr 0
; ASM:         pushl   %ebx
; ASM-NEXT:    .cv_fpo_pushreg %ebx
; ASM-NEXT:    pushl   %esi
; ASM-NEXT:    .cv_fpo_pushreg %esi
; ASM-NEXT:    subl    $16, %esp
; ASM-NEXT:    .cv_fpo_stackalloc      16
; ASM-NEXT:    movups  %xmm6, (%esp)
; ASM-NEXT:    .cv_fpo_endprologue
; ASM-NOT:     .cv_fpo_
; ASM:         movups  (%esp), %xmm6
; ASM-NEXT:    addl    $16, %esp
; ASM-NEXT:    popl    %esi
; ASM-NEXT:    popl    %ebx
; ASM-NEXT:    retl
; ASM-NOT:     .cv_fpo_
; ASM:         .cv_fpo_endproc

; OBJ-LABEL: SubSectionType: FrameData (0xF5)
; OBJ-NEXT: SubSectionSize:
; OBJ-NEXT: LinkageName: _regcall_csr
; OBJ:        RvaStart: 0x5
; OBJ-NEXT:   CodeSize: 0xE
; OBJ-NEXT:   LocalSize: 0x10
; OBJ-NEXT:   ParamsSize: 0x0
; OBJ-NEXT:   MaxStackSize: 0x0
; OBJ-NEXT:   PrologSize: 0x4
; OBJ-NEXT:   SavedRegsSize: 0x8
; OBJ-NEXT:   Flags [ (0x0)
; OBJ-NEXT:   ]
; OBJ-NEXT:   FrameFunc [
; OBJ-NEXT:     $T0 .raSearch =
; OBJ-NEXT:     $eip $T0 ^ =
; OBJ-NEXT:     $esp $T0 4 + =
; OBJ-NEXT:     $ebx $T0 4 - ^ =
; OBJ-NEXT:     $esi $T0 8 - ^ =
; OBJ-NEXT:   ]
; OBJ-NEXT: }
; OBJ-NOT: FrameData
; OBJ:      FrameProcSym {
; OBJ:        TotalFrameBytes: 0x10
; OBJ:        BytesOfCalleeSavedRegisters: 0x8

attributes #0 = { nounwind "target-features"="+sse2" }
attributes #1 = { nounwind "frame-pointer"="all" "target-features"="+sse2" }
attributes #2 = { nounwind "target-features"="+avx2" }
attributes #3 = { nounwind "no_caller_saved_registers" "target-features"="+sse2" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 2, !"CodeView", i32 1}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !5)
!5 = !{null}
!6 = distinct !DISubprogram(name: "regcall_xmm", scope: !1, file: !1, line: 2, type: !4, scopeLine: 2, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!7 = !DILocation(line: 3, scope: !6)
!8 = distinct !DISubprogram(name: "regcall_fp_csr", scope: !1, file: !1, line: 6, type: !4, scopeLine: 6, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!9 = !DILocation(line: 7, scope: !8)
!10 = distinct !DISubprogram(name: "regcall_avx", scope: !1, file: !1, line: 9, type: !4, scopeLine: 9, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!11 = !DILocation(line: 10, scope: !10)
!12 = distinct !DISubprogram(name: "intr_xmm", scope: !1, file: !1, line: 13, type: !4, scopeLine: 13, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!13 = !DILocation(line: 14, scope: !12)
!14 = distinct !DISubprogram(name: "ncsr_xmm", scope: !1, file: !1, line: 16, type: !4, scopeLine: 16, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!15 = !DILocation(line: 17, scope: !14)
!16 = distinct !DISubprogram(name: "regcall_csr", scope: !1, file: !1, line: 19, type: !4, scopeLine: 19, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!17 = !DILocation(line: 20, scope: !16)
