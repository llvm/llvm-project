; RUN: llc -mtriple=riscv64 -filetype=obj %s -o %t.o
; RUN: llvm-dwarfdump --debug-info %t.o | FileCheck %s
; RUN: llc -mtriple=riscv64 %s -o - | FileCheck --check-prefix=ASM %s

; DW_AT_frame_base is the CFA plus a constant instead of the frame register, so
; DW_OP_fbreg locals stay valid after the epilogue has restored s0 or sp. The
; constant is derived from the same rule emitPrologue emits as CFI, checked by
; the ASM lines:
;   with a frame pointer:    .cfi_def_cfa s0, VarArgsSaveSize  ->  CFA - VarArgsSaveSize
;   without a frame pointer: .cfi_def_cfa_offset StackSize     ->  CFA - StackSize
;
; A local is only described with DW_OP_fbreg when getFrameIndexReference
; addresses it from the frame register. Locals addressed from another register
; (e.g. sp in a frame-pointer function) are DW_OP_bregN and do not use
; DW_AT_frame_base at all.

declare void @sink(ptr)

; Frame pointer, no varargs: frame base is the CFA itself. The local is within
; reach of sp, so it is addressed from sp and described as DW_OP_breg2 rather
; than DW_OP_fbreg.
; ASM-LABEL: withfp:
; ASM:         .cfi_def_cfa s0, 0
; ASM:         lw a0, 12(sp)
; CHECK:       DW_AT_frame_base (DW_OP_call_frame_cfa)
; CHECK-NEXT:  DW_AT_name ("withfp")
; CHECK:       DW_AT_location (DW_OP_breg2 X2+12)
define i32 @withfp() #0 !dbg !10 {
  %a = alloca i32
    #dbg_declare(ptr %a, !11, !DIExpression(), !12)
  call void @sink(ptr %a), !dbg !12
  %v = load i32, ptr %a, !dbg !12
  ret i32 %v, !dbg !12
}

; Frame pointer forced by a variable-sized object: sp is not stable, so the
; local is addressed from s0 and described as DW_OP_fbreg.
; ASM-LABEL: dynalloca:
; ASM:         .cfi_def_cfa s0, 0
; ASM:         lw a0, -28(s0)
; CHECK:       DW_AT_frame_base (DW_OP_call_frame_cfa)
; CHECK-NEXT:  DW_AT_name ("dynalloca")
; CHECK:       DW_AT_location (DW_OP_fbreg -28)
define i32 @dynalloca(i32 %n) !dbg !20 {
  %a = alloca i32
  %buf = alloca i32, i32 %n
    #dbg_declare(ptr %a, !21, !DIExpression(), !22)
  call void @sink(ptr %a), !dbg !22
  call void @sink(ptr %buf), !dbg !22
  %v = load i32, ptr %a, !dbg !22
  ret i32 %v, !dbg !22
}

; No frame pointer: sp = CFA - StackSize.
; ASM-LABEL: nofp:
; ASM:         .cfi_def_cfa_offset 16
; ASM:         lw a0, 4(sp)
; CHECK:       DW_AT_frame_base (DW_OP_call_frame_cfa, DW_OP_consts -16, DW_OP_plus)
; CHECK-NEXT:  DW_AT_name ("nofp")
; CHECK:       DW_AT_location (DW_OP_fbreg +4)
define i32 @nofp() #1 !dbg !30 {
  %a = alloca i32
    #dbg_declare(ptr %a, !31, !DIExpression(), !32)
  call void @sink(ptr %a), !dbg !32
  %v = load i32, ptr %a, !dbg !32
  ret i32 %v, !dbg !32
}

; Frame pointer with varargs: s0 = CFA - VarArgsSaveSize (a1-a7 saved and
; padded to 64 bytes).
; ASM-LABEL: va:
; ASM:         .cfi_def_cfa s0, 64
; CHECK:       DW_AT_frame_base (DW_OP_call_frame_cfa, DW_OP_consts -64, DW_OP_plus)
; CHECK-NEXT:  DW_AT_name ("va")
define i32 @va(i32 %n, ...) #0 !dbg !40 {
  %a = alloca i32
    #dbg_declare(ptr %a, !41, !DIExpression(), !42)
  call void @sink(ptr %a), !dbg !42
  %v = load i32, ptr %a, !dbg !42
  ret i32 %v, !dbg !42
}

; No frame pointer with a scalable vector stack object: the CFA is an
; expression involving vlenb, so the register form is kept.
; ASM-LABEL: rvv:
; ASM:         .cfi_escape {{.*}} # sp + 48 + 1 * vlenb
; CHECK:       DW_AT_frame_base (DW_OP_reg2 X2)
; CHECK-NEXT:  DW_AT_name ("rvv")
define i32 @rvv() #2 !dbg !50 {
  %vec = alloca <vscale x 2 x i32>
  %a = alloca i32
    #dbg_declare(ptr %a, !51, !DIExpression(), !52)
  call void @sink(ptr %vec), !dbg !52
  call void @sink(ptr %a), !dbg !52
  %v = load i32, ptr %a, !dbg !52
  ret i32 %v, !dbg !52
}

attributes #0 = { "frame-pointer"="all" }
attributes #1 = { "frame-pointer"="none" }
attributes #2 = { "frame-pointer"="none" "target-features"="+v" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "frame-base.c", directory: "/")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !5)
!5 = !{!6}
!6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!7 = !DISubroutineType(types: !8)
!8 = !{!6, !6, null}
!9 = !DISubroutineType(types: !13)
!13 = !{!6, !6}

!10 = distinct !DISubprogram(name: "withfp", file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!11 = !DILocalVariable(name: "a", scope: !10, file: !1, line: 1, type: !6)
!12 = !DILocation(line: 1, scope: !10)

!20 = distinct !DISubprogram(name: "dynalloca", file: !1, line: 2, type: !9, scopeLine: 2, spFlags: DISPFlagDefinition, unit: !0)
!21 = !DILocalVariable(name: "a", scope: !20, file: !1, line: 2, type: !6)
!22 = !DILocation(line: 2, scope: !20)

!30 = distinct !DISubprogram(name: "nofp", file: !1, line: 3, type: !4, scopeLine: 3, spFlags: DISPFlagDefinition, unit: !0)
!31 = !DILocalVariable(name: "a", scope: !30, file: !1, line: 3, type: !6)
!32 = !DILocation(line: 3, scope: !30)

!40 = distinct !DISubprogram(name: "va", file: !1, line: 4, type: !7, scopeLine: 4, spFlags: DISPFlagDefinition, unit: !0)
!41 = !DILocalVariable(name: "a", scope: !40, file: !1, line: 4, type: !6)
!42 = !DILocation(line: 4, scope: !40)

!50 = distinct !DISubprogram(name: "rvv", file: !1, line: 5, type: !4, scopeLine: 5, spFlags: DISPFlagDefinition, unit: !0)
!51 = !DILocalVariable(name: "a", scope: !50, file: !1, line: 5, type: !6)
!52 = !DILocation(line: 5, scope: !50)
