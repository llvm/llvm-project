; RUN: llc -mcpu=sm_100 -stop-after=machine-cse < %s | FileCheck %s
; RUN: llc -enable-new-pm -mcpu=sm_100 -stop-after=machine-cse < %s | FileCheck %s
; RUN: llc -mcpu=sm_100 < %s | FileCheck %s --check-prefix=DWARF
; RUN: llc -mcpu=sm_100 -machine-cse-inverted-compares=false < %s \
; RUN:   | FileCheck %s --check-prefix=DWARF-DISABLED
; RUN: %if ptxas-sm_100 %{ llc < %s -mcpu=sm_100 | %ptxas-verify -arch=sm_100 %}

; The debug value of the eliminated `ne` compare must describe the inverse of
; the `eq` compare that replaces it.
; NVPTX emits DWARF 2, which cannot express DW_OP_stack_value, so the inverted
; value has no location in the emitted DWARF.

target triple = "nvptx64-nvidia-cuda"

; CHECK-LABEL: name: f
; CHECK:       [[P:%[0-9]+]]:b1 = SETP_i32 {{.*}}, 0
; CHECK:       CBranch [[P]], %bb.{{[0-9]+}}, 0
; CHECK-NOT:   SETP_i32
; CHECK:       DBG_VALUE [[P]], $noreg, ![[#]], !DIExpression(DW_OP_constu, 1, DW_OP_xor, DW_OP_stack_value)
; CHECK:       CBranch [[P]], %bb.{{[0-9]+}}, 1

; DWARF:       //DEBUG_VALUE: f:c <- [DW_OP_constu 1, DW_OP_xor, DW_OP_stack_value]
; DWARF-NOT:   .section .debug_loc
; DWARF:       .section .debug_info
; DWARF:       DW_TAG_variable
; DWARF-NEXT:  // DW_AT_name

; DWARF-DISABLED:      //DEBUG_VALUE: f:c <- %{{[0-9]+}}
; DWARF-DISABLED:      .section .debug_loc
; DWARF-DISABLED-NEXT: {
; DWARF-DISABLED-NEXT: $L__debug_loc0:
; DWARF-DISABLED:      .section .debug_info
; DWARF-DISABLED:      DW_TAG_variable
; DWARF-DISABLED-NEXT: $L__debug_loc0 // DW_AT_location
define i32 @f(i32 %a, i32 %b) !dbg !4 {
entry:
  %cmp1 = icmp eq i32 %a, %b, !dbg !8
  br i1 %cmp1, label %merge1, label %then, !dbg !8

then:
  br label %merge1

merge1:
  %phi1 = phi i32 [ 1, %then ], [ 0, %entry ]
  %cmp2 = icmp ne i32 %a, %b, !dbg !8
    #dbg_value(i1 %cmp2, !6, !DIExpression(), !8)
  br i1 %cmp2, label %merge2, label %else, !dbg !8

else:
  br label %merge2

merge2:
  %phi2 = phi i32 [ %phi1, %merge1 ], [ 0, %else ]
  ret i32 %phi2
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !{!6})
!5 = !DISubroutineType(types: !{})
!6 = !DILocalVariable(name: "c", scope: !4, file: !1, line: 1, type: !7)
!7 = !DIBasicType(name: "_Bool", size: 8, encoding: DW_ATE_boolean)
!8 = !DILocation(line: 1, column: 1, scope: !4)
