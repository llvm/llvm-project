; RUN: llc -mtriple=x86_64-pc-windows-msvc < %s | FileCheck %s

; With /EHa, a nop follows an EH_LABEL when the next instruction may fault.
; A debug value between the two must not suppress the nop.

; CHECK-LABEL: nop_after_label:
; CHECK:       # EH_LABEL
; CHECK-NEXT:  nop

define i32 @nop_after_label(ptr %p) personality ptr @__C_specific_handler !dbg !4 {
entry:
  %p.addr = alloca ptr, align 8
    #dbg_value(ptr %p, !7, !DIExpression(), !8)
  store volatile ptr %p, ptr %p.addr, align 8, !dbg !8
  invoke void @llvm.seh.try.begin()
          to label %invoke.cont unwind label %catch.dispatch, !dbg !8

invoke.cont:
  %q = load volatile ptr, ptr %p.addr, align 8, !dbg !8
  %v = load volatile i32, ptr %q, align 4, !dbg !8
  invoke void @llvm.seh.try.end()
          to label %exit unwind label %catch.dispatch, !dbg !8

catch.dispatch:
  %cs = catchswitch within none [label %catch] unwind to caller, !dbg !8

catch:
  %cp = catchpad within %cs [ptr null], !dbg !8
  catchret from %cp to label %exit, !dbg !8

exit:
  %r = phi i32 [ %v, %invoke.cont ], [ -1, %catch ], !dbg !8
  ret i32 %r, !dbg !8
}

declare void @llvm.seh.try.begin()
declare void @llvm.seh.try.end()
declare i32 @__C_specific_handler(...)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 2, !"eh-asynch", i32 1}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "nop_after_label", scope: !1, file: !1, line: 1, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !{})
!6 = !DIBasicType(name: "ptr", size: 64, encoding: DW_ATE_address)
!7 = !DILocalVariable(name: "p", arg: 1, scope: !4, file: !1, line: 1, type: !6)
!8 = !DILocation(line: 1, scope: !4)
