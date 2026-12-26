; RUN: opt -passes=indvars -pass-remarks-missed=indvars -disable-output %s 2>&1 | FileCheck %s --check-prefix=REMARK --implicit-check-not=remark
; RUN: opt -passes=indvars -pass-remarks-output=%t.yaml -disable-output %s
; RUN: FileCheck %s --check-prefix=YAML --input-file=%t.yaml
; RUN: opt -passes=indvars -S %s | FileCheck %s --check-prefix=IR
; RUN: opt -passes=indvars -pass-remarks-missed=indvars -S %s 2>/dev/null | FileCheck %s --check-prefix=IR

target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"

; REMARK: remark: t.c:2:3: loop counter 'j' not widened from 32 to 64 bits: its increment may overflow; a 64-bit counter would allow it
; REMARK: remark: <unknown>:0:0: loop counter not widened from 32 to 64 bits: its increment may overflow; a 64-bit counter would allow it

; YAML-LABEL: --- !Missed
; YAML-NEXT:  Pass: indvars
; YAML-NEXT:  Name: IVMayWrap
; YAML-NEXT:  DebugLoc: { File: t.c, Line: 2, Column: 3 }
; YAML-NEXT:  Function: stride_signed
; YAML:       - Var: j
; YAML:       - NarrowBits: '32'
; YAML:       - WideBits: '64'
; YAML:       - Inst: add
; YAML-NEXT:    DebugLoc: { File: t.c, Line: 2, Column: 30 }
; YAML-NEXT:  - String: ' '
; YAML-NEXT:  - Flag: nsw
; YAML-LABEL: --- !Missed
; YAML-NEXT:  Pass: indvars
; YAML-NEXT:  Name: IVMayWrap
; YAML-NEXT:  Function: stride_unsigned
; YAML-NOT:   Var:
; YAML:       - Flag: nuw

; IR-LABEL: @stride_signed(
; IR:         %j = phi i32
; IR:         %j.ext = sext i32 %j to i64
define void @stride_signed(ptr %in, ptr %out, i32 %stride, i32 %n) !dbg !3 {
entry:
  %guard = icmp sgt i32 %n, 0
  br i1 %guard, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %j = phi i32 [ 0, %entry ], [ %j.next, %loop ]
    #dbg_value(i32 %j, !10, !DIExpression(), !5)
  %i.ext = zext nneg i32 %i to i64
  %src = getelementptr inbounds i32, ptr %in, i64 %i.ext
  %v = load i32, ptr %src, align 4
  %j.ext = sext i32 %j to i64
  %dst = getelementptr inbounds i32, ptr %out, i64 %j.ext
  store i32 %v, ptr %dst, align 4
  %i.next = add nuw nsw i32 %i, 1, !dbg !6
  %j.next = add i32 %j, %stride, !dbg !7
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit, !llvm.loop !8

exit:
  ret void
}

; IR-LABEL: @stride_signed_nsw(
; IR:         %indvars.iv{{[0-9]*}} = phi i64
; IR-NOT:     sext
; IR:         ret void
define void @stride_signed_nsw(ptr %in, ptr %out, i32 %stride, i32 %n) {
entry:
  %guard = icmp sgt i32 %n, 0
  br i1 %guard, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %j = phi i32 [ 0, %entry ], [ %j.next, %loop ]
  %i.ext = zext nneg i32 %i to i64
  %src = getelementptr inbounds i32, ptr %in, i64 %i.ext
  %v = load i32, ptr %src, align 4
  %j.ext = sext i32 %j to i64
  %dst = getelementptr inbounds i32, ptr %out, i64 %j.ext
  store i32 %v, ptr %dst, align 4
  %i.next = add nuw nsw i32 %i, 1
  %j.next = add nsw i32 %j, %stride
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; IR-LABEL: @stride_unsigned(
; IR:         %j = phi i32
; IR:         %j.ext = zext i32 %j to i64
define void @stride_unsigned(ptr %in, ptr %out, i32 %stride, i32 %n) {
entry:
  %guard = icmp sgt i32 %n, 0
  br i1 %guard, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %j = phi i32 [ 0, %entry ], [ %j.next, %loop ]
  %i.ext = zext nneg i32 %i to i64
  %src = getelementptr inbounds i32, ptr %in, i64 %i.ext
  %v = load i32, ptr %src, align 4
  %j.ext = zext i32 %j to i64
  %dst = getelementptr inbounds i32, ptr %out, i64 %j.ext
  store i32 %v, ptr %dst, align 4
  %i.next = add nuw nsw i32 %i, 1
  %j.next = add i32 %j, %stride
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; IR-LABEL: @stride_unsigned_nuw(
; IR:         %indvars.iv{{[0-9]*}} = phi i64
; IR-NOT:     zext
; IR:         ret void
define void @stride_unsigned_nuw(ptr %in, ptr %out, i32 %stride, i32 %n) {
entry:
  %guard = icmp sgt i32 %n, 0
  br i1 %guard, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %j = phi i32 [ 0, %entry ], [ %j.next, %loop ]
  %i.ext = zext nneg i32 %i to i64
  %src = getelementptr inbounds i32, ptr %in, i64 %i.ext
  %v = load i32, ptr %src, align 4
  %j.ext = zext i32 %j to i64
  %dst = getelementptr inbounds i32, ptr %out, i64 %j.ext
  store i32 %v, ptr %dst, align 4
  %i.next = add nuw nsw i32 %i, 1
  %j.next = add nuw i32 %j, %stride
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; IR-LABEL: @stride_sub_nsw(
; IR:         %j = phi i32
; IR:         %j.ext = sext i32 %j to i64
define void @stride_sub_nsw(ptr %in, ptr %out, i32 %stride, i32 %n) {
entry:
  %guard = icmp sgt i32 %n, 0
  br i1 %guard, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %j = phi i32 [ 0, %entry ], [ %j.next, %loop ]
  %i.ext = zext nneg i32 %i to i64
  %src = getelementptr inbounds i32, ptr %in, i64 %i.ext
  %v = load i32, ptr %src, align 4
  %j.ext = sext i32 %j to i64
  %dst = getelementptr inbounds i32, ptr %out, i64 %j.ext
  store i32 %v, ptr %dst, align 4
  %i.next = add nuw nsw i32 %i, 1
  %j.next = sub nsw i32 %j, %stride
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = distinct !DISubprogram(name: "stride_signed", scope: !1, file: !1, line: 1, type: !4, spFlags: DISPFlagDefinition, unit: !0)
!4 = !DISubroutineType(types: !{})
!5 = !DILocation(line: 2, column: 3, scope: !3)
!6 = !DILocation(line: 2, column: 25, scope: !3)
!7 = !DILocation(line: 2, column: 30, scope: !3)
!8 = distinct !{!8, !5, !9}
!9 = !DILocation(line: 3, column: 27, scope: !3)
!10 = !DILocalVariable(name: "j", scope: !3, file: !1, line: 2, type: !11)
!11 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
