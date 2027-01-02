; REQUIRES: x86-registered-target, aarch64-registered-target
; RUN: llc -O1 -mtriple=i686-pc-windows-msvc -filetype=obj %s -o %t.x86.obj
; RUN: llvm-readobj --codeview %t.x86.obj | FileCheck %s
; RUN: llc -O1 -mtriple=x86_64-pc-windows-msvc -filetype=obj %s -o %t.x64.obj
; RUN: llvm-readobj --codeview %t.x64.obj | FileCheck %s
; RUN: llc -O1 -mtriple=aarch64-pc-windows-msvc -filetype=obj %s -o %t.arm64.obj
; RUN: llvm-readobj --codeview %t.arm64.obj | FileCheck %s
; RUN: llc -O1 -mtriple=arm64ec-pc-windows-msvc -filetype=obj %s -o %t.arm64ec.obj
; RUN: llvm-readobj --codeview %t.arm64ec.obj | FileCheck %s
; RUN: llc -O0 -fast-isel -mtriple=x86_64-pc-windows-msvc -filetype=obj %s -o %t.x64-fast.obj
; RUN: llvm-readobj --codeview %t.x64-fast.obj | FileCheck %s
; RUN: llc -O1 -global-isel -mtriple=aarch64-pc-windows-msvc -filetype=obj %s -o %t.arm64-gisel.obj
; RUN: llvm-readobj --codeview %t.arm64-gisel.obj | FileCheck %s

;; https://github.com/llvm/llvm-project/issues/57630
;; Unrolling can result in duplicate entries, and inlining needs one entry at
;; each inline site. Ensure there is only one S_LOCAL in the first case, and
;; only one at each inline site.

; CHECK-LABEL: DisplayName: unrolled
; CHECK:       VarName: path
; CHECK-NOT:   VarName: path
; CHECK:       ProcEnd

; CHECK-LABEL: DisplayName: inlined_twice
; CHECK:       InlineSiteSym
; CHECK:       VarName: buf
; CHECK-NOT:   VarName: buf
; CHECK:       InlineSiteEnd
; CHECK:       InlineSiteSym
; CHECK:       VarName: buf
; CHECK-NOT:   VarName: buf
; CHECK:       ProcEnd

; CHECK-LABEL: DisplayName: rejected_then_valid
; CHECK:       VarName: recovered
; CHECK-NOT:   VarName: recovered
; CHECK:       ProcEnd

declare void @use(ptr)

define void @unrolled() !dbg !10 {
entry:
  %path = alloca [10 x i8], align 1
    #dbg_declare(ptr %path, !14, !DIExpression(), !19)
  call void @use(ptr %path), !dbg !19
    #dbg_declare(ptr %path, !14, !DIExpression(), !19)
  call void @use(ptr %path), !dbg !19
    #dbg_declare(ptr %path, !14, !DIExpression(), !19)
  call void @use(ptr %path), !dbg !19
  ret void, !dbg !20
}

define void @inlined_twice() !dbg !21 {
entry:
  %buf1 = alloca [10 x i8], align 1
  %buf2 = alloca [10 x i8], align 1
    #dbg_declare(ptr %buf1, !24, !DIExpression(), !26)
  call void @use(ptr %buf1), !dbg !26
    #dbg_declare(ptr %buf2, !24, !DIExpression(), !28)
  call void @use(ptr %buf2), !dbg !28
  ret void, !dbg !29
}

; CodeView rejects the fragment but can use the whole variable.
define void @rejected_then_valid() !dbg !30 {
entry:
  %slot = alloca [10 x i8], align 1
    #dbg_declare(ptr %slot, !31, !DIExpression(DW_OP_LLVM_fragment, 0, 32), !32)
  call void @use(ptr %slot), !dbg !32
    #dbg_declare(ptr %slot, !31, !DIExpression(), !32)
  call void @use(ptr %slot), !dbg !32
  ret void, !dbg !33
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.cpp", directory: "C:\\src")
!3 = !{i32 2, !"CodeView", i32 1}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DIBasicType(name: "char", size: 8, encoding: DW_ATE_signed_char)
!6 = !DICompositeType(tag: DW_TAG_array_type, baseType: !5, size: 80, elements: !7)
!7 = !{!8}
!8 = !DISubrange(count: 10)
!9 = !DISubroutineType(types: !{null})
!10 = distinct !DISubprogram(name: "unrolled", scope: !1, file: !1, line: 1, type: !9, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!14 = !DILocalVariable(name: "path", scope: !10, file: !1, line: 2, type: !6)
!19 = !DILocation(line: 3, scope: !10)
!20 = !DILocation(line: 4, scope: !10)
!21 = distinct !DISubprogram(name: "inlined_twice", scope: !1, file: !1, line: 10, type: !9, scopeLine: 10, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!22 = distinct !DISubprogram(name: "callee", scope: !1, file: !1, line: 6, type: !9, scopeLine: 6, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!24 = !DILocalVariable(name: "buf", scope: !22, file: !1, line: 7, type: !6)
!25 = !DILocation(line: 11, scope: !21)
!26 = !DILocation(line: 7, scope: !22, inlinedAt: !25)
!27 = !DILocation(line: 12, scope: !21)
!28 = !DILocation(line: 7, scope: !22, inlinedAt: !27)
!29 = !DILocation(line: 13, scope: !21)
!30 = distinct !DISubprogram(name: "rejected_then_valid", scope: !1, file: !1, line: 15, type: !9, scopeLine: 15, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!31 = !DILocalVariable(name: "recovered", scope: !30, file: !1, line: 16, type: !6)
!32 = !DILocation(line: 17, scope: !30)
!33 = !DILocation(line: 18, scope: !30)
