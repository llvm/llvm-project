; A call with a line 0 location at the start of a function gets the scope line
; and prologue_end, so that a breakpoint on the function isn't set after it. A
; call that the compiler added on its own, like one of a sanitizer's prologue,
; is marked as implicit code, and is skipped: the code of the function,
; here the store of its argument, starts after it.
;
; RUN: llc -O0 -mtriple=x86_64-unknown-linux-gnu -filetype=asm < %s | FileCheck %s

declare void @runtime(i64)
declare void @use(ptr)

define void @implicit(i32 %a) !dbg !6 {
; CHECK-LABEL: implicit:
; CHECK:         .loc 0 10 0
; CHECK-NOT:     prologue_end
; CHECK:         .loc 0 0 0 is_stmt 0
; CHECK-NOT:     .loc
; CHECK:         callq runtime@PLT
; CHECK-NOT:     prologue_end
; CHECK:         movl %edi, {{[0-9]+}}(%rsp)
; CHECK-NEXT:    .loc 0 12 3 prologue_end is_stmt 1
; CHECK:         callq use@PLT
entry:
  %a.addr = alloca i32, align 4
  call void @runtime(i64 1), !dbg !7
  store i32 %a, ptr %a.addr, align 4
  call void @use(ptr %a.addr), !dbg !8
  ret void, !dbg !9
}

; Where the search ends at a branch before it finds a location, the end of the
; prologue is put on the first instruction that does something, here the setup
; of the implicit call, with the scope line and not with line 0.
define void @implicit_then_branch(i32 %a) !dbg !14 {
; CHECK-LABEL: implicit_then_branch:
; CHECK:         .loc 0 30 0
; CHECK-NOT:     .loc
; CHECK:         .loc 0 30 0 prologue_end
; CHECK-NOT:     .loc 0 0 0 prologue_end
; CHECK:         callq runtime@PLT
; CHECK-NOT:     prologue_end
; CHECK:         callq use@PLT
entry:
  %a.addr = alloca i32, align 4
  call void @runtime(i64 1), !dbg !15
  %c = icmp eq i32 %a, 0
  br i1 %c, label %then, label %end

then:
  store i32 %a, ptr %a.addr, align 4
  call void @use(ptr %a.addr), !dbg !16
  br label %end, !dbg !16

end:
  ret void, !dbg !17
}

define void @not_implicit(i32 %a) !dbg !10 {
; CHECK-LABEL: not_implicit:
; CHECK:         .loc 0 20 0
; CHECK-NOT:     prologue_end
; CHECK:         .loc 0 20 0 prologue_end
; CHECK-NEXT:    callq runtime@PLT
; CHECK-NOT:     prologue_end
; CHECK:         callq use@PLT
entry:
  %a.addr = alloca i32, align 4
  call void @runtime(i64 1), !dbg !11
  store i32 %a, ptr %a.addr, align 4
  call void @use(ptr %a.addr), !dbg !12
  ret void, !dbg !13
}

; The same goes for an instruction of the function's own that has a line 0
; location: as the first one that does something before a branch, it gets the
; scope line with prologue_end, and the rest of its code stays on line 0.
define void @line0_then_branch(i32 %a) !dbg !20 {
; CHECK-LABEL: line0_then_branch:
; CHECK:         .loc 0 40 0
; CHECK-NOT:     .loc
; CHECK:         .loc 0 40 0 prologue_end
; CHECK-NEXT:    movl %edi, {{[0-9]+}}(%rsp)
; CHECK-NOT:     prologue_end
; CHECK:         callq use@PLT
entry:
  %a.addr = alloca i32, align 4
  store i32 %a, ptr %a.addr, align 4, !dbg !21
  %c = icmp eq i32 %a, 0, !dbg !21
  br i1 %c, label %then, label %end, !dbg !21

then:
  call void @use(ptr %a.addr), !dbg !22
  br label %end, !dbg !22

end:
  ret void, !dbg !23
}

; An artificial function has a scope line of zero, so a line 0 call can't be
; given a better line. It can be past the entry block, where the search falls
; through into a loop. No line is made up for it then.
define void @zero_scope_line(ptr %p) !dbg !18 {
; CHECK-LABEL: zero_scope_line:
; CHECK:         .loc 0 0 0
; CHECK-NOT:     .loc
; CHECK:         callq use@PLT
; CHECK-NOT:     .loc
; CHECK:         retq
entry:
  %p.addr = alloca ptr, align 8
  store ptr %p, ptr %p.addr, align 8
  br label %loop, !dbg !19

loop:
  call void @use(ptr %p.addr), !dbg !19
  %v = load ptr, ptr %p.addr, align 8, !dbg !19
  %c = icmp eq ptr %v, null, !dbg !19
  br i1 %c, label %done, label %loop, !dbg !19

done:
  ret void, !dbg !19
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, enums: !2, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "test.c", directory: "/")
!2 = !{}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DISubroutineType(types: !2)
!6 = distinct !DISubprogram(name: "implicit", scope: !1, file: !1, line: 10, type: !5, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !0)
!7 = !DILocation(line: 0, scope: !6, isImplicitCode: true)
!8 = !DILocation(line: 12, column: 3, scope: !6)
!9 = !DILocation(line: 13, column: 1, scope: !6)
!10 = distinct !DISubprogram(name: "not_implicit", scope: !1, file: !1, line: 20, type: !5, scopeLine: 20, spFlags: DISPFlagDefinition, unit: !0)
!11 = !DILocation(line: 0, scope: !10)
!12 = !DILocation(line: 22, column: 3, scope: !10)
!13 = !DILocation(line: 23, column: 1, scope: !10)
!14 = distinct !DISubprogram(name: "implicit_then_branch", scope: !1, file: !1, line: 30, type: !5, scopeLine: 30, spFlags: DISPFlagDefinition, unit: !0)
!15 = !DILocation(line: 0, scope: !14, isImplicitCode: true)
!16 = !DILocation(line: 32, column: 3, scope: !14)
!17 = !DILocation(line: 33, column: 1, scope: !14)
!18 = distinct !DISubprogram(name: "zero_scope_line", scope: !1, file: !1, type: !5, flags: DIFlagArtificial, spFlags: DISPFlagDefinition, unit: !0)
!19 = !DILocation(line: 0, scope: !18)
!20 = distinct !DISubprogram(name: "line0_then_branch", scope: !1, file: !1, line: 40, type: !5, scopeLine: 40, spFlags: DISPFlagDefinition, unit: !0)
!21 = !DILocation(line: 0, scope: !20)
!22 = !DILocation(line: 42, column: 3, scope: !20)
!23 = !DILocation(line: 43, column: 1, scope: !20)
