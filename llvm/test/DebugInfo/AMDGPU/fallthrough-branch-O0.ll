; RUN: llc -O0 -mtriple=amdgpu9.00-amd-amdhsa < %s | FileCheck %s

; At -O0 a branch to the layout successor is kept, so the line it carries
; (the closing brace on line 4) stays in the line table.
;
;   1 void f(int *out, int c) {
;   2   if (c) {
;   3     *out = 1;
;   4   }
;   5 }

; CHECK-LABEL: f:
; CHECK:         .loc 0 3 10
; CHECK:         global_store_dword
; CHECK-NEXT:    .loc 0 4 3
; CHECK-NEXT:    s_branch [[END:.LBB[0-9_]+]]
; CHECK-NEXT:  [[END]]:
; CHECK-NEXT:    .loc 0 5 1
; CHECK-NEXT:    s_endpgm

define amdgpu_kernel void @f(ptr addrspace(1) %out, i32 %c) !dbg !5 {
entry:
  %tobool = icmp ne i32 %c, 0, !dbg !8
  br i1 %tobool, label %if.then, label %if.end, !dbg !8

if.then:
  store i32 1, ptr addrspace(1) %out, align 4, !dbg !9
  br label %if.end, !dbg !10

if.end:
  ret void, !dbg !11
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "t.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!8 = !DILocation(line: 2, column: 7, scope: !5)
!9 = !DILocation(line: 3, column: 10, scope: !5)
!10 = !DILocation(line: 4, column: 3, scope: !5)
!11 = !DILocation(line: 5, column: 1, scope: !5)
