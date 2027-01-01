; RUN: llc -O0 -mtriple=spirv64 %s -o /dev/null
; RUN: llc -O0 -mtriple=spirv64 -stop-after=spirv-prepare-functions %s -o - | FileCheck %s

; A missing location is valid while the call-site type differs from the callee's.
define spir_func i64 @callee(i64 %x) !dbg !6 { ret i64 %x }
define spir_func i64 @debug_caller(ptr addrspace(4) %p) !dbg !9 {
  %r = call spir_func i64 @callee(ptr addrspace(4) %p)
  ret i64 %r
}

declare spir_func ptr addrspace(1) @alloc(ptr addrspace(4))
declare spir_func void @swift(ptr swifterror)

; CHECK-LABEL: define spir_func void @skipped(
; CHECK: %r = call spir_func ptr addrspace(1) @alloc(i64 %n)
; CHECK: %v = call spir_func i64 @callee(ptr addrspace(4) %p) [ "ptrauth"(i32 0, i64 0) ]
; CHECK: call spir_func void @swift(ptr addrspace(4) %p)
define spir_func void @skipped(i64 %n, ptr addrspace(4) %p) {
  %r = call spir_func ptr addrspace(1) @alloc(i64 %n) #0
  %v = call spir_func i64 @callee(ptr addrspace(4) %p) [ "ptrauth"(i32 0, i64 0) ]
  call spir_func void @swift(ptr addrspace(4) %p)
  ret void
}
attributes #0 = { allocsize(0) }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}
!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "call-signature-mismatch.c", directory: "/")
!3 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DISubroutineType(types: !{})
!6 = distinct !DISubprogram(name: "callee", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!9 = distinct !DISubprogram(name: "debug_caller", scope: !1, file: !1, line: 5, type: !5, scopeLine: 5, spFlags: DISPFlagDefinition, unit: !0)
