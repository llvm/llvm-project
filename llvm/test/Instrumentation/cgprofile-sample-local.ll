; Check that non-LTO cg-profile resolves indirect call edges to local targets.
; Sample profiles key local functions by their plain name, without the file
; name prefix. Instrumented profiles key them by their IRPGO name or GUID.

; RUN: rm -rf %t && split-file %s %t
; RUN: opt < %t/sample.ll -passes='cg-profile' -S | FileCheck %s
; RUN: opt < %t/instr.ll -passes='cg-profile' -S | FileCheck %s

; CHECK: ![[#CGPROF:]] = !{i32 5, !"CG Profile", ![[#EDGES:]]}
; CHECK: ![[#EDGES]] = distinct !{![[#E0:]], ![[#E1:]], ![[#E2:]]}
; CHECK: ![[#E0]] = !{ptr @caller, ptr @_ZL4tgt0v, i64 30}
; CHECK: ![[#E1]] = !{ptr @caller, ptr @_ZL4tgt1v, i64 50}
; CHECK: ![[#E2]] = !{ptr @caller, ptr @ext, i64 20}

;--- sample.ll
source_filename = "a.cc"

define internal void @_ZL4tgt0v() {
  ret void
}

define internal void @_ZL4tgt1v() !guid !11 {
  ret void
}

define void @ext() {
  ret void
}

define void @caller(ptr %fp) !prof !10 {
  call void %fp(), !prof !0
  ret void
}

; MD5("_ZL4tgt0v"): 30, MD5("_ZL4tgt1v"): 50, MD5("ext"): 20
!0 = !{!"VP", i32 0, i64 100, i64 7745296476139244463, i64 30, i64 -1785872332518879386, i64 50, i64 -2953423517159131221, i64 20}
!10 = !{!"function_entry_count", i64 100}
; MD5("a.cc;_ZL4tgt1v")
!11 = !{i64 5699729456746424381}

!llvm.module.flags = !{!1}
!1 = !{i32 1, !"ProfileSummary", !2}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !13}
!3 = !{!"ProfileFormat", !"SampleProfile"}
!4 = !{!"TotalCount", i64 100}
!5 = !{!"MaxCount", i64 50}
!6 = !{!"MaxInternalCount", i64 50}
!7 = !{!"MaxFunctionCount", i64 100}
!8 = !{!"NumCounts", i64 3}
!9 = !{!"NumFunctions", i64 4}
!13 = !{!"DetailedSummary", !14}
!14 = !{!15}
!15 = !{i32 999999, i64 20, i32 3}

;--- instr.ll
source_filename = "a.cc"

define internal void @_ZL4tgt0v() {
  ret void
}

define internal void @_ZL4tgt1v() !guid !11 {
  ret void
}

define void @ext() {
  ret void
}

define void @caller(ptr %fp) !prof !10 {
  call void %fp(), !prof !0
  ret void
}

; MD5("a.cc;_ZL4tgt0v"): 30, MD5("a.cc;_ZL4tgt1v"): 50, MD5("ext"): 20,
; and plain MD5("_ZL4tgt0v"): 7, which must not match without LTO or a sample
; profile.
!0 = !{!"VP", i32 0, i64 107, i64 -6923848735256936916, i64 30, i64 5699729456746424381, i64 50, i64 -2953423517159131221, i64 20, i64 7745296476139244463, i64 7}
!10 = !{!"function_entry_count", i64 100}
; MD5("a.cc;_ZL4tgt1v")
!11 = !{i64 5699729456746424381}

!llvm.module.flags = !{!1}
!1 = !{i32 1, !"ProfileSummary", !2}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !13}
!3 = !{!"ProfileFormat", !"InstrProf"}
!4 = !{!"TotalCount", i64 100}
!5 = !{!"MaxCount", i64 50}
!6 = !{!"MaxInternalCount", i64 50}
!7 = !{!"MaxFunctionCount", i64 100}
!8 = !{!"NumCounts", i64 3}
!9 = !{!"NumFunctions", i64 4}
!13 = !{!"DetailedSummary", !14}
!14 = !{!15}
!15 = !{i32 999999, i64 20, i32 3}
