; Check that switch weights come from the profile for local targets. Sample
; profiles key local functions by their canonical name, without the file name
; prefix that's part of their GUID. Instrumented profiles key them by their
; GUID. @_ZL4tgt1v.llvm.123 is a local function ThinLTO has promoted, and @ext
; is an external function, whose key is the same either way.

; RUN: rm -rf %t && split-file %s %t
; RUN: opt < %t/sample.ll -S \
; RUN:   -passes='require<profile-summary>,function(jump-table-to-switch)' \
; RUN:   | FileCheck %s
; RUN: opt < %t/instr.ll -S \
; RUN:   -passes='require<profile-summary>,function(jump-table-to-switch)' \
; RUN:   | FileCheck %s

; CHECK-LABEL: define i32 @caller(
; CHECK:         switch i64 %idx, label %{{.*}} [
; CHECK-NEXT:      i64 0, label %{{.*}}
; CHECK-NEXT:      i64 1, label %{{.*}}
; CHECK-NEXT:      i64 2, label %{{.*}}
; CHECK-NEXT:    ], !prof [[PROF:![0-9]+]]
; CHECK: [[PROF]] = !{!"branch_weights", i32 0, i32 30, i32 50, i32 20}

;--- sample.ll
source_filename = "a.cc"

@jt = internal constant [3 x ptr] [ptr @_ZL4tgt0v, ptr @_ZL4tgt1v.llvm.123, ptr @ext]

define internal i32 @_ZL4tgt0v() !guid !10 {
  ret i32 10
}

define hidden i32 @_ZL4tgt1v.llvm.123() !guid !11 {
  ret i32 20
}

define i32 @ext() !guid !12 {
  ret i32 30
}

define i32 @caller(i64 %idx) {
  %gep = getelementptr inbounds [3 x ptr], ptr @jt, i64 0, i64 %idx
  %fptr = load ptr, ptr %gep
  %r = call i32 %fptr(), !prof !0
  ret i32 %r
}

; MD5("_ZL4tgt0v"): 30, MD5("_ZL4tgt1v"): 50, MD5("ext"): 20
!0 = !{!"VP", i32 0, i64 100, i64 7745296476139244463, i64 30, i64 -1785872332518879386, i64 50, i64 -2953423517159131221, i64 20}

; MD5("a.cc;_ZL4tgt0v")
!10 = !{i64 -6923848735256936916}
; MD5("a.cc;_ZL4tgt1v")
!11 = !{i64 5699729456746424381}
; MD5("ext")
!12 = !{i64 -2953423517159131221}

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

@jt = internal constant [3 x ptr] [ptr @_ZL4tgt0v, ptr @_ZL4tgt1v.llvm.123, ptr @ext]

define internal i32 @_ZL4tgt0v() !guid !10 {
  ret i32 10
}

define hidden i32 @_ZL4tgt1v.llvm.123() !guid !11 {
  ret i32 20
}

define i32 @ext() !guid !12 {
  ret i32 30
}

define i32 @caller(i64 %idx) {
  %gep = getelementptr inbounds [3 x ptr], ptr @jt, i64 0, i64 %idx
  %fptr = load ptr, ptr %gep
  %r = call i32 %fptr(), !prof !0
  ret i32 %r
}

; MD5("a.cc;_ZL4tgt0v"): 30, MD5("a.cc;_ZL4tgt1v"): 50, MD5("ext"): 20
!0 = !{!"VP", i32 0, i64 100, i64 -6923848735256936916, i64 30, i64 5699729456746424381, i64 50, i64 -2953423517159131221, i64 20}

; MD5("a.cc;_ZL4tgt0v")
!10 = !{i64 -6923848735256936916}
; MD5("a.cc;_ZL4tgt1v")
!11 = !{i64 5699729456746424381}
; MD5("ext")
!12 = !{i64 -2953423517159131221}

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
