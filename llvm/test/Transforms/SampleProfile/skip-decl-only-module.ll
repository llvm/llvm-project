; REQUIRES: asserts
; RUN: rm -rf %t && split-file %s %t
; RUN: llvm-profdata merge --sample --extbinary --prof-sym-list=%t/symlist.txt \
; RUN:   %t/prof.proftext -o %t/prof.afdo
; RUN: opt -passes=sample-profile -sample-profile-file=%t/prof.afdo \
; RUN:   -debug-only=sample-profile -S %t/decl-only.ll 2>&1 | FileCheck %s

; CHECK: Skip reading function profiles and profile symbol list for declaration-only module
; CHECK: declare void @foo()
; CHECK: !{!"ProfileFormat", !"SampleProfile"}
; CHECK: !{!"TotalCount", i64 610}

;--- symlist.txt
foo
bar

;--- prof.proftext
foo:7711:610
 1: 610

;--- decl-only.ll
declare void @foo()
