; REQUIRES: asserts
; RUN: rm -rf %t && split-file %s %t
; RUN: llvm-profdata merge --sample --extbinary -profile-isfs \
; RUN:   --prof-sym-list=%t/symlist.txt %t/prof.proftext -o %t/prof.afdo
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -enable-fs-discriminator \
; RUN:   -fs-profile-file=%t/prof.afdo -debug-only=fs-profile-loader \
; RUN:   -o /dev/null %t/decl-only.ll 2>&1 | FileCheck %s

; CHECK: Skip reading function profiles for declaration-only module

;--- symlist.txt
foo
bar

;--- prof.proftext
foo:7711:610
 1: 610

;--- decl-only.ll
declare void @foo()
