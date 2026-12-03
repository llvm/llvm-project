; REQUIRES: x86-registered-target
; The inherited critical edge must cause a real ThinLTO import. Supplying ext
; with llvm-link would not exercise the import decision. Keep the ordinary hot
; import budget below ext's size, but let the critical budget admit it.
;
; RUN: split-file %S/../../Transforms/SampleProfile/thinlto-preserve-import-hints.ll %t
; RUN: split-file %s %t
; RUN: opt -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.txt -module-summary %t/input.ll -o %t/on.bc
; RUN: opt -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.txt -sample-profile-preserve-import-hints=false -module-summary %t/input.ll -o %t/off.bc
; RUN: opt -module-summary %t/ext.ll -o %t/ext.bc
; RUN: llvm-lto2 run -save-temps -o %t/on %t/on.bc %t/ext.bc -r=%t/on.bc,G,plx -r=%t/on.bc,ext, -r=%t/ext.bc,ext,pl -r=%t/ext.bc,sink, -import-instr-limit=1 -import-hot-multiplier=1 -import-critical-multiplier=1000
; RUN: llvm-dis %t/on.1.3.import.bc -o - | FileCheck %s --check-prefix=IMPORTED
; RUN: llvm-lto2 run -save-temps -o %t/off %t/off.bc %t/ext.bc -r=%t/off.bc,G,plx -r=%t/off.bc,ext, -r=%t/ext.bc,ext,pl -r=%t/ext.bc,sink, -import-instr-limit=1 -import-hot-multiplier=1 -import-critical-multiplier=1000
; RUN: llvm-dis %t/off.1.3.import.bc -o - | FileCheck %s --check-prefix=NOT-IMPORTED --implicit-check-not='define available_externally i64 @ext'
;
; IMPORTED: define available_externally i64 @ext(i64
; NOT-IMPORTED: declare i64 @ext(i64)
;
;--- ext.ll
source_filename = "ext.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @ext(i64 %n) {
  call void @llvm.pseudoprobe(i64 -2953423517159131221, i64 1, i32 0, i64 -1)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  ret i64 %n
}

declare void @sink(i64)
declare void @llvm.pseudoprobe(i64, i64, i32, i64)
!llvm.pseudo_probe_desc = !{!0}
!0 = !{i64 -2953423517159131221, i64 3, !"ext"}
