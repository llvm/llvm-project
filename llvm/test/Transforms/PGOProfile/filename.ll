; RUN: opt < %s -passes='thinlto-pre-link<O2>' --cs-profilegen-file=file -cspgo-kind=cspgo-instr-gen-pipeline -S | FileCheck %s
; RUN: opt < %s -passes='thinlto-pre-link<O2>' --cs-profilegen-file=file \
; RUN:   -cspgo-kind=cspgo-instr-gen-pipeline -enable-sampled-instrumentation -S \
; RUN:   | FileCheck %s --check-prefixes=CHECK,SAMPLING
; RUN: opt < %s -mtriple=bpfel-unknown-unknown -passes='thinlto-pre-link<O2>' \
; RUN:   --cs-profilegen-file=file -cspgo-kind=cspgo-instr-gen-pipeline -S \
; RUN:   | FileCheck %s --check-prefix=BPF
; RUN: opt < %s -mtriple=bpfel-unknown-unknown -passes='thinlto-pre-link<O2>' \
; RUN:   --cs-profilegen-file=file -cspgo-kind=cspgo-instr-gen-pipeline \
; RUN:   -enable-sampled-instrumentation -S \
; RUN:   | FileCheck %s --check-prefix=BPF

; CHECK-DAG: $__llvm_profile_filename = comdat any
; CHECK-DAG: @__llvm_profile_filename = hidden local_unnamed_addr constant [5 x i8] c"file\00", comdat
; SAMPLING-DAG: @__llvm_profile_sampling = thread_local global i16 0, comdat

;; BPF has no profiling runtime to write the file, and sampling keeps its state
;; in thread-local storage.
; BPF-NOT: __llvm_profile_filename
; BPF-NOT: __llvm_profile_sampling

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i32 @test() {
  ret i32 0
}
