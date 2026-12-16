; RUN: mlir-translate -import-llvm %s | mlir-translate -mlir-to-llvmir \
; RUN:   | FileCheck %s --implicit-check-not=-i1: --implicit-check-not=-A1

; Check layout properties through the textual DLTI representation. The
; reconstructed LLVM layout can reorder entries and spell out defaults.
; The ni: entry inherits the size and alignment of address space zero.
; CHECK: target datalayout = "
; CHECK-DAG: n8:16:32:64:256-
; CHECK-DAG: ve-
; CHECK-DAG: f24:32-
; CHECK-DAG: v24:32:64-
; CHECK-DAG: pu5:32:32:32:32-
; CHECK-DAG: peuo7(capability):128:128:128:64-
; CHECK-DAG: a:8:128{{[-"]}}
; CHECK-DAG: i8:8:32-
target datalayout = "p:32:32-i8:8:32-a:0:128-v24:32:64-f24:32-ve-peuo7(capability):128:128:128:64-ni:5-n8:16-n32:64:256-A1-A0"
