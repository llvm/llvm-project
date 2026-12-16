; RUN: mlir-translate -import-llvm %s | mlir-translate -mlir-to-llvmir | FileCheck %s --implicit-check-not=i1:

; Compare individual properties since the reconstructed layout can reorder
; entries and spell out defaults.
; CHECK: target datalayout = "
; CHECK-DAG: ve-
; CHECK-DAG: f24:32-
; CHECK-DAG: v24:32:64-
; CHECK-DAG: a:8:128{{[-"]}}
; CHECK-DAG: i8:8:32-
target datalayout = "i8:8:32-a:0:128-v24:32:64-f24:32-ve"
