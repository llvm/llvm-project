; Without SPV_ALTERA_arbitrary_precision_integers, a bitcast of a vector of
; non-standard width integers is rejected: widening the elements would move
; their bits.

; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %s -o /dev/null 2>&1 | FileCheck %s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s --spirv-ext=+SPV_ALTERA_arbitrary_precision_integers -o - | FileCheck %s --check-prefix=CHECK-EXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s --spirv-ext=+SPV_ALTERA_arbitrary_precision_integers -o - -filetype=obj | spirv-val %}

; CHECK: LLVM ERROR: bitcast of a vector of non-standard width integers requires SPV_ALTERA_arbitrary_precision_integers

; CHECK-EXT-DAG: %[[#Int24:]] = OpTypeInt 24 0
; CHECK-EXT-DAG: %[[#Int48:]] = OpTypeInt 48 0
; CHECK-EXT-DAG: %[[#Vec2Int24:]] = OpTypeVector %[[#Int24]] 2
; CHECK-EXT: %[[#V:]] = OpFunctionParameter %[[#Vec2Int24]]
; CHECK-EXT: OpBitcast %[[#Int48]] %[[#V]]

define spir_func i64 @vec_to_int48(<2 x i24> %v) {
entry:
  %i = bitcast <2 x i24> %v to i48
  %z = zext i48 %i to i64
  ret i64 %z
}
