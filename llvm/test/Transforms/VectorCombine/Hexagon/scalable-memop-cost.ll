; RUN: opt -mtriple=hexagon -mcpu=hexagonv73 -passes=vector-combine -S < %s | FileCheck %s
; RUN: opt -mtriple=hexagon -mcpu=hexagonv73 -passes='print<cost-model>' \
; RUN:     -disable-output < %s 2>&1 | FileCheck %s --check-prefix=COST

; Hexagon never creates scalable vectors, but they can appear in incoming IR.
; getMemoryOpCost used to call getPrimitiveSizeInBits().getFixedValue() on any
; vector type, which asserts for a scalable one.  Check that the query is
; answered instead of asserting.

; COST: Cost Model: Found an estimated cost of {{[0-9]+}} for instruction: %v = load <vscale x 4 x i32>

; CHECK-LABEL: @load_extract_scalable(
; CHECK: load <vscale x 4 x i32>
define i32 @load_extract_scalable(ptr %p, i32 %idx) {
  %v = load <vscale x 4 x i32>, ptr %p, align 16
  %e = extractelement <vscale x 4 x i32> %v, i32 %idx
  ret i32 %e
}
