; REQUIRES: asserts
; RUN: opt -passes=attributor -debug-only=attributor -disable-output < %s 2>&1 | FileCheck %s --check-prefix=DEFAULT
; RUN: opt -passes=attributor -attributor-max-initialization-chain-length=2 -debug-only=attributor -disable-output < %s 2>&1 | FileCheck %s --check-prefix=LIMIT --implicit-check-not="Update depth 3:"

; AAPotentialValues follows the aggregate operands of the insertvalue chain.
; With a limit of two, the worklist should handle deeper updates.
; DEFAULT: Update depth 3: AAPotentialValues
; LIMIT: Update depth 2: AAPotentialValues

define void @test(ptr %x) {
  %v0 = insertvalue [1 x ptr] poison, ptr %x, 0
  %v1 = insertvalue [1 x ptr] %v0, ptr %x, 0
  %v2 = insertvalue [1 x ptr] %v1, ptr %x, 0
  %p = extractvalue [1 x ptr] %v2, 0
  store i32 1, ptr %p
  ret void
}
