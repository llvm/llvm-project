; FIXME: Re-enable after https://github.com/llvm/llvm-project/pull/251237
; UNSUPPORTED: ubsan
; RUN: not llc -O0 -mtriple=spirv32-unknown-unknown %s -o /dev/null 2>&1 | FileCheck %s
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %s -o /dev/null 2>&1 | FileCheck %s

; CHECK: error: Unknown memory model in spirv.MemoryModel metadata
define void @main() {
entry:
  ret void
}

; AddressingModel=Logical (0), MemoryModel=Unknown (99)
!spirv.MemoryModel = !{!0}
!0 = !{i32 0, i32 99}
