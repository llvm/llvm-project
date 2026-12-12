; RUN: split-file %s %t
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/empty.ll -o /dev/null 2>&1 | FileCheck %s
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/short.ll -o /dev/null 2>&1 | FileCheck %s
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/non-int-addr.ll -o /dev/null 2>&1 | FileCheck %s
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/non-int-mem.ll -o /dev/null 2>&1 | FileCheck %s
; RUN: not llc -O0 -mtriple=spirv64-unknown-opencl %t/non-int-mem.ll -o /dev/null 2>&1 | FileCheck %s
; RUN: not llc -O0 -mtriple=spirv-unknown-vulkan1.3 %t/non-int-mem.ll -o /dev/null 2>&1 | FileCheck %s
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/wide.ll -o /dev/null 2>&1 | FileCheck %s
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/wide-addr.ll -o /dev/null 2>&1 | FileCheck %s

; CHECK: error: Invalid spirv.MemoryModel metadata

;--- empty.ll
define void @main() {
  ret void
}

!spirv.MemoryModel = !{}

;--- short.ll
define void @main() {
  ret void
}

!spirv.MemoryModel = !{!0}
!0 = !{i32 0}

;--- non-int-addr.ll
define void @main() {
  ret void
}

!spirv.MemoryModel = !{!0}
!0 = !{!"x", i32 2}

;--- non-int-mem.ll
define void @main() {
  ret void
}

!spirv.MemoryModel = !{!0}
!0 = !{i32 2, !"x"}

;--- wide.ll
define void @main() {
  ret void
}

!spirv.MemoryModel = !{!0}
!0 = !{i32 2, i128 36893488147419103234}

;--- wide-addr.ll
define void @main() {
  ret void
}

!spirv.MemoryModel = !{!0}
!0 = !{i64 4294967296, i32 2}
