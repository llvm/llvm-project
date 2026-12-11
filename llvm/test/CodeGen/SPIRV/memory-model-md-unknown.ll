; RUN: split-file %s %t
; RUN: not llc -O0 -mtriple=spirv32-unknown-unknown %t/unknown-mem.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-MEM
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/unknown-mem.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-MEM
; RUN: not llc -O0 -mtriple=spirv64-unknown-opencl %t/unknown-mem.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-MEM
; RUN: not llc -O0 -mtriple=spirv32-unknown-unknown %t/unknown-addr.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-ADDR
; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %t/unknown-addr.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-ADDR
; RUN: not llc -O0 -mtriple=spirv64-unknown-opencl %t/unknown-addr.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-ADDR

; CHECK-MEM: error: Unknown memory model in spirv.MemoryModel metadata
; CHECK-ADDR: error: Unknown addressing model in spirv.MemoryModel metadata

;--- unknown-mem.ll
define void @main() {
entry:
  ret void
}

; AddressingModel=Logical (0), MemoryModel=Unknown (99)
!spirv.MemoryModel = !{!0}
!0 = !{i32 0, i32 99}

;--- unknown-addr.ll
define void @main() {
entry:
  ret void
}

; AddressingModel=Unknown (99999), MemoryModel=OpenCL (2)
!spirv.MemoryModel = !{!0}
!0 = !{i32 99999, i32 2}
