; RUN: split-file %s %t
; RUN: llvm-as --disable-output < %t/zero.ll
; RUN: llvm-as --disable-output < %t/large.ll
; RUN: not llvm-as --disable-output < %t/merge.ll 2>&1 | FileCheck %s --check-prefix=MERGE
; RUN: not llvm-as --disable-output < %t/string.ll 2>&1 | FileCheck %s --check-prefix=TYPE
; RUN: not llvm-as --disable-output < %t/narrow.ll 2>&1 | FileCheck %s --check-prefix=TYPE
; RUN: not llvm-as --disable-output < %t/truncated.ll 2>&1 | FileCheck %s --check-prefix=TYPE
; RUN: not llvm-as --disable-output < %t/wide.ll 2>&1 | FileCheck %s --check-prefix=TYPE

; MERGE: 'amdgpu_abi_waves_per_eu' module flag must use 'error' merge behaviour
; TYPE: 'amdgpu_abi_waves_per_eu' module flag must have a constant i32 value

;--- zero.ll
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdgpu_abi_waves_per_eu", i32 0}

;--- large.ll
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdgpu_abi_waves_per_eu", i32 999}

;--- merge.ll
!llvm.module.flags = !{!0}
!0 = !{i32 7, !"amdgpu_abi_waves_per_eu", i32 2}

;--- string.ll
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdgpu_abi_waves_per_eu", !"2"}

;--- narrow.ll
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdgpu_abi_waves_per_eu", i16 2}

;--- truncated.ll
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdgpu_abi_waves_per_eu", i64 4294967298}

;--- wide.ll
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdgpu_abi_waves_per_eu", i128 18446744073709551616}
