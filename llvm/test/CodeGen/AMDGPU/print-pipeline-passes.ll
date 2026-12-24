; RUN: opt -mtriple=amdgpu--amdhsa -S -passes="lto<O0>" -print-pipeline-passes %s -o - | FileCheck --check-prefix=O0 %s
; RUN: opt -mtriple=amdgpu--amdhsa -S -passes="lto<O1>" -print-pipeline-passes %s -o - | FileCheck --check-prefixes=CHECK,O1 %s
; RUN: opt -mtriple=amdgpu--amdhsa -S -passes="lto<O2>" -print-pipeline-passes %s -o - | FileCheck --check-prefixes=CHECK,PROMOTE %s
; RUN: opt -mtriple=amdgpu--amdhsa -S -passes="lto<O3>" -print-pipeline-passes %s -o - | FileCheck --check-prefixes=CHECK,PROMOTE %s

; RUN: opt -mtriple=amdgpu--amdhsa -S -passes="lto-pre-link<O0>" -print-pipeline-passes -amdgpu-internalize-symbols %s -o - | FileCheck --check-prefix=PRE %s
; RUN: opt -mtriple=amdgpu--amdhsa -S -passes="lto-pre-link<O1>" -print-pipeline-passes -amdgpu-internalize-symbols %s -o - | FileCheck --check-prefix=PRE %s
; RUN: opt -mtriple=amdgpu--amdhsa -S -passes="lto-pre-link<O2>" -print-pipeline-passes -amdgpu-internalize-symbols %s -o - | FileCheck --check-prefix=PRE %s
; RUN: opt -mtriple=amdgpu--amdhsa -S -passes="lto-pre-link<O3>" -print-pipeline-passes -amdgpu-internalize-symbols %s -o - | FileCheck --check-prefix=PRE %s


; CHECK: early-cse<memssa>
; PROMOTE: amdgpu-promote-uniform-args
; CHECK: amdgpu-attributor
; O1-NOT: amdgpu-promote-uniform-args
; O0-NOT: amdgpu-promote-uniform-args
; O0-NOT: amdgpu-attributor
; O0-NOT: early-cse<memssa>

; PRE-NOT: internalize
; PRE-NOT: amdgpu-attributor
; PRE-NOT: amdgpu-promote-uniform-args
; PRE-NOT: printfToRuntime

define amdgpu_kernel void @kernel() {
entry:
  ret void
}
