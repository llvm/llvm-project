; REQUIRES: amdgpu-registered-target

; Check that the regular LTO parallel codegen partitions are cached and
; delivered to the caller both on a cache miss and on a cache hit.

; RUN: rm -rf %t && mkdir -p %t/cache
; RUN: llvm-as -o %t.bc %s

; No caching without -cache-lto-partitions.
; RUN: llvm-lto2 run -r=%t.bc,A,px -r=%t.bc,B,px -lto-partitions=2 \
; RUN:   -amdgpu-module-splitting-large-threshold=0 \
; RUN:   -cache-dir=%t/cache -o %t/nocache %t.bc
; RUN: llvm-nm %t/nocache.0 %t/nocache.1 | FileCheck %s
; RUN: ls %t/cache | count 0

; Cache miss.
; RUN: llvm-lto2 run -r=%t.bc,A,px -r=%t.bc,B,px -lto-partitions=2 \
; RUN:   -amdgpu-module-splitting-large-threshold=0 \
; RUN:   -cache-dir=%t/cache -cache-lto-partitions -o %t/miss %t.bc
; RUN: llvm-nm %t/miss.0 %t/miss.1 | FileCheck %s
; RUN: ls %t/cache/llvmcache-* | count 2

; Cache hit: no new cache entries, same outputs.
; RUN: llvm-lto2 run -r=%t.bc,A,px -r=%t.bc,B,px -lto-partitions=2 \
; RUN:   -amdgpu-module-splitting-large-threshold=0 \
; RUN:   -cache-dir=%t/cache -cache-lto-partitions -o %t/hit %t.bc
; RUN: llvm-nm %t/hit.0 %t/hit.1 | FileCheck %s
; RUN: ls %t/cache/llvmcache-* | count 2

; CHECK-DAG: T A
; CHECK-DAG: T B

target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgpu9.00-amd-amdhsa"

define amdgpu_kernel void @A() {
  ret void
}

define amdgpu_kernel void @B() {
  ret void
}
