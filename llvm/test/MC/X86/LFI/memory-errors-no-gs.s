// RUN: not llvm-mc -triple x86_64_lfi -mattr=+no-lfi-gs %s 2>&1 | FileCheck %s

tileloaddrs 291(%rbp,%rax,4), %tmm3
// CHECK: error: unsupported FSIB addressing in no-%gs mode

vgatherdpd %xmm3, (%rax,%xmm2,8), %xmm0
// CHECK: error: unsupported VSIB addressing in no-%gs mode

vgatherqps %xmm3, (%rdi,%xmm2,4), %xmm0
// CHECK: error: unsupported VSIB addressing in no-%gs mode

vpgatherdd (%rax,%ymm2,4), %ymm0 {%k1}
// CHECK: error: unsupported VSIB addressing in no-%gs mode

vpscatterdd %ymm0, 16(%rax,%ymm2,4) {%k1}
// CHECK: error: unsupported VSIB addressing in no-%gs mode

vgatherpf0dps (%rax,%zmm2,4) {%k1}
// CHECK: error: unsupported VSIB addressing in no-%gs mode

vgatherdpd %xmm3, (,%xmm2,8), %xmm0
// CHECK: error: unsupported VSIB addressing in no-%gs mode

vgatherdpd %xmm3, (%r14,%xmm2,8), %xmm0
// CHECK: error: unsupported VSIB addressing in no-%gs mode
