// RUN: llvm-mc -triple x86_64_lfi -mattr=+no-lfi-gs %s | FileCheck %s

// When adding or deleting test cases,
// keep them in sync with those in memory.s.

movq (%rax), %rdi
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: movq (%r14,%r11), %rdi
// CHECK-NEXT: .bundle_unlock

movq %rcx, (%rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: movq %rcx, (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

movq 8(%rax), %rdi
// CHECK:      .bundle_lock
// CHECK-NEXT: leal 8(%rax), %r11d
// CHECK-NEXT: movq (%r14,%r11), %rdi
// CHECK-NEXT: .bundle_unlock

movq -8(%rax), %rdi
// CHECK:      .bundle_lock
// CHECK-NEXT: leal -8(%rax), %r11d
// CHECK-NEXT: movq (%r14,%r11), %rdi
// CHECK-NEXT: .bundle_unlock

movq (%rax,%rdi), %rcx
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax,%rdi), %r11d
// CHECK-NEXT: movq (%r14,%r11), %rcx
// CHECK-NEXT: .bundle_unlock

movq 16(%rax,%rdi,4), %rcx
// CHECK:      .bundle_lock
// CHECK-NEXT: leal 16(%rax,%rdi,4), %r11d
// CHECK-NEXT: movq (%r14,%r11), %rcx
// CHECK-NEXT: .bundle_unlock

movq (,%rdi,8), %rcx
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (,%rdi,8), %r11d
// CHECK-NEXT: movq (%r14,%r11), %rcx
// CHECK-NEXT: .bundle_unlock

movl (%rax), %edi
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: movl (%r14,%r11), %edi
// CHECK-NEXT: .bundle_unlock

movw (%rax), %di
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: movw (%r14,%r11), %di
// CHECK-NEXT: .bundle_unlock

movb (%rax), %dil
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: movb (%r14,%r11), %dil
// CHECK-NEXT: .bundle_unlock

movb (%rax), %ah
// CHECK:      movq %rdi, %r11
// CHECK-NEXT: .bundle_lock
// CHECK-NEXT: leal (%rax), %edi
// CHECK-NEXT: leaq (%r14,%rdi), %rdi
// CHECK-NEXT: movb (%rdi), %ah
// CHECK-NEXT: .bundle_unlock
// CHECK-NEXT: movq %r11, %rdi

movb 4096, %ah
// CHECK:      movq %rdi, %r11
// CHECK-NEXT: .bundle_lock
// CHECK-NEXT: leal 4096, %edi
// CHECK-NEXT: leaq (%r14,%rdi), %rdi
// CHECK-NEXT: movb (%rdi), %ah
// CHECK-NEXT: .bundle_unlock
// CHECK-NEXT: movq %r11, %rdi

addq $1, (%rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: addq $1, (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

incq (%rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: incq (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

xchgq %rax, (%rcx)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rcx), %r11d
// CHECK-NEXT: xchgq %rax, (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

lock incq (%rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: lock incq (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

lock
addq $1, (%rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: lock
// CHECK-NEXT: addq $1, (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

movq (%rsp), %rax
// CHECK: movq (%rsp), %rax

movq 8(%rsp), %rax
// CHECK: movq 8(%rsp), %rax

movq %rax, -8(%rsp)
// CHECK: movq %rax, -8(%rsp)

movq foo(%rip), %rax
// CHECK: movq foo(%rip), %rax

movq %rax, foo(%rip)
// CHECK: movq %rax, foo(%rip)

movq (%r14), %rax
// CHECK: movq (%r14), %rax

movq 8(%r14), %rax
// CHECK: movq 8(%r14), %rax

movq (%rsp,%rax), %rcx
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rsp,%rax), %r11d
// CHECK-NEXT: movq (%r14,%r11), %rcx
// CHECK-NEXT: .bundle_unlock

movq (%r14,%rax), %rcx
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%r14,%rax), %r11d
// CHECK-NEXT: movq (%r14,%r11), %rcx
// CHECK-NEXT: .bundle_unlock

movq 4096, %rax
// CHECK:      .bundle_lock
// CHECK-NEXT: leal 4096, %r11d
// CHECK-NEXT: movq (%r14,%r11), %rax
// CHECK-NEXT: .bundle_unlock

movq -1, %rax
// CHECK:      .bundle_lock
// CHECK-NEXT: leal -1, %r11d
// CHECK-NEXT: movq (%r14,%r11), %rax
// CHECK-NEXT: .bundle_unlock

vextractf64x2 $1, %zmm0, (%rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: vextractf64x2 $1, %zmm0, (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

vextracti32x8 $1, %zmm0, 16(%rax,%rcx,4)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal 16(%rax,%rcx,4), %r11d
// CHECK-NEXT: vextracti32x8 $1, %zmm0, (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

// This is not supported:
//
// tileloaddrs 291(%rbp,%rax,4), %tmm3

movq (%rax,%riz,1), %rbx
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: movq (%r14,%r11), %rbx
// CHECK-NEXT: .bundle_unlock

movq (,%riz,1), %rbx
// CHECK:      .bundle_lock
// CHECK-NEXT: leal 0, %r11d
// CHECK-NEXT: movq (%r14,%r11), %rbx
// CHECK-NEXT: .bundle_unlock

movq 8(%rsp,%riz,8), %rbx
// CHECK: movq 8(%rsp), %rbx

leaq (%rax), %rdi
// CHECK: leaq (%rax), %rdi

leaq 8(%rax,%rcx,4), %rdi
// CHECK: leaq 8(%rax,%rcx,4), %rdi

leal 4(%eax), %edx
// CHECK: leal 4(%eax), %edx

nopw (%rax)
// CHECK: nopw (%rax)

nopl (%rax,%rcx,4)
// CHECK: nopl (%rax,%rcx,4)

movaps (%rdi), %xmm0
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rdi), %r11d
// CHECK-NEXT: movaps (%r14,%r11), %xmm0
// CHECK-NEXT: .bundle_unlock

movups %xmm1, 16(%rsi,%rdx,4)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal 16(%rsi,%rdx,4), %r11d
// CHECK-NEXT: movups %xmm1, (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

flds (%rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: flds (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

fstpl 8(%rsp)
// CHECK: fstpl 8(%rsp)

// They are not supported:
//
// vgatherdpd %xmm3, (%rax,%xmm2,8), %xmm0
// vgatherqps %xmm3, (%rdi,%xmm2,4), %xmm0
// vpgatherdd (%rax,%ymm2,4), %ymm0 {%k1}
// vpscatterdd %ymm0, 16(%rax,%ymm2,4) {%k1}
// vgatherpf0dps (%rax,%zmm2,4) {%k1}
// vgatherdpd %xmm3, (,%xmm2,8), %xmm0
// vgatherdpd %xmm3, (%r14,%xmm2,8), %xmm0

pushq %rax
// CHECK: pushq %rax

pushq (%rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: pushq (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

popq (%rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rax), %r11d
// CHECK-NEXT: popq (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

popq (%rsp)
// CHECK: popq (%rsp)

popw (%rsp)
// CHECK: popw (%rsp)

popq (%rsp, %rax)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rsp,%rax), %r11d
// CHECK-NEXT: leal 8(%r11), %r11d
// CHECK-NEXT: popq (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

popw (%rsp, %rcx)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rsp,%rcx), %r11d
// CHECK-NEXT: leal 2(%r11), %r11d
// CHECK-NEXT: popw (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

btq $3, (%rdi)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rdi), %r11d
// CHECK-NEXT: btq $3, (%r14,%r11)
// CHECK-NEXT: .bundle_unlock

lock btsq $3, (%rdi)
// CHECK:      .bundle_lock
// CHECK-NEXT: leal (%rdi), %r11d
// CHECK-NEXT: lock btsq $3, (%r14,%r11)
// CHECK-NEXT: .bundle_unlock
