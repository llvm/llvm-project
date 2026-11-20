# REQUIRES: riscv
## RISC-V linker relaxation inside the randomized region of -z fgkaslr: calls
## whose place and target are in the same chunk are relaxed, the region is
## re-packed using the relaxed section sizes once relaxation has converged, and
## caller/callee pairs whose call was relaxed stay in the same chunk.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,+relax shrink.s -o shrink.o
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,+relax keep.s -o keep.o

## Four 1202-byte sections of intra-section calls need two chunks unrelaxed,
## but fit in a single chunk once every auipc+jalr has been relaxed to jal.
# RUN: ld.lld -z fgkaslr --fgkaslr-policy=sequential -T lds shrink.o -o shrink
# RUN: llvm-nm shrink | FileCheck %s --check-prefix=SHRINK
# SHRINK: 0000000000102000 {{.}} __fgkaslr_end
# SHRINK: 0000000000101000 {{.}} __fgkaslr_start
# RUN: ld.lld -z fgkaslr --fgkaslr-policy=sequential --no-relax -T lds shrink.o -o shrink-norelax
# RUN: llvm-nm shrink-norelax | FileCheck %s --check-prefix=NORELAX
# NORELAX: 0000000000103000 {{.}} __fgkaslr_end

## Calls from the pinned head into the randomized region are never relaxed.
# RUN: llvm-objdump -d --no-show-raw-insn shrink | FileCheck %s --check-prefix=SHRINK-DIS
# SHRINK-DIS-LABEL: <_start>:
# SHRINK-DIS-NEXT:    auipc ra, 0x1
# SHRINK-DIS-NEXT:    jalr
# SHRINK-DIS-LABEL: <s1>:
# SHRINK-DIS-NEXT:    jal 0x{{[0-9a-f]+}} <s1_end>

## --fgkaslr-order applies to the final (post-relaxation) packing.
# RUN: echo 0 > order1
# RUN: ld.lld -z fgkaslr --fgkaslr-policy=sequential -T lds --fgkaslr-order=order1 shrink.o -o shrink-order
# RUN: cmp shrink shrink-order
# RUN: printf '1\n0\n' > order2
# RUN: not ld.lld -z fgkaslr --fgkaslr-policy=sequential -T lds --fgkaslr-order=order2 shrink.o -o /dev/null 2>&1 | \
# RUN:   FileCheck %s --check-prefix=ORDER-ERR
# ORDER-ERR: error: --fgkaslr-order=order2: not a valid permutation of 0..0

## b_fn's calls to c_fn are relaxed to jal while b and c share a chunk. Packing
## the relaxed sizes greedily would place a and b together and c on its own;
## the relaxed calls must keep b and c together instead.
# RUN: ld.lld -z fgkaslr --fgkaslr-policy=sequential -T lds keep.o -o keep
# RUN: llvm-objdump -d --no-show-raw-insn keep | FileCheck %s --check-prefix=KEEP
# RUN: ld.lld -z fgkaslr -T lds keep.o -o keep-cg
# RUN: llvm-objdump -d --no-show-raw-insn keep-cg | FileCheck %s --check-prefix=KEEP
# KEEP-LABEL: <b_fn>:
# KEEP-NEXT:    jal 0x{{[0-9a-f]+}} <c_fn>

## FFD packs c with a, so b's calls to c cross chunks and stay unrelaxed.
# RUN: ld.lld -z fgkaslr --fgkaslr-policy=ffd -T lds keep.o -o keep-ffd
# RUN: llvm-objdump -d --no-show-raw-insn keep-ffd | FileCheck %s --check-prefix=KEEP-FFD
# KEEP-FFD-LABEL: <b_fn>:
# KEEP-FFD-NEXT:    auipc ra,
# KEEP-FFD-NEXT:    jalr {{.*}} <c_fn>
# RUN: printf '1\n0\n' > order-keep
# RUN: ld.lld -z fgkaslr --fgkaslr-policy=sequential -T lds --fgkaslr-order=order-keep keep.o -o keep-order
# RUN: llvm-objdump -d --no-show-raw-insn keep-order | FileCheck %s --check-prefix=KEEP
# RUN: llvm-nm keep-order | FileCheck %s --check-prefix=KEEP-ORDER
# KEEP-ORDER: 0000000000102000 t a_fn
# KEEP-ORDER: 0000000000101000 t b_fn

#--- lds
SECTIONS {
  . = 0x100000;
  .text : {
    *(.text.head)
    __fgkaslr_start = .;
    *(.text.*)
    __fgkaslr_end = .;
  }
}

#--- shrink.s
.section .text.head, "ax", @progbits
.globl _start
_start:
  call s1
  ret

.irp n, 1, 2, 3, 4
.section .text.s\n, "ax", @progbits
s\n:
  .rept 150
  call s\n\()_end
  .endr
s\n\()_end:
  ret
.endr

#--- keep.s
.section .text.head, "ax", @progbits
.globl _start
_start:
  call b_fn
  ret

.section .text.a, "ax", @progbits
a_fn:
  .space 2900, 0
  ret

.section .text.b, "ax", @progbits
b_fn:
  .rept 150
  call c_fn
  .endr
  ret

.section .text.c, "ax", @progbits
c_fn:
  .space 1000, 0
  ret
