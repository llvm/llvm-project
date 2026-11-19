# REQUIRES: x86
# RUN: rm -rf %t && split-file %s %t && cd %t

# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux-gnu main.s -o main.o
# RUN: ld.lld -pie -z notext -z fgkaslr --fgkaslr-pin=.text.pinned \
# RUN:   -T script.lds main.o -o out.callgraph
# RUN: llvm-readelf -S -l -s out.callgraph | FileCheck %s --check-prefix=ELF

# ELF:      .gnu.fgkaslr      FGKASLR      0000000000000000 {{[0-9a-f]+}} {{[0-9a-f]+}} 00   0   0  8
# ELF-NEXT: .gnu.fgkaslr.rela FGKASLR_RELA 0000000000000000 {{[0-9a-f]+}} {{[0-9a-f]+}} 18 {{[1-9][0-9]*}}   0  8
# ELF:      GNU_FGKASLR 0x{{[0-9a-f]+}} 0x0000000000000000 0x0000000000000000 0x{{[0-9a-f]+}} 0x000000 R 0x8
# ELF:      0000000000101000 {{.*}} __fgkaslr_start
# ELF:      0000000000104000 {{.*}} __fgkaslr_end

## Verify 0xcc trap padding at the end of pinned head and at the end of each chunk.
# RUN: llvm-objdump -s --start-address=0x100ff0 --stop-address=0x101000 out.callgraph | FileCheck %s --check-prefix=TRAP-HEAD
# TRAP-HEAD: 100ff0 cccccccc cccccccc cccccccc cccccccc
# RUN: llvm-objdump -s --start-address=0x103ff0 --stop-address=0x104000 out.callgraph | FileCheck %s --check-prefix=TRAP-TAIL
# TRAP-TAIL: 103ff0 cccccccc cccccccc cccccccc cccccccc

## Verify alternative policies (ffd and sequential) and determinism.
# RUN: ld.lld -pie -z notext -z fgkaslr --fgkaslr-policy=ffd --fgkaslr-pin=.text.pinned -T script.lds main.o -o out.ffd
# RUN: ld.lld -pie -z notext -z fgkaslr --fgkaslr-policy=sequential --fgkaslr-pin=.text.pinned -T script.lds main.o -o out.seq
# RUN: ld.lld -pie -z notext -z fgkaslr --fgkaslr-pin=.text.pinned -T script.lds main.o -o out.callgraph2
# RUN: cmp out.callgraph out.callgraph2

## Verify -z nofgkaslr disables FG-KASLR after -z fgkaslr.
# RUN: ld.lld -pie -z notext -z fgkaslr -z nofgkaslr -T script.lds main.o -o out.disabled
# RUN: llvm-readelf -S -l out.disabled | FileCheck %s --check-prefix=DISABLED
# DISABLED-NOT: FGKASLR

## Verify --fgkaslr-order permutes canonical chunks into the requested slot order.
# RUN: printf "2\n0\n1\n" > order.txt
# RUN: ld.lld -pie -z notext -z fgkaslr --fgkaslr-pin=.text.pinned --fgkaslr-order=order.txt \
# RUN:   -T script.lds main.o -o out.permuted
# RUN: llvm-readelf -s out.permuted | FileCheck %s --check-prefix=PERM
# PERM-DAG: 0000000000101000 {{.*}} fn_c
# PERM-DAG: 0000000000102000 {{.*}} fn_a
# PERM-DAG: 0000000000103000 {{.*}} fn_b

## Error diagnostics: -r, 32-bit, bad policy, bad order file, >4K align, interior script symbol, narrow PC8.
# RUN: not ld.lld -r -z fgkaslr main.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-REL
# ERR-REL: error: -z fgkaslr may not be used with -r

# RUN: llvm-mc -filetype=obj -triple=i386-unknown-linux-gnu err32.s -o err32.o
# RUN: not ld.lld -z fgkaslr err32.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-32
# ERR-32: error: -z fgkaslr requires 64-bit little-endian ELF

# RUN: not ld.lld -pie -z fgkaslr --fgkaslr-policy=bogus main.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-POL
# ERR-POL: error: --fgkaslr-policy: unknown policy 'bogus'

# RUN: printf "0\n0\n1\n" > bad-order.txt
# RUN: not ld.lld -pie -z notext -z fgkaslr --fgkaslr-pin=.text.pinned --fgkaslr-order=bad-order.txt \
# RUN:   -T script.lds main.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-ORD
# ERR-ORD: error: --fgkaslr-order=bad-order.txt: not a valid permutation of 0..2

# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux-gnu align8k.s -o align8k.o
# RUN: not ld.lld -z fgkaslr align8k.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-ALIGN
# ERR-ALIGN: error: -z fgkaslr: input section {{.*}} has alignment 8192 > 4096

# RUN: not ld.lld -pie -z notext -z fgkaslr -T bad-interior.lds main.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-INT
# ERR-INT: error: {{.*}} -z fgkaslr: symbol or location assignment 'mid_sym' is not allowed inside [__fgkaslr_start, __fgkaslr_end)

# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux-gnu narrow.s -o narrow.o
# RUN: not ld.lld -z fgkaslr --fgkaslr-policy=sequential narrow.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-NARROW
# ERR-NARROW: error: {{.*}} -z fgkaslr: narrow PC-relative relocation R_X86_64_PC8 cannot cross chunks

#--- main.s
.section .text.head, "ax", @progbits
.globl _start
_start:
  call fn_a
  call pinned_fn
  call tail_fn
  ret

.section .text.pinned, "ax", @progbits
.globl pinned_fn
pinned_fn:
  ret

.section .text.a, "ax", @progbits
.globl fn_a
.type fn_a, @function
fn_a:
  call fn_b
  call tail_fn
  movq fn_c@GOTPCREL(%rip), %rax
  call *fn_b@GOTPCREL(%rip)
  .rept 3000
  nop
  .endr
  jmp *fn_c@GOTPCREL(%rip)

.section .text.b, "ax", @progbits
.globl fn_b
.type fn_b, @function
fn_b:
  call fn_c
  .rept 3000
  nop
  .endr
  ret

.section .text.c, "ax", @progbits
.globl fn_c
.type fn_c, @function
fn_c:
  call fn_a
  .rept 3000
  nop
  .endr
  ret

.section .sched.text, "ax", @progbits
.globl tail_fn
tail_fn:
  ret

.section .data, "aw", @progbits
.balign 8
.quad fn_a
.quad fn_b
.quad fn_c
.globl __fgkaslr_seed
.type __fgkaslr_seed, @object
.size __fgkaslr_seed, 32
__fgkaslr_seed:
  .zero 32

#--- script.lds
PHDRS {
  text PT_LOAD FLAGS(5);
  data PT_LOAD FLAGS(6);
}
SECTIONS {
  . = 0x100000;
  .text : {
    *(.text.head)
    __fgkaslr_start = .;
    *(.text .text.*)
    __fgkaslr_end = .;
    *(.sched.text)
  } :text
  . = ALIGN(0x1000);
  .dynamic : { *(.dynamic) } :data
  .data : { *(.data*) *(.got*) } :data
  /DISCARD/ : { *(.relr.auth.dyn) }
}

#--- bad-interior.lds
SECTIONS {
  . = 0x100000;
  .text : {
    *(.text.head)
    __fgkaslr_start = .;
    *(.text.a)
    mid_sym = .;
    *(.text.b .text.c .text.pinned)
    __fgkaslr_end = .;
    *(.sched.text)
  }
  .data : { *(.data*) *(.got*) }
}

#--- err32.s
.globl _start
_start:
  ret

#--- align8k.s
.section .text.entry, "ax", @progbits
.globl _start
_start:
  ret
.section .text.bigalign, "ax", @progbits
.balign 8192
  ret

#--- narrow.s
.section .text.entry, "ax", @progbits
.globl _start
_start:
  ret
.section .text.n1, "ax", @progbits
.globl n1
n1:
  .rept 4079
  nop
  .endr
  .byte n2 - .
.section .text.n2, "ax", @progbits
.globl n2
n2:
  .rept 3000
  nop
  .endr
  ret
