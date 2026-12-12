## References to both boundaries tie a, b and c together. Only b is hot.
# RUN: echo '0 [unknown] 0 1 _start 0 0 100' > %t.fdata
# RUN: echo '4 _start 0 4 b 0 100' >> %t.fdata
# RUN: echo '4 _start 0 4 cold 0 1' >> %t.fdata
# RUN: llvm-mc -filetype=obj -triple=x86_64-linux %s -o %t.o
# RUN: ld.lld --emit-relocs --section-start=.objects=0x203000 %t.o -o %t
# RUN: llvm-bolt %t -o %t.out --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace --print-reordered-data \
# RUN:   | FileCheck %s --check-prefix=GROUP
# GROUP: (object: a, {{.*}}), moveable=0
# RUN: llvm-readelf -SW -s -x .objects -x .data %t.out | FileCheck %s --check-prefix=MOVED

# RUN: llvm-bolt %t -o %t.funcs --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace --reorder-data-algo=funcs
# RUN: llvm-readelf -SW -s -x .objects -x .data %t.funcs | FileCheck %s --check-prefix=MOVED
# RUN: llvm-bolt %t -o %t.skip --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace --reorder-skip-symbols=b \
# RUN:   | FileCheck %s --check-prefix=FALLBACK
# RUN: llvm-readelf -x .objects -x .data %t.skip | FileCheck %s --check-prefix=SPLIT

# MOVED: .objects PROGBITS 0000000000203000 {{[0-9a-f]+}} 000020
# MOVED-DAG: 0000000000203000 {{.*}} SECTION {{.*}} .objects
# MOVED-DAG: 0000000000203000 {{.*}} OBJECT {{.*}} a
# MOVED-DAG: 0000000000203008 {{.*}} OBJECT {{.*}} b
# MOVED-DAG: 000000000020300a {{.*}} OBJECT {{.*}} inner
# MOVED-DAG: 0000000000203010 {{.*}} OBJECT {{.*}} c
# MOVED-DAG: 0000000000203018 {{.*}} OBJECT {{.*}} cold
# MOVED: Hex dump of section '.objects'
# MOVED:      0x00203000 15000000 00000000 16000000 00000000
# MOVED-NEXT: 0x00203010 21000000 00000000 0b000000 00000000
# MOVED: Hex dump of section '.data'
# MOVED: 08302000 00000000 10302000 00000000

## inner moves with b. objects_end stays at the end.
# RUN: llvm-mc -filetype=obj -triple=x86_64-linux -defsym=ZERO=1 %s -o %t.o
# RUN: ld.lld --emit-relocs --section-start=.objects=0x203000 %t.o -o %t
# RUN: llvm-bolt %t -o %t.zero --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace
# RUN: llvm-readelf -SW -s -x .objects -x .data %t.zero | FileCheck %s --check-prefixes=MOVED,ZEROREF
# ZEROREF-NEXT: {{.*}} 0a302000 00000000
# RUN: llvm-readelf -sW %t.zero | FileCheck %s --check-prefix=ZERO
# ZERO-DAG: 000000000020300a 0 OBJECT {{.*}} inner
# ZERO-DAG: 0000000000203020 0 OBJECT {{.*}} objects_end

## With b aligned to 16 bytes, cold cannot fit. Fall back to splitting.
# RUN: llvm-mc -filetype=obj -triple=x86_64-linux -defsym=ALIGNED=1 %s -o %t.o
# RUN: ld.lld --emit-relocs --section-start=.objects=0x203000 %t.o -o %t
# RUN: llvm-bolt %t -o %t.split --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace | FileCheck %s --check-prefix=FALLBACK
# RUN: llvm-readelf -x .objects -x .data %t.split | FileCheck %s --check-prefix=SPLIT

## The boundary inside b moves with b.
# RUN: llvm-mc -filetype=obj -triple=x86_64-linux -defsym=NESTED=1 %s -o %t.o
# RUN: ld.lld --emit-relocs --section-start=.objects=0x203000 %t.o -o %t
# RUN: llvm-bolt %t -o %t.nested --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace
# RUN: llvm-readelf -SW -s -x .objects -x .data %t.nested | FileCheck %s --check-prefixes=MOVED,NESTED
# NESTED-NEXT: {{.*}} 0a302000 00000000

## Move cold before a. The reference to .La must follow a.
# RUN: llvm-mc -filetype=obj -triple=x86_64-linux -defsym=OUTER=1 %s -o %t.o
# RUN: ld.lld --emit-relocs --section-start=.objects=0x203000 %t.o -o %t
# RUN: echo '0 [unknown] 0 1 _start 0 0 100' > %t.outer.fdata
# RUN: echo '4 _start 0 4 cold 0 100' >> %t.outer.fdata
# RUN: llvm-bolt %t -o %t.outer --jump-tables=basic --data=%t.outer.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace
# RUN: llvm-readelf -SW -s -x .data %t.outer | FileCheck %s --check-prefix=OUTER
# OUTER: .objects PROGBITS 0000000000203000 {{[0-9a-f]+}} 000020
# OUTER-DAG: 0000000000203000 {{.*}} OBJECT {{.*}} cold
# OUTER-DAG: 0000000000203008 {{.*}} OBJECT {{.*}} a
# OUTER-DAG: 0000000000203010 {{.*}} OBJECT {{.*}} b
# OUTER-DAG: 0000000000203018 {{.*}} OBJECT {{.*}} c
# OUTER: Hex dump of section '.data'
# OUTER-NEXT: {{.*}} 10302000 00000000 18302000 00000000
# OUTER-NEXT: {{.*}} 08302000 00000000

## The PC-relative reference keeps both sections in place.
# RUN: llvm-mc -filetype=obj -triple=x86_64-linux -defsym=FIXUP=1 %s -o %t.o
# RUN: ld.lld --emit-relocs --section-start=.objects=0x203000 \
# RUN:   --section-start=.data=0x205000 %t.o -o %t
# RUN: llvm-bolt %t -o %t.pcrel --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects,.data --reorder-data-inplace | FileCheck %s --check-prefix=PCREL
# RUN: llvm-readelf -x .objects %t.pcrel | FileCheck %s --check-prefix=DISP
# PCREL-DAG: keeping .objects in place due to unsupported data relocations
# PCREL-DAG: keeping .data in place due to unsupported data relocations
# DISP: 0x00203010 16000000 00000000 e81f0000 00000000

## The dynamic relocation must still point to b + 1.
# RUN: llvm-mc -filetype=obj -triple=x86_64-linux -defsym=INTERIOR=1 %s -o %t.o
# RUN: ld.lld -pie --no-dynamic-linker --emit-relocs --section-start=.objects=0x203000 %t.o -o %t
# RUN: llvm-bolt %t -o %t.pie --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace | FileCheck %s --check-prefix=DYNAMIC
# RUN: llvm-readelf -rW -sW %t.pie | FileCheck %s --check-prefix=INTERIOR
# DYNAMIC: keeping .objects in place due to unsupported data relocations
# INTERIOR: R_X86_64_RELATIVE {{.*}}203011
# INTERIOR: 0000000000203010 {{.*}} OBJECT {{.*}} b

## The jump table stays in its section.
# RUN: llvm-mc -filetype=obj -triple=x86_64-linux -defsym=JUMPTABLE=1 %s -o %t.o
# RUN: ld.lld --emit-relocs --section-start=.objects=0x203000 %t.o -o %t
# RUN: llvm-bolt %t -o %t.jt --lite=0 --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace | FileCheck %s --check-prefix=FALLBACK
# RUN: llvm-readelf -s %t.jt | FileCheck %s --check-prefix=JT
# JT: 0000000000203020 {{.*}} OBJECT {{.*}} table

# RUN: llvm-bolt %t -o %t.lite --lite --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace | FileCheck %s --check-prefix=FALLBACK

## The hole moves with b and c. Both references still point into it.
# RUN: llvm-mc -filetype=obj -triple=x86_64-linux -defsym=HOLE=1 %s -o %t.o
# RUN: ld.lld --emit-relocs --section-start=.objects=0x203000 %t.o -o %t
# RUN: llvm-bolt %t -o %t.hole --jump-tables=basic --data=%t.fdata \
# RUN:   --reorder-data=.objects --reorder-data-inplace
# RUN: llvm-readelf -x .objects -x .data %t.hole | FileCheck %s --check-prefix=HOLE

# FALLBACK: .objects falling back to splitting
# SPLIT: Hex dump of section '.data'
# SPLIT: 10302000 00000000 18302000 00000000
# SPLIT: Hex dump of section '.objects'
# SPLIT: 0b000000 00000000
# HOLE: Hex dump of section '.objects'
# HOLE: 0x00203000 15000000 00000000 16000000 00000000
# HOLE-NEXT: 0x00203010 efbeadde 00000000 21000000 00000000
# HOLE-NEXT: 0x00203020 0b000000 00000000
# HOLE: Hex dump of section '.data'
# HOLE: 08302000 00000000 18302000 00000000
# HOLE-NEXT: {{.*}} 10302000 00000000 10302000 00000000

.text
.globl _start
.type _start,@function
_start:
  movq b(%rip), %rax
  retq
.size _start, .-_start

.ifdef JUMPTABLE
.globl dispatch
.type dispatch,@function
dispatch:
  jmpq *table(,%rax,8)
.Lone:
  xor %eax, %eax
  retq
.Ltwo:
  mov $1, %eax
  retq
.size dispatch, .-dispatch
.endif

.section .objects,"a",@progbits
.ifdef ALIGNED
.p2align 4
.else
.p2align 3
.endif
.globl cold, a, b, inner, c
.ifndef OUTER
.type cold,@object
cold:  .quad 11
.size cold, .-cold
.endif
.type a,@object
.La:
a:     .quad 21
.size a, .-a
.type b,@object
.Lb:
b:     .short 22
.type inner,@object
.Linner:
inner: .short 0
.ifndef ZERO
.size inner, .-inner
.endif
       .long 0
.size b, .-b
.ifdef HOLE
       .quad 0xdeadbeef
.endif
.type c,@object
.Lc:
c:
.ifdef FIXUP
       .long refs - .
       .long 0
.else
       .quad 33
.endif
.size c, .-c
.ifdef OUTER
.type cold,@object
cold:  .quad 11
.size cold, .-cold
.endif
.ifdef JUMPTABLE
.globl table
.type table,@object
table: .quad .Lone, .Ltwo
.size table, .-table
.endif

.ifdef ZERO
.globl objects_end
.type objects_end,@object
objects_end:
.endif

.data
.globl refs
.type refs,@object
refs: .quad .Lb
.ifdef HOLE
       .quad c, b + 8, c - 8
.else
       .quad .Lc
.endif
.ifdef ZERO
       .quad inner
.endif
.ifdef NESTED
       .quad .Linner
.endif
.ifdef OUTER
       .quad .La
.endif
.ifdef INTERIOR
       .quad .Lb + 1
.endif
.size refs, .-refs
