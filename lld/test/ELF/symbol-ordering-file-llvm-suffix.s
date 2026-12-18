# REQUIRES: x86
# RUN: rm -rf %t && split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t/a.s -o %t/a.o

## Unmatched entries in --symbol-ordering-file fall back to suffix-stripped
## matching (.llvm.*, .__uniq.*, .Tgm), while exact matches take precedence and
## do not pull in same-root siblings:
## - exact.llvm.555 prefers its exact match over earlier exact.llvm.999
## - foo.llvm.111 matches global foo.llvm.222 (ThinLTO hash drift)
## - bar matches local bar.llvm.444 (unpromoted -> promoted)
## - baz.llvm.333 matches local baz (promoted -> unpromoted)
## - qux.__uniq.111.llvm.222 matches global qux.__uniq.333.llvm.444
## - uniq.__uniq.111 matches local uniq.__uniq.222
## - merged.Tgm matches local merged (GlobalMergeFunc suffix)
## - matched.llvm.111 exact match does not pull in matched.llvm.222 or bare matched
## - bare_matched exact match does not pull in sibling bare_matched.llvm.222
## - case_a.llvm.111 (exact) + case_a.llvm.999 (unmatched): drifted case_a.llvm.222 falls back to case_a.llvm.999
## - case_b (exact) + case_b.llvm.999 (unmatched): drifted case_b.llvm.222 falls back to case_b.llvm.999
## - case_b2.llvm.999 (unmatched) + case_b2 (exact): drifted case_b2.llvm.222 falls back to case_b2.llvm.999
## - collide.llvm.111 orders both collide.llvm.222 and collide.llvm.333
## - other.suffix does not match other (non-LLVM suffix untouched)
# RUN: ld.lld --symbol-ordering-file=%t/order.txt %t/a.o -o %t/out 2>&1 | \
# RUN:   FileCheck %s --check-prefix=WARN --implicit-check-not=warning:
# RUN: llvm-objdump -s %t/out | FileCheck %s --check-prefix=ORDER

# WARN-DAG: warning: symbol ordering file: no such symbol: exact.llvm.999
# WARN-DAG: warning: symbol ordering file: no such symbol: other.suffix

# ORDER:      Contents of section .foo:
# ORDER-NEXT:  11223344 4a556677 99a1a2b1 b2b4b3c1
# ORDER-NEXT:  c28889aa bb

#--- order.txt
exact.llvm.999
foo.llvm.111
bar
baz.llvm.333
qux.__uniq.111.llvm.222
uniq.__uniq.111
merged.Tgm
exact.llvm.555
matched.llvm.111
bare_matched
case_a.llvm.111
case_a.llvm.999
case_b
case_b.llvm.999
case_b2.llvm.999
case_b2
collide.llvm.111
other.suffix

#--- a.s
.globl foo.llvm.222, qux.__uniq.333.llvm.444

.section .foo,"ax",@progbits,unique,1
foo.llvm.222:
  .byte 0x11

.section .foo,"ax",@progbits,unique,2
bar.llvm.444:
  .byte 0x22

.section .foo,"ax",@progbits,unique,3
baz:
  .byte 0x33

.section .foo,"ax",@progbits,unique,4
qux.__uniq.333.llvm.444:
  .byte 0x44

.section .foo,"ax",@progbits,unique,5
uniq.__uniq.222:
  .byte 0x4a

.section .foo,"ax",@progbits,unique,6
merged:
  .byte 0x55

.section .foo,"ax",@progbits,unique,7
exact.llvm.555:
  .byte 0x66

.section .foo,"ax",@progbits,unique,8
matched.llvm.111:
  .byte 0x77

.section .foo,"ax",@progbits,unique,9
matched.llvm.222:
  .byte 0x88

.section .foo,"ax",@progbits,unique,10
matched:
  .byte 0x89

.section .foo,"ax",@progbits,unique,11
bare_matched:
  .byte 0x99

.section .foo,"ax",@progbits,unique,12
bare_matched.llvm.222:
  .byte 0xaa

.section .foo,"ax",@progbits,unique,13
case_a.llvm.111:
  .byte 0xa1

.section .foo,"ax",@progbits,unique,14
case_a.llvm.222:
  .byte 0xa2

.section .foo,"ax",@progbits,unique,15
case_b:
  .byte 0xb1

.section .foo,"ax",@progbits,unique,16
case_b.llvm.222:
  .byte 0xb2

.section .foo,"ax",@progbits,unique,17
case_b2:
  .byte 0xb3

.section .foo,"ax",@progbits,unique,18
case_b2.llvm.222:
  .byte 0xb4

.section .foo,"ax",@progbits,unique,19
collide.llvm.222:
  .byte 0xc1

.section .foo,"ax",@progbits,unique,20
collide.llvm.333:
  .byte 0xc2

.section .foo,"ax",@progbits,unique,21
other:
  .byte 0xbb

.text
.global _start
_start:
  nop
