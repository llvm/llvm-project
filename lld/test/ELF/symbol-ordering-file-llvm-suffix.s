# REQUIRES: x86
# RUN: rm -rf %t && split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t/a.s -o %t/a.o

## Unmatched entries in --symbol-ordering-file fall back to matching with a
## trailing ".llvm.<hash>" suffix stripped, while exact matches take precedence
## and do not pull in same-root siblings. Trailing suffixes after the hash
## (such as ".cold" or ".__part.<N>") and ".__uniq.<hash>" are preserved:
## - exact.llvm.555 prefers its exact match over earlier exact.llvm.999
## - foo.llvm.111 matches global foo.llvm.222 (ThinLTO hash drift), leaving
##   foo.llvm.222.cold and foo.llvm.222.__part.1 unordered
## - hex_foo.llvm.1a2b matches hex_foo.llvm.3c4d (split-LTO-unit hex hash drift)
## - bar matches local bar.llvm.444 (unpromoted -> promoted)
## - baz.llvm.333 matches local baz (promoted -> unpromoted)
## - qux.__uniq.111.llvm.222 matches same-TU qux.__uniq.111.llvm.444, leaving
##   different-TU qux.__uniq.333.llvm.444 unordered
## - uniq.__uniq.111 warns and does not match uniq.__uniq.222
## - cold_entry.llvm.111.cold warns and matches neither cold_entry.llvm.222 nor
##   cold_entry.llvm.222.cold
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
# WARN-DAG: warning: symbol ordering file: no such symbol: uniq.__uniq.111
# WARN-DAG: warning: symbol ordering file: no such symbol: cold_entry.llvm.111.cold
# WARN-DAG: warning: symbol ordering file: no such symbol: other.suffix

# Ordered bytes (16 bytes):
#   foo(11) hex_foo(1a) bar(22) baz(33) qux_same(44) exact(66) matched(77)
#   bare_matched(99) case_a(a1,a2) case_b(b1,b2) case_b2(b4,b3) collide(c1,c2)
# Unordered bytes (10 bytes, in input order):
#   foo.cold(12) foo.__part.1(13) qux_diff(45) uniq(4a) cold_entry(51,52)
#   matched.222(88) matched(89) bare_matched.222(aa) other(bb)
# ORDER:      Contents of section .foo:
# ORDER-NEXT:  111a2233 44667799 a1a2b1b2 b4b3{{(c1c2|c2c1)}}
# ORDER-NEXT:  1213454a 51528889 aabb

#--- order.txt
exact.llvm.999
foo.llvm.111
hex_foo.llvm.1a2b
bar
baz.llvm.333
qux.__uniq.111.llvm.222
uniq.__uniq.111
cold_entry.llvm.111.cold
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
.globl foo.llvm.222, qux.__uniq.111.llvm.444, qux.__uniq.333.llvm.444

.section .foo,"ax",@progbits,unique,1
foo.llvm.222:
  .byte 0x11

.section .foo,"ax",@progbits,unique,2
foo.llvm.222.cold:
  .byte 0x12

.section .foo,"ax",@progbits,unique,3
foo.llvm.222.__part.1:
  .byte 0x13

.section .foo,"ax",@progbits,unique,4
hex_foo.llvm.3c4d:
  .byte 0x1a

.section .foo,"ax",@progbits,unique,5
bar.llvm.444:
  .byte 0x22

.section .foo,"ax",@progbits,unique,6
baz:
  .byte 0x33

.section .foo,"ax",@progbits,unique,7
qux.__uniq.111.llvm.444:
  .byte 0x44

.section .foo,"ax",@progbits,unique,8
qux.__uniq.333.llvm.444:
  .byte 0x45

.section .foo,"ax",@progbits,unique,9
uniq.__uniq.222:
  .byte 0x4a

.section .foo,"ax",@progbits,unique,10
cold_entry.llvm.222:
  .byte 0x51

.section .foo,"ax",@progbits,unique,11
cold_entry.llvm.222.cold:
  .byte 0x52

.section .foo,"ax",@progbits,unique,12
exact.llvm.555:
  .byte 0x66

.section .foo,"ax",@progbits,unique,13
matched.llvm.111:
  .byte 0x77

.section .foo,"ax",@progbits,unique,14
matched.llvm.222:
  .byte 0x88

.section .foo,"ax",@progbits,unique,15
matched:
  .byte 0x89

.section .foo,"ax",@progbits,unique,16
bare_matched:
  .byte 0x99

.section .foo,"ax",@progbits,unique,17
bare_matched.llvm.222:
  .byte 0xaa

.section .foo,"ax",@progbits,unique,18
case_a.llvm.111:
  .byte 0xa1

.section .foo,"ax",@progbits,unique,19
case_a.llvm.222:
  .byte 0xa2

.section .foo,"ax",@progbits,unique,20
case_b:
  .byte 0xb1

.section .foo,"ax",@progbits,unique,21
case_b.llvm.222:
  .byte 0xb2

.section .foo,"ax",@progbits,unique,22
case_b2:
  .byte 0xb3

.section .foo,"ax",@progbits,unique,23
case_b2.llvm.222:
  .byte 0xb4

.section .foo,"ax",@progbits,unique,24
collide.llvm.222:
  .byte 0xc1

.section .foo,"ax",@progbits,unique,25
collide.llvm.333:
  .byte 0xc2

.section .foo,"ax",@progbits,unique,26
other:
  .byte 0xbb

.text
.global _start
_start:
  nop
