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
## - merged.Tgm matches local merged (GlobalMergeFunc suffix)
## - matched.llvm.111 exact match does not pull in sibling matched.llvm.222
## - bare_matched exact match does not pull in sibling bare_matched.llvm.222
## - other.suffix does not match other (non-LLVM suffix untouched)
# RUN: ld.lld --symbol-ordering-file=%t/order.txt %t/a.o -o %t/out 2>&1 | \
# RUN:   FileCheck %s --check-prefix=WARN --implicit-check-not=warning:
# RUN: llvm-objdump -s %t/out | FileCheck %s --check-prefix=ORDER

# WARN-DAG: warning: symbol ordering file: no such symbol: exact.llvm.999
# WARN-DAG: warning: symbol ordering file: no such symbol: other.suffix

# ORDER:      Contents of section .foo:
# ORDER-NEXT:  11223344 55667799 88aabb

#--- order.txt
exact.llvm.999
foo.llvm.111
bar
baz.llvm.333
qux.__uniq.111.llvm.222
merged.Tgm
exact.llvm.555
matched.llvm.111
bare_matched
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
merged:
  .byte 0x55

.section .foo,"ax",@progbits,unique,6
exact.llvm.555:
  .byte 0x66

.section .foo,"ax",@progbits,unique,7
matched.llvm.111:
  .byte 0x77

.section .foo,"ax",@progbits,unique,8
matched.llvm.222:
  .byte 0x88

.section .foo,"ax",@progbits,unique,9
bare_matched:
  .byte 0x99

.section .foo,"ax",@progbits,unique,10
bare_matched.llvm.222:
  .byte 0xaa

.section .foo,"ax",@progbits,unique,11
other:
  .byte 0xbb

.text
.global _start
_start:
  nop
