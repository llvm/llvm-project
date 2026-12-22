## Check that probes of same-named local functions are decoded against their own
## functions, also when some of the functions have no probes.

# REQUIRES: system-linux

# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown %t/start.s -o %t/start.o
# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown %t/noprobes.s -o %t/noprobes.o
# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown %t/probes.s -o %t/probes.o
# RUN: ld.lld %t/start.o %t/noprobes.o %t/probes.o -o %t/last -q
# RUN: ld.lld %t/start.o %t/probes.o %t/noprobes.o -o %t/first -q
# RUN: llvm-nm -n %t/last > %t/last.txt
# RUN: llvm-bolt %t/last -o %t/last.bolt --lite=0 --print-pseudo-probes=decode >> %t/last.txt 2>&1
# RUN: FileCheck %s --input-file %t/last.txt --check-prefix=LAST
# RUN: llvm-nm -n %t/first > %t/first.txt
# RUN: llvm-bolt %t/first -o %t/first.bolt --lite=0 --print-pseudo-probes=decode >> %t/first.txt 2>&1
# RUN: FileCheck %s --input-file %t/first.txt --check-prefix=FIRST

# LAST:       {{.*}} t foo
# LAST-NEXT:  [[#%x,FOO:]] t foo
# LAST:       Address: [[#%u,FOO]]
# LAST-NEXT:  [Probe]: FUNC: foo Index: 1 Type: Block
# LAST-NEXT:  Address: [[#%u,FOO+1]]
# LAST-NEXT:  [Probe]: FUNC: foo Index: 2 Type: Block
# LAST-NOT:   [Probe]

# FIRST:      [[#%x,FOO:]] t foo
# FIRST-NEXT: {{.*}} t foo
# FIRST:      Address: [[#%u,FOO]]
# FIRST-NEXT: [Probe]: FUNC: foo Index: 1 Type: Block
# FIRST-NEXT: Address: [[#%u,FOO+1]]
# FIRST-NEXT: [Probe]: FUNC: foo Index: 2 Type: Block
# FIRST-NOT:  [Probe]

#--- start.s
  .globl _start
  .type _start, @function
_start:
  retq
  .size _start, .-_start

#--- noprobes.s
  .type foo, @function
foo:
  nop
  retq
  .size foo, .-foo

#--- probes.s
  .type foo, @function
foo:
  .pseudoprobe 6699318081062747564 1 0 0 foo
  nop
  .pseudoprobe 6699318081062747564 2 0 0 foo
  retq
  .size foo, .-foo

  .section .pseudo_probe_desc,"",@progbits
  .quad 6699318081062747564
  .quad 1
  .byte 3
  .ascii "foo"
