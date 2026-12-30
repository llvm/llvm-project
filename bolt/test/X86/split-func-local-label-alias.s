## Check that a zero-sized local label sharing the entry address of a split
## function is not treated as a function symbol when the symbol table is
## rewritten: it must keep a zero size and must not get a split fragment
## (.cold.N) symbol. Otherwise the output can't be read back by BOLT when the
## label name is not unique ("parent function not found for
## PG.Lstub.func_end0.cold.0/1").
##
## Such labels come e.g. from assembling with temporary labels preserved
## (-Wa,-L): .Lfunc_end0 at the end of a function in one object ends up at the
## address of a function placed next by the linker.

# REQUIRES: system-linux

# RUN: rm -rf %t && split-file %s %t
# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown -save-temp-labels \
# RUN:   %t/stub1.s -o %t/stub1.o
# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown -save-temp-labels \
# RUN:   %t/stub2.s -o %t/stub2.o
# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown %t/main.s \
# RUN:   -o %t/main.o
# RUN: ld.lld -q -e main %t/stub1.o %t/stub2.o %t/main.o -o %t/exe
## main calls foo once; foo's cold block is never executed.
# RUN: echo '1 main 2 1 foo 0 0 10' > %t/fdata

## stub2's .Lstub.func_end0 is at foo's address.
# RUN: llvm-readelf -sW %t/exe | FileCheck %s --check-prefix=CHECK-INPUT
# CHECK-INPUT:      FILE LOCAL DEFAULT ABS stub2.s
# CHECK-INPUT-NEXT: FUNC LOCAL DEFAULT [[#]] stub
# CHECK-INPUT-NEXT: [[#%x,FOO:]] 0 NOTYPE LOCAL DEFAULT [[#]] .Lstub.func_end0
# CHECK-INPUT:      [[#%x,FOO]] {{[0-9]+}} FUNC GLOBAL DEFAULT [[#]] foo

# RUN: llvm-bolt %t/exe -o %t/exe.bolt --data %t/fdata --split-functions \
# RUN:   --split-all-cold --enable-bat
# RUN: llvm-readelf -sW %t/exe.bolt | FileCheck %s \
# RUN:   --implicit-check-not=func_end0.cold

## foo is split, and the label moves with foo but stays zero-sized.
# CHECK:      FILE LOCAL DEFAULT ABS stub2.s
# CHECK-NEXT: FUNC LOCAL DEFAULT [[#]] stub
# CHECK-NEXT: [[#%x,FOO:]] 0 NOTYPE LOCAL DEFAULT [[#]] .Lstub.func_end0
# CHECK:      FUNC LOCAL DEFAULT [[#]] foo.cold.0
# CHECK-NEXT: [[#%x,FOO]] {{[0-9]+}} FUNC GLOBAL DEFAULT [[#]] foo

## The output can be read back.
# RUN: echo 'B 0 0 1 0' > %t/preagg
# RUN: perf2bolt %t/exe.bolt -p %t/preagg --pa -o %t/exe.bolt.fdata 2>&1 | \
# RUN:   FileCheck %s --check-prefix=CHECK-READ
# CHECK-READ-NOT: BOLT-ERROR
# CHECK-READ: PERF2BOLT: wrote

#--- stub1.s
  .file "stub1.s"
  .text
  .type stub,@function
stub:
  ud2
  ud2
.Lstub.func_end0:
  .size stub, .Lstub.func_end0-stub

#--- stub2.s
  .file "stub2.s"
  .text
  .type stub,@function
stub:
  ud2
  ud2
.Lstub.func_end0:
  .size stub, .Lstub.func_end0-stub

#--- main.s
  .file "main.s"
  .text
  .globl foo
  .type foo,@function
foo:
  testq %rdi, %rdi
  je 1f
  movl $1, %eax
  retq
1:
  movl $2, %eax
  retq
  .size foo, .-foo

  .globl main
  .type main,@function
main:
  xorl %edi, %edi
  callq foo
  retq
  .size main, .-main
