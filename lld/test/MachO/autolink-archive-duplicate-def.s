# REQUIRES: x86
## When two autolinked archives define the same symbol, a reference to it from
## a member that an autolinked archive pulled out of a command-line archive
## must load only the first.

# RUN: rm -rf %t; split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/main.s -o %t/main.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/x.s -o %t/x.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/y.s -o %t/y.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/a.s -o %t/a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/b.s -o %t/b.o
# RUN: llvm-ar rcs %t/libx.a %t/x.o
# RUN: llvm-ar rcs %t/liby.a %t/y.o
# RUN: llvm-ar rcs %t/liba.a %t/a.o
# RUN: llvm-ar rcs %t/libb.a %t/b.o
# RUN: %lld -lSystem %t/main.o %t/libx.a -L%t -why_load -o %t/out | FileCheck %s

# CHECK-DAG: _y forced load of {{.*}}liby.a(y.o)
# CHECK-DAG: _x forced load of {{.*}}libx.a(x.o)
# CHECK-DAG: _foo forced load of {{.*}}liba.a(a.o)
# CHECK-NOT: libb.a

#--- main.s
.linker_option "-ly"
.linker_option "-la"
.linker_option "-lb"
.globl _main
_main:
  callq _y
  ret

#--- y.s
.globl _y
_y:
  callq _x
  ret

#--- x.s
.globl _x
_x:
  callq _foo
  ret

#--- a.s
.globl _foo
_foo:
  ret

#--- b.s
.globl _foo
_foo:
  ret
