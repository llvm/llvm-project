# REQUIRES: x86

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64 b.s -o b.o
# RUN: echo 'v1 {};' > ver
# RUN: ld.lld -shared --version-script=ver -o out a.o --start-lib b.o --end-lib
# RUN: llvm-readelf -S --dyn-syms out | FileCheck %s
## With one thread, b.o is parsed lazily before its group signatures are
## interned. The signature foo@@v1 must not be shortened to foo.
# RUN: ld.lld -shared --version-script=ver --threads=1 -o out --start-lib b.o --end-lib a.o
# RUN: llvm-readelf -S --dyn-syms out | FileCheck %s

# CHECK:       [ [[#SEC:]]] .sec PROGBITS
# CHECK-LABEL: Symbol table '.dynsym'
# CHECK:       NOTYPE GLOBAL DEFAULT [[#SEC]] zed

#--- a.s
  call bar@plt
## The other file also has a section in the zed comdat, but it defines the
## symbol zed. That means that we will have a lazy symbol zed, but when adding
## the actual file zed will be undefined.
.section .sec,"aG",@progbits,zed,comdat
.global zed
zed:
.section .ver,"aG",@progbits,"foo@@v1",comdat
.global "foo@@v1"
"foo@@v1":

#--- b.s
.global bar
bar:
.section .sec,"aG",@progbits,zed,comdat
.global zed
zed:
.section .ver,"aG",@progbits,"foo@@v1",comdat
.global "foo@@v1"
"foo@@v1":
