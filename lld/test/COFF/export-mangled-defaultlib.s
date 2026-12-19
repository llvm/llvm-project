# REQUIRES: x86
# RUN: rm -rf %t.dir && split-file %s %t.dir && cd %t.dir
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc main.s -o main.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc start.s -o start.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc cxx.s -o cxx.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc plain.s -o plain.obj
# RUN: llvm-lib -out:early.lib start.obj cxx.obj
# RUN: llvm-lib -out:late.lib plain.obj

# The entry point's member brings in late.lib, which defines foo, so the foo
# export must not fall back to ?foo@@YAHXZ before that member is loaded.
# RUN: lld-link -dll -entry:start_fn main.obj -def:exports.def -out:out.dll -map:out.map
# RUN: FileCheck %s --implicit-check-not='?foo@@YAHXZ' < out.map

# CHECK: foo {{[0-9a-f]+}} late:plain.obj

#--- main.s
  .text
  .globl main_fn
main_fn:
  call use_fn
  retq
  .section .drectve,"yn"
  .ascii " /defaultlib:early.lib"

#--- start.s
  .text
  .globl start_fn
start_fn:
  retq
  .section .drectve,"yn"
  .ascii " /defaultlib:late.lib"

#--- cxx.s
  .text
  .globl "?foo@@YAHXZ"
"?foo@@YAHXZ":
  jmp missing_fn

#--- plain.s
  .text
  .globl use_fn
use_fn:
  retq
  .globl foo
foo:
  movl $1, %eax
  retq

#--- exports.def
EXPORTS
  foo
