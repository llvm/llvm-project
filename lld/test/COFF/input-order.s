# REQUIRES: x86

## The driver queues command-line inputs, searches for and opens each batch
## (in parallel on 64-bit Windows), deduplicates command-line inputs before
## adding any file in the batch, and adds inputs in queue order. Verify that
## order, extensionless .obj lookup, duplicate suppression across spellings,
## /wholearchive promotion, /defaultlib deduplication against later command-line
## inputs, and thread-count invariance (/threads:1 vs /threads:8).

# RUN: rm -rf %t && split-file %s %t && mkdir %t/libs %t/out1 %t/out8
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/main.s -o %t/main.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/noext.s -o %t/libs/noext.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/dup.s -o %t/dup.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/thin.s -o %t/thin.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/regular.s -o %t/regular.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/default.s -o %t/default.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/whole.s -o %t/whole.obj
# RUN: llvm-ar rcsT %t/thin.lib %t/thin.obj
# RUN: llvm-ar rcs %t/regular.lib %t/regular.obj
# RUN: llvm-ar rcs %t/libs/default.lib %t/default.obj
# RUN: llvm-ar rcs %t/whole.lib %t/whole.obj

## "noext" has no extension and resolves to libs/noext.obj via /libpath.
## dup.obj and whole.lib are listed twice with "/./" on the second mention; the
## second mention is dropped, and /wholearchive:%t/./whole.lib promotes the
## first mention of whole.lib (nothing references whole_fn). main.obj has
## /defaultlib:default.lib (queued before archive members pulled in by later
## inputs) and /defaultlib:regular.lib (already seen in Pass 2 from the command
## line, so not queued a second time).
# RUN: lld-link /dll /noentry /brepro /verbose /threads:1 /libpath:%t/libs \
# RUN:   /out:%t/out1/out.dll /implib:%t/out1/out.lib %t/main.obj noext \
# RUN:   %t/dup.obj %t/thin.lib %t/./dup.obj %t/whole.lib %t/regular.lib \
# RUN:   /wholearchive:%t/./whole.lib 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not="Reading "
# RUN: lld-link /dll /noentry /brepro /verbose /threads:8 /libpath:%t/libs \
# RUN:   /out:%t/out8/out.dll /implib:%t/out8/out.lib %t/main.obj noext \
# RUN:   %t/dup.obj %t/thin.lib %t/./dup.obj %t/whole.lib %t/regular.lib \
# RUN:   /wholearchive:%t/./whole.lib 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not="Reading "
# RUN: diff %t/out1/out.dll %t/out8/out.dll
# RUN: diff %t/out1/out.lib %t/out8/out.lib

# CHECK: Reading {{.*[/\\]}}main.obj{{$}}
# CHECK: Reading {{.*[/\\]}}noext.obj{{$}}
# CHECK: Reading {{.*[/\\]}}dup.obj{{$}}
# CHECK: Reading {{.*[/\\]}}thin.lib{{$}}
# CHECK: Reading whole.lib(whole.obj){{$}}
# CHECK: Reading {{.*[/\\]}}regular.lib{{$}}
# CHECK: Reading {{.*[/\\]}}default.lib{{$}}
# CHECK: Reading {{.*[/\\]}}thin.obj{{$}}
# CHECK: Reading regular.lib(regular.obj){{$}}
# CHECK: Reading default.lib(default.obj){{$}}

## An input that exists but cannot be opened is still deduplicated across both
## /libpath-resolved and absolute spellings: the error is reported once.
# RUN: not lld-link /dll /noentry /out:%t/out1/err.dll %t/dup.obj \
# RUN:   /libpath:%t libs %t/libs %t/./libs 2>&1 | FileCheck %s --check-prefix=DIR

# DIR:     error: could not open '{{.*[/\\]}}libs':
# DIR-NOT: could not open

#--- main.s
.globl main_fn
.text
main_fn:
  callq noext_fn
  callq dup_fn
  callq thin_fn
  callq regular_fn
  callq default_fn
  retq

.section .drectve,"yn"
.ascii " /defaultlib:default.lib /defaultlib:regular.lib /export:main_fn"

#--- noext.s
.globl noext_fn
.text
noext_fn:
  retq

#--- dup.s
.globl dup_fn
.text
dup_fn:
  retq

#--- thin.s
.globl thin_fn
.text
thin_fn:
  retq

#--- regular.s
.globl regular_fn
.text
regular_fn:
  retq

#--- default.s
.globl default_fn
.text
default_fn:
  retq

#--- whole.s
.globl whole_fn
.text
whole_fn:
  retq

.section .drectve,"yn"
.ascii " /export:whole_fn"
