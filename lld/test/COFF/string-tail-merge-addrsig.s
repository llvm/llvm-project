# REQUIRES: x86

## The linker must not tail merge a string literal section if the
## address-significance table of its object file contains a symbol from that
## section. This rule is necessary for AddressSanitizer:
## - AddressSanitizer adds a redzone after a string literal and keeps the ??_C@
##   name.
## - AddressSanitizer makes the symbol address-significant, because it gives
##   the address and the size of each instrumented global variable to its
##   runtime.
##
## The linker must not put such a section in the tail of a different section.
## The linker must not put such a section at the address of a section with the
## same contents. The linker also must not put a different section in the tail
## of such a section.

# RUN: rm -rf %t && split-file %s %t
# RUN: cat %t/strings.s %t/listed.s > %t/sig.s
# RUN: cat %t/strings.s %t/empty.s > %t/nosig.s
# RUN: llvm-mc -triple=x86_64-windows-msvc -filetype=obj %t/main.s -o %t/main.obj
# RUN: llvm-mc -triple=x86_64-windows-msvc -filetype=obj %t/sig.s -o %t/sig.obj
# RUN: llvm-mc -triple=x86_64-windows-msvc -filetype=obj %t/nosig.s -o %t/nosig.obj
# RUN: llvm-mc -triple=x86_64-windows-msvc -filetype=obj %t/strings.s -o %t/notable.obj
# RUN: llvm-readobj --addrsig %t/sig.obj | FileCheck %s --check-prefix=TABLE
# RUN: llvm-readobj --sections %t/notable.obj | FileCheck %s --check-prefix=NOTABLE

## local_bar is a static symbol in the section of ??_C@local_bar. The table
## does not contain the leader symbol of that section.
# TABLE:      Addrsig [
# TABLE-NEXT:   Sym: ??_C@sig_hello_world
# TABLE-NEXT:   Sym: ??_C@sig_world
# TABLE-NEXT:   Sym: ??_C@sig_dup_world
# TABLE-NEXT:   Sym: local_bar
# TABLE-NEXT: ]

# NOTABLE-NOT: .llvm_addrsig

## With the default options, string tail merging is on because ICF is on. Also
## do the test with string tail merging on and ICF off.
# RUN: lld-link %t/main.obj %t/sig.obj /out:%t/sig.exe /entry:main /subsystem:console /map:%t/sig.map
# RUN: FileCheck %s --check-prefix=SIG -DOBJ=sig.obj < %t/sig.map
# RUN: llvm-objdump -s -j .rdata %t/sig.exe | FileCheck %s --check-prefix=SIG-DATA
# RUN: lld-link %t/main.obj %t/sig.obj /out:%t/sig2.exe /entry:main /subsystem:console /map:%t/sig2.map /opt:noicf /opt:lldtailmerge
# RUN: FileCheck %s --check-prefix=SIG -DOBJ=sig.obj < %t/sig2.map
# RUN: llvm-objdump -s -j .rdata %t/sig2.exe | FileCheck %s --check-prefix=SIG-DATA

## The four sections with a symbol in the table do not use the same storage.
## They are in the input sequence. The linker tail merges the other sections.
## It puts "bar" in the tail of "foo bar", and it does the same for the other
## "bar" section. "orld" is a tail only of sections with a symbol in the table.
## Thus, the linker does not put "orld" in the tail of a section.
# SIG:      0002:00000000 ??_C@sig_hello_world {{.*}} [[OBJ]]
# SIG-NEXT: 0002:0000000c ??_C@sig_world {{.*}} [[OBJ]]
# SIG-NEXT: 0002:00000012 ??_C@sig_dup_world {{.*}} [[OBJ]]
# SIG-NEXT: 0002:00000018 ??_C@local_bar {{.*}} [[OBJ]]
# SIG-NEXT: 0002:0000001c ??_C@foo_bar {{.*}} [[OBJ]]
# SIG-NEXT: 0002:00000020 ??_C@bar {{.*}} [[OBJ]]
# SIG-NEXT: 0002:00000020 ??_C@dup_bar {{.*}} [[OBJ]]
# SIG-NEXT: 0002:00000024 ??_C@orld {{.*}} [[OBJ]]

# SIG-DATA:      140002000 68656c6c 6f20776f 726c6400 776f726c  hello world.worl
# SIG-DATA-NEXT: 140002010 6400776f 726c6400 62617200 666f6f20  d.world.bar.foo
# SIG-DATA-NEXT: 140002020 62617200 6f726c64 00                 bar.orld.

## Use an object file with a table that contains none of the symbols. Also use
## an object file with no table (for example, an MSVC object file). The linker
## tail merges all sections.
# RUN: lld-link %t/main.obj %t/nosig.obj /out:%t/nosig.exe /entry:main /subsystem:console /map:%t/nosig.map
# RUN: FileCheck %s --check-prefix=MERGED -DOBJ=nosig.obj < %t/nosig.map
# RUN: llvm-objdump -s -j .rdata %t/nosig.exe | FileCheck %s --check-prefix=MERGED-DATA
# RUN: lld-link %t/main.obj %t/notable.obj /out:%t/notable.exe /entry:main /subsystem:console /map:%t/notable.map
# RUN: FileCheck %s --check-prefix=MERGED -DOBJ=notable.obj < %t/notable.map
# RUN: llvm-objdump -s -j .rdata %t/notable.exe | FileCheck %s --check-prefix=MERGED-DATA
# RUN: lld-link %t/main.obj %t/notable.obj /out:%t/notable2.exe /entry:main /subsystem:console /map:%t/notable2.map /opt:noicf /opt:lldtailmerge
# RUN: FileCheck %s --check-prefix=MERGED -DOBJ=notable.obj < %t/notable2.map
# RUN: llvm-objdump -s -j .rdata %t/notable2.exe | FileCheck %s --check-prefix=MERGED-DATA

# MERGED:      0002:00000000 ??_C@foo_bar {{.*}} [[OBJ]]
# MERGED-NEXT: 0002:00000004 ??_C@local_bar {{.*}} [[OBJ]]
# MERGED-NEXT: 0002:00000004 ??_C@bar {{.*}} [[OBJ]]
# MERGED-NEXT: 0002:00000004 ??_C@dup_bar {{.*}} [[OBJ]]
# MERGED-NEXT: 0002:00000008 ??_C@sig_hello_world {{.*}} [[OBJ]]
# MERGED-NEXT: 0002:0000000e ??_C@sig_world {{.*}} [[OBJ]]
# MERGED-NEXT: 0002:0000000e ??_C@sig_dup_world {{.*}} [[OBJ]]
# MERGED-NEXT: 0002:0000000f ??_C@orld {{.*}} [[OBJ]]

# MERGED-DATA:      140002000 666f6f20 62617200 68656c6c 6f20776f  foo bar.hello wo
# MERGED-DATA-NEXT: 140002010 726c6400                             rld.

## Two object files define the same COMDAT sections, and only the table of
## sig.obj contains their symbols. The output gets the sections of the first
## object file. Thus, the linker uses the table of the first object file. A
## discarded section and the table entries for its symbols have no effect on
## string tail merging.
# RUN: lld-link %t/main.obj %t/sig.obj %t/nosig.obj /out:%t/both.exe /entry:main /subsystem:console /map:%t/both.map
# RUN: FileCheck %s --check-prefix=SIG -DOBJ=sig.obj < %t/both.map
# RUN: llvm-objdump -s -j .rdata %t/both.exe | FileCheck %s --check-prefix=SIG-DATA
# RUN: lld-link %t/main.obj %t/nosig.obj %t/sig.obj /out:%t/both2.exe /entry:main /subsystem:console /map:%t/both2.map
# RUN: FileCheck %s --check-prefix=MERGED -DOBJ=nosig.obj < %t/both2.map
# RUN: llvm-objdump -s -j .rdata %t/both2.exe | FileCheck %s --check-prefix=MERGED-DATA

#--- main.s
.globl main
main:
.8byte "??_C@sig_hello_world"
.8byte "??_C@sig_world"
.8byte "??_C@sig_dup_world"
.8byte "??_C@local_bar"
.8byte "??_C@foo_bar"
.8byte "??_C@bar"
.8byte "??_C@dup_bar"
.8byte "??_C@orld"
.addrsig

#--- strings.s
.section .rdata,"dr",discard,"??_C@sig_hello_world"
.globl "??_C@sig_hello_world"
"??_C@sig_hello_world":
.asciz "hello world"

.section .rdata,"dr",discard,"??_C@sig_world"
.globl "??_C@sig_world"
"??_C@sig_world":
.asciz "world"

.section .rdata,"dr",discard,"??_C@sig_dup_world"
.globl "??_C@sig_dup_world"
"??_C@sig_dup_world":
.asciz "world"

.section .rdata,"dr",discard,"??_C@local_bar"
.globl "??_C@local_bar"
"??_C@local_bar":
local_bar:
.asciz "bar"

.section .rdata,"dr",discard,"??_C@foo_bar"
.globl "??_C@foo_bar"
"??_C@foo_bar":
.asciz "foo bar"

.section .rdata,"dr",discard,"??_C@bar"
.globl "??_C@bar"
"??_C@bar":
.asciz "bar"

.section .rdata,"dr",discard,"??_C@dup_bar"
.globl "??_C@dup_bar"
"??_C@dup_bar":
.asciz "bar"

.section .rdata,"dr",discard,"??_C@orld"
.globl "??_C@orld"
"??_C@orld":
.asciz "orld"

#--- listed.s
.addrsig
.addrsig_sym "??_C@sig_hello_world"
.addrsig_sym "??_C@sig_world"
.addrsig_sym "??_C@sig_dup_world"
.addrsig_sym local_bar

#--- empty.s
.addrsig
