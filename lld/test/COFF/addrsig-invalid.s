# REQUIRES: x86

## ICF and string tail merging read the address-significance table. Each of
## them must give an error for an incorrect table.

# RUN: rm -rf %t && split-file %s %t
# RUN: cat %t/main.s %t/truncated.s > %t/truncated-table.s
# RUN: cat %t/main.s %t/index.s > %t/bad-index.s
# RUN: llvm-mc -triple=x86_64-windows-msvc -filetype=obj %t/truncated-table.s -o %t/truncated-table.obj
# RUN: llvm-mc -triple=x86_64-windows-msvc -filetype=obj %t/bad-index.s -o %t/bad-index.obj

# RUN: env LLD_IN_TEST=1 not lld-link %t/truncated-table.obj /out:%t/a.exe /entry:main /subsystem:console /opt:noref /opt:icf /opt:nolldtailmerge 2>&1 | FileCheck %s --check-prefix=DECODE
# RUN: env LLD_IN_TEST=1 not lld-link %t/truncated-table.obj /out:%t/a.exe /entry:main /subsystem:console /opt:noicf /opt:lldtailmerge 2>&1 | FileCheck %s --check-prefix=DECODE
# RUN: env LLD_IN_TEST=1 not lld-link %t/bad-index.obj /out:%t/a.exe /entry:main /subsystem:console /opt:noref /opt:icf /opt:nolldtailmerge 2>&1 | FileCheck %s --check-prefix=INDEX
# RUN: env LLD_IN_TEST=1 not lld-link %t/bad-index.obj /out:%t/a.exe /entry:main /subsystem:console /opt:noicf /opt:lldtailmerge 2>&1 | FileCheck %s --check-prefix=INDEX

# DECODE: error: {{.*}}truncated-table.obj: could not decode addrsig section: malformed uleb128, extends past end
# INDEX: error: {{.*}}bad-index.obj: invalid symbol index in addrsig section

#--- main.s
.globl main
main:
.8byte "??_C@hello"

.section .rdata,"dr",discard,"??_C@hello"
.globl "??_C@hello"
"??_C@hello":
.asciz "hello"

#--- truncated.s
## This is a ULEB128 value. The continuation bit of its last byte is set.
.section .llvm_addrsig,"dr"
.byte 0x80

#--- index.s
## This is the symbol index 1000.
.section .llvm_addrsig,"dr"
.byte 0xe8, 0x07
