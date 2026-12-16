# REQUIRES: x86

## Regression test for shared ODR table writes with threaded linking.
##
## ObjFile::parse reads ODR tables serially before parallel section
## initialization. Moving shared SymbolTable::odrTab writes into that parallel
## phase would race during StringMap growth and could crash the linker.
##
## This test links many object files, each carrying a large .odrtab (many
## distinct symbol names, i.e. many rehashes), under thread parallelism and
## checks for a clean, deterministic result and correct ODR diagnostics.

## Many distinct symbols across files: no violation, must link successfully
## without crashing during the parallel section-init phase and report that the
## ODR check completed.
# RUN: %python %p/Inputs/gen-odrtab.py %t0.s 0 400 unique
# RUN: %python %p/Inputs/gen-odrtab.py %t1.s 1 400 unique
# RUN: %python %p/Inputs/gen-odrtab.py %t2.s 2 400 unique
# RUN: %python %p/Inputs/gen-odrtab.py %t3.s 3 400 unique
# RUN: %python %p/Inputs/gen-odrtab.py %t4.s 4 400 unique
# RUN: %python %p/Inputs/gen-odrtab.py %t5.s 5 400 unique
# RUN: %python %p/Inputs/gen-odrtab.py %t6.s 6 400 unique
# RUN: %python %p/Inputs/gen-odrtab.py %t7.s 7 400 unique
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t0.s -o %t0.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t1.s -o %t1.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t2.s -o %t2.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t3.s -o %t3.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t4.s -o %t4.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t5.s -o %t5.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t6.s -o %t6.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t7.s -o %t7.o
# RUN: ld.lld --threads=8 %t0.o %t1.o %t2.o %t3.o %t4.o %t5.o %t6.o %t7.o -o %t.elf > %t.out 2> %t.no-conflict.err
# RUN: count 0 < %t.out
# RUN: FileCheck %s --check-prefix=NO-CONFLICT < %t.no-conflict.err

# NO-CONFLICT: ODR check completed: no violations detected (3200 symbols checked)

## Same symbol names but a different hash per file: the parallel parse must
## still feed the single-threaded merge/report correctly and flag the ODR
## violation.
# RUN: %python %p/Inputs/gen-odrtab.py %td0.s 0 400 shared_diff
# RUN: %python %p/Inputs/gen-odrtab.py %td1.s 1 400 shared_diff
# RUN: %python %p/Inputs/gen-odrtab.py %td2.s 2 400 shared_diff
# RUN: %python %p/Inputs/gen-odrtab.py %td3.s 3 400 shared_diff
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %td0.s -o %td0.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %td1.s -o %td1.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %td2.s -o %td2.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %td3.s -o %td3.o
# RUN: ld.lld --error-limit=1 --threads=8 %td0.o %td1.o %td2.o %td3.o -o %td.elf 2>&1 | tee %t.err
# RUN: FileCheck %s --input-file=%t.err
# RUN: grep -c 'ODR violation detected: clash_' %t.err | FileCheck %s --check-prefix=COUNT
# RUN: grep -c '>>> defined in' %t.err | FileCheck %s --check-prefix=DEFINITIONS

# CHECK: warning: ODR violation detected: clash_
# CHECK: clash_399
# COUNT: 400
# DEFINITIONS: 1600
