# REQUIRES: zlib, x86

# RUN: %python %p/Inputs/check-odr-transport.py %t.transport ld.lld
# RUN: %python %p/Inputs/gen-malformed-odrtab.py %t.good.s good
# RUN: %python %p/Inputs/gen-malformed-odrtab.py %t.conflict.s conflict
# RUN: %python %p/Inputs/gen-malformed-odrtab.py %t.zlib.s corrupt-zlib
# RUN: %python %p/Inputs/gen-malformed-odrtab.py %t.count.s huge-file-count
# RUN: %python %p/Inputs/gen-malformed-odrtab.py %t.partial.s partial-record
# RUN: %python %p/Inputs/gen-malformed-odrtab.py %t.trailing.s trailing-byte
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t.good.s -o %t.good.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t.conflict.s -o %t.conflict.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t.zlib.s -o %t.zlib.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t.count.s -o %t.count.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t.partial.s -o %t.partial.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t.trailing.s -o %t.trailing.o

# Retain ordinary-link coverage of corrupt streams and impossible counts.
# RUN: ld.lld --entry=0 %t.zlib.o -o %t.zlib 2>&1 | FileCheck %s --check-prefix=ZLIB
# ZLIB: warning: {{.*}}: failed to decompress .llvm.odr section (declared size {{[0-9]+}}): zlib error: Z_DATA_ERROR; skipping
# RUN: ld.lld --entry=0 %t.count.o -o %t.count 2>&1 | FileCheck %s --check-prefix=COUNT
# COUNT: warning: {{.*}}: invalid .llvm.odr section: file count 4294967295 exceeds remaining payload; skipping

# Positive control: the fixtures really do conflict if both sections are valid.
# ODR violations are warnings by default (Exit 0); --odr-error promotes them.
# RUN: ld.lld --threads=1 %t.good.o %t.conflict.o -o %t.conflict 2>&1 | FileCheck %s --check-prefix=CONFLICT
# RUN: not ld.lld --threads=1 %t.good.o %t.conflict.o -o %t.conflict-error --odr-error 2>&1 | FileCheck %s --check-prefix=CONFLICT-ERROR
# CONFLICT: warning: ODR violation detected: transactional_symbol
# CONFLICT-ERROR: error: ODR violation detected: transactional_symbol

# The partial table contains one complete entry with the same name as the good
# table but a different hash, followed by a truncated entry. If the complete
# prefix leaks into per-file state, either link reports an ODR violation. Both
# orders must instead retain only the good section.
# RUN: ld.lld --threads=1 %t.good.o %t.partial.o -o %t.forward 2>&1 | FileCheck %s --check-prefix=PARTIAL --implicit-check-not="ODR violation detected"
# RUN: ld.lld --threads=1 %t.partial.o %t.good.o -o %t.reverse 2>&1 | FileCheck %s --check-prefix=PARTIAL --implicit-check-not="ODR violation detected"
# PARTIAL: warning: {{.*}}: invalid .llvm.odr section: truncated item record at byte {{[0-9]+}}; skipping

# Exact consumption is part of the same transaction: a valid record followed
# by junk must also publish no entries.
# RUN: ld.lld --threads=1 %t.good.o %t.trailing.o -o %t.trailing 2>&1 | FileCheck %s --check-prefix=TRAILING --implicit-check-not="ODR violation detected"
# TRAILING: warning: {{.*}}: invalid .llvm.odr section: 1 trailing byte(s); skipping

# This source file intentionally has no assembly body; all inputs are generated
# above so compressed and malformed bytes remain explicit and deterministic.
