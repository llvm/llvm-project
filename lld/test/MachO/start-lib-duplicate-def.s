# REQUIRES: x86
## When two --start-lib objects define the same symbol, a reference to it must
## load only the first.

# RUN: rm -rf %t; split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/main.s -o %t/main.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/a.s -o %t/a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/b.s -o %t/b.o
# RUN: %lld -lSystem %t/main.o --start-lib %t/a.o %t/b.o --end-lib \
# RUN:   -why_load -o %t/out | FileCheck %s

# CHECK:     _foo forced load of {{.*}}a.o
# CHECK-NOT: b.o

## A symbol defined by an already-loaded lazy object must satisfy later
## references so an earlier lazy object defining the same symbol is not loaded.
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/main2.s -o %t/main2.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/z.s -o %t/z.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/x.s -o %t/x.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/w.s -o %t/w.o
# RUN: %lld -lSystem %t/main2.o --start-lib %t/z.o --end-lib \
# RUN:   --start-lib %t/x.o %t/w.o --end-lib -why_load -o %t/out2 | FileCheck %s --check-prefix=SATISFIED
# RUN: rm -f %t/libz.a %t/libx.a
# RUN: llvm-ar rcs %t/libz.a %t/z.o
# RUN: llvm-ar rcs %t/libx.a %t/x.o %t/w.o
# RUN: %lld -lSystem %t/main2.o %t/libz.a %t/libx.a \
# RUN:   -why_load -o %t/out3 | FileCheck %s --check-prefix=SATISFIED

# SATISFIED:     _bar forced load of {{.*}}x.o
# SATISFIED:     _baz forced load of {{.*}}w.o
# SATISFIED-NOT: z.o

## Same-BFS-level case: when a single object references both _bar and _foo,
## loading x.o for _bar satisfies _foo so z.o is not loaded.
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/main_bar_foo.s -o %t/main_bar_foo.o
# RUN: %lld -lSystem %t/libz.a %t/libx.a %t/main_bar_foo.o \
# RUN:   -why_load -o %t/out4 | FileCheck %s --check-prefix=SAME-LEVEL
# RUN: %lld -lSystem %t/main_bar_foo.o %t/libz.a %t/libx.a \
# RUN:   -why_load -o %t/out5 | FileCheck %s --check-prefix=SAME-LEVEL

# SAME-LEVEL:     _bar forced load of {{.*}}x.o
# SAME-LEVEL-NOT: z.o

## x2.o satisfies both _a and _b. f.o is then still needed for _d, and also
## satisfies _e, so h.o is not loaded.
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/main_abde.s -o %t/main_abde.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/h.s -o %t/h.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/f.s -o %t/f.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/x2.s -o %t/x2.o
# RUN: %lld -lSystem %t/main_abde.o --start-lib %t/h.o %t/f.o %t/x2.o --end-lib \
# RUN:   -why_load -o %t/out6 | FileCheck %s --check-prefix=IN-ORDER --implicit-check-not=h.o

# IN-ORDER:      _a forced load of {{.*}}x2.o
# IN-ORDER-NEXT: _d forced load of {{.*}}f.o

#--- main.s
.globl _main
_main:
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

#--- main2.s
.globl _main
_main:
  callq _bar
  ret

#--- z.s
.globl _foo
_foo:
  ret

#--- x.s
.globl _bar, _foo
_bar:
  callq _baz
  ret
_foo:
  ret

#--- w.s
.globl _baz
_baz:
  callq _foo
  ret

#--- main_bar_foo.s
.globl _main
_main:
  callq _bar
  callq _foo
  ret

#--- main_abde.s
.globl _main
_main:
  callq _a
  callq _b
  callq _d
  callq _e
  ret

#--- h.s
.globl _e
_e:
  ret

#--- f.s
.globl _b, _d, _e
.weak_definition _b
_b:
  ret
_d:
  ret
_e:
  ret

#--- x2.s
.globl _a, _b
.weak_definition _b
_a:
  ret
_b:
  ret
