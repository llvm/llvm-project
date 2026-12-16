! Check how the driver expands -f(no-)unsafe-math-optimizations into -fc1
! fast-math flags, and when it links crtfastmath.o.

! UNSUPPORTED: system-windows
! UNSUPPORTED: target=powerpc{{.*}}

! -funsafe-math-optimizations turns on everything in -ffast-math except the
! NaN/Inf flags.
! RUN: %flang -funsafe-math-optimizations -fsyntax-only -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=CHECK-UNSAFE %s

! -ffast-math -fno-unsafe-math-optimizations keeps only the NaN/Inf flags.
! RUN: %flang -ffast-math -fno-unsafe-math-optimizations -fsyntax-only -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=CHECK-FAST-NOUNSAFE %s

! The last flag wins: -fno-unsafe-math-optimizations -ffast-math is -ffast-math.
! RUN: %flang -fno-unsafe-math-optimizations -ffast-math -fsyntax-only -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=CHECK-NOUNSAFE-FAST %s

! -fno-unsafe-math-optimizations restores an earlier -ffp-contract= value.
! RUN: %flang -ffp-contract=off -funsafe-math-optimizations \
! RUN:     -fno-unsafe-math-optimizations -fsyntax-only -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=CHECK-CONTRACT-RESTORE %s

! -ffp-contract= after -funsafe-math-optimizations overrides it with a warning.
! RUN: %flang -funsafe-math-optimizations -ffp-contract=off -fsyntax-only -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=CHECK-UNSAFE-CONTRACT %s

! Link step: crtfastmath.o is linked for -funsafe-math-optimizations and for
! -fno-unsafe-math-optimizations -ffast-math.
! RUN: %flang -funsafe-math-optimizations -### %s 2>&1 \
! RUN:           --target=x86_64-unknown-linux -no-pie \
! RUN:           --sysroot=%S/../../../clang/test/Driver/Inputs/basic_linux_tree \
! RUN:     | FileCheck --check-prefix=CHECK-CRT %s
! RUN: %flang -fno-unsafe-math-optimizations -ffast-math -### %s 2>&1 \
! RUN:           --target=x86_64-unknown-linux -no-pie \
! RUN:           --sysroot=%S/../../../clang/test/Driver/Inputs/basic_linux_tree \
! RUN:     | FileCheck --check-prefix=CHECK-CRT %s

! Link step: crtfastmath.o is left out for -O3 -ffast-math
! -fno-unsafe-math-optimizations.
! RUN: %flang -O3 -ffast-math -fno-unsafe-math-optimizations -### %s 2>&1 \
! RUN:           --target=x86_64-unknown-linux -no-pie \
! RUN:           --sysroot=%S/../../../clang/test/Driver/Inputs/basic_linux_tree \
! RUN:     | FileCheck --check-prefix=CHECK-NO-CRT %s

! CHECK-UNSAFE: -fc1
! CHECK-UNSAFE-NOT: -ffast-math
! CHECK-UNSAFE-NOT: -menable-no-infs
! CHECK-UNSAFE-NOT: -menable-no-nans
! CHECK-UNSAFE-SAME: -ffp-contract=fast
! CHECK-UNSAFE-SAME: -fapprox-func
! CHECK-UNSAFE-SAME: -fno-signed-zeros
! CHECK-UNSAFE-SAME: -mreassociate
! CHECK-UNSAFE-SAME: -freciprocal-math

! CHECK-FAST-NOUNSAFE: -fc1
! CHECK-FAST-NOUNSAFE-NOT: -ffast-math
! CHECK-FAST-NOUNSAFE-NOT: -ffp-contract
! CHECK-FAST-NOUNSAFE-SAME: -menable-no-infs
! CHECK-FAST-NOUNSAFE-SAME: -menable-no-nans
! CHECK-FAST-NOUNSAFE-NOT: -fapprox-func
! CHECK-FAST-NOUNSAFE-NOT: -fno-signed-zeros
! CHECK-FAST-NOUNSAFE-NOT: -mreassociate
! CHECK-FAST-NOUNSAFE-NOT: -freciprocal-math

! CHECK-NOUNSAFE-FAST: -fc1
! CHECK-NOUNSAFE-FAST-SAME: -ffast-math

! CHECK-CONTRACT-RESTORE: -fc1
! CHECK-CONTRACT-RESTORE-SAME: -ffp-contract=off
! CHECK-CONTRACT-RESTORE-NOT: -fapprox-func

! CHECK-UNSAFE-CONTRACT: warning: overriding '-funsafe-math-optimizations' option with '-ffp-contract=off' [-Woverriding-option]
! CHECK-UNSAFE-CONTRACT: -fc1
! CHECK-UNSAFE-CONTRACT-SAME: -ffp-contract=off

! CHECK-CRT: {{crtbegin.?\.o}}
! CHECK-CRT-SAME: crtfastmath.o
! CHECK-CRT-SAME: {{crtend.?\.o}}

! CHECK-NO-CRT: {{crtbegin.?\.o}}
! CHECK-NO-CRT-NOT: crtfastmath.o
! CHECK-NO-CRT: {{crtend.?\.o}}
