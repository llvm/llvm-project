! Check how the driver expands -f(no-)unsafe-math-optimizations into -fc1
! fast-math flags, and when it links crtfastmath.o.

! Without either option, no fast-math flags are passed to -fc1.
! RUN: %flang -### %s 2>&1 | FileCheck --check-prefix=DEFAULT %s

! -funsafe-math-optimizations turns on everything in -ffast-math except the
! NaN/Inf flags.
! RUN: %flang -funsafe-math-optimizations -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=UNSAFE %s

! -ffast-math -fno-unsafe-math-optimizations keeps only the NaN/Inf flags.
! RUN: %flang -ffast-math -fno-unsafe-math-optimizations -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=FAST-NOUNSAFE %s

! The last flag wins: -fno-unsafe-math-optimizations -ffast-math is -ffast-math.
! RUN: %flang -fno-unsafe-math-optimizations -ffast-math -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=NOUNSAFE-FAST %s

! -fno-unsafe-math-optimizations restores an earlier -ffp-contract= value.
! RUN: %flang -ffp-contract=off -funsafe-math-optimizations \
! RUN:     -fno-unsafe-math-optimizations -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=CONTRACT-RESTORE %s

! -ffp-contract= after -funsafe-math-optimizations overrides it with a warning.
! RUN: %flang -funsafe-math-optimizations -ffp-contract=off -### %s 2>&1 \
! RUN:     | FileCheck --check-prefix=UNSAFE-CONTRACT %s

! Link step: crtfastmath.o is linked when -funsafe-math-optimizations or
! -ffast-math comes last, and left out otherwise. --target picks the gcc
! directory inside the sysroot.
! RUN: %flang -funsafe-math-optimizations -### %s 2>&1 \
! RUN:     --target=x86_64-unknown-linux-gnu \
! RUN:     --sysroot=%S/Inputs/basic_cross_linux_tree \
! RUN:     | FileCheck --check-prefix=CRTFM %s
! RUN: %flang -fno-unsafe-math-optimizations -ffast-math -### %s 2>&1 \
! RUN:     --target=x86_64-unknown-linux-gnu \
! RUN:     --sysroot=%S/Inputs/basic_cross_linux_tree \
! RUN:     | FileCheck --check-prefix=CRTFM %s
! RUN: %flang -ffast-math -fno-unsafe-math-optimizations -### %s 2>&1 \
! RUN:     --target=x86_64-unknown-linux-gnu \
! RUN:     --sysroot=%S/Inputs/basic_cross_linux_tree \
! RUN:     | FileCheck --check-prefix=NO-CRTFM %s
! RUN: %flang -### %s 2>&1 \
! RUN:     --target=x86_64-unknown-linux-gnu \
! RUN:     --sysroot=%S/Inputs/basic_cross_linux_tree \
! RUN:     | FileCheck --check-prefix=NO-CRTFM %s

! DEFAULT: -fc1
! DEFAULT-NOT: -ffast-math
! DEFAULT-NOT: -menable-no-infs
! DEFAULT-NOT: -menable-no-nans
! DEFAULT-NOT: -fapprox-func
! DEFAULT-NOT: -fno-signed-zeros
! DEFAULT-NOT: -mreassociate
! DEFAULT-NOT: -freciprocal-math

! UNSAFE: -fc1
! UNSAFE-NOT: -ffast-math
! UNSAFE-SAME: -ffp-contract=fast
! UNSAFE-NOT: -menable-no-infs
! UNSAFE-NOT: -menable-no-nans
! UNSAFE-SAME: -fapprox-func
! UNSAFE-SAME: -fno-signed-zeros
! UNSAFE-SAME: -mreassociate
! UNSAFE-SAME: -freciprocal-math

! FAST-NOUNSAFE: -fc1
! FAST-NOUNSAFE-NOT: -ffast-math
! FAST-NOUNSAFE-NOT: -ffp-contract
! FAST-NOUNSAFE-SAME: -menable-no-infs
! FAST-NOUNSAFE-SAME: -menable-no-nans
! FAST-NOUNSAFE-NOT: -fapprox-func
! FAST-NOUNSAFE-NOT: -fno-signed-zeros
! FAST-NOUNSAFE-NOT: -mreassociate
! FAST-NOUNSAFE-NOT: -freciprocal-math

! NOUNSAFE-FAST: -fc1
! NOUNSAFE-FAST-SAME: -ffast-math

! CONTRACT-RESTORE: -fc1
! CONTRACT-RESTORE-SAME: -ffp-contract=off
! CONTRACT-RESTORE-NOT: -fapprox-func

! UNSAFE-CONTRACT: warning: overriding '-funsafe-math-optimizations' option with '-ffp-contract=off'
! UNSAFE-CONTRACT: -fc1
! UNSAFE-CONTRACT-SAME: -ffp-contract=off

! CRTFM: {{crtbegin.?\.o}}
! CRTFM-SAME: crtfastmath.o
! CRTFM-SAME: {{crtend.?\.o}}

! NO-CRTFM: {{crtbegin.?\.o}}
! NO-CRTFM-NOT: crtfastmath.o
! NO-CRTFM: {{crtend.?\.o}}
