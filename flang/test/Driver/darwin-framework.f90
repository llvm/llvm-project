! Check that -F and -framework are passed to the Darwin linker, and that -F
! is accepted without a diagnostic when only compiling for Darwin.

! RUN: %flang -### --target=aarch64-apple-darwin -F/tmp/fw -c %S/Inputs/hello.f90 2>&1 \
! RUN:   | FileCheck %s --check-prefix=COMPILE
! RUN: %flang -### --target=aarch64-apple-darwin -F/tmp/fw -framework Accelerate \
! RUN:   %S/Inputs/hello.f90 2>&1 | FileCheck %s --check-prefix=LINK
! RUN: %flang -### --target=aarch64-apple-darwin -F /tmp/fw -framework Accelerate \
! RUN:   %S/Inputs/hello.f90 2>&1 | FileCheck %s --check-prefix=LINK
! RUN: %flang -### --target=x86_64-unknown-linux-gnu -F/tmp/fw -c %S/Inputs/hello.f90 2>&1 \
! RUN:   | FileCheck %s --check-prefix=NOMACHO

! COMPILE-NOT: warning
! COMPILE: "-fc1"
! COMPILE-NOT: -F
! COMPILE-NOT: -framework

! LINK: "-framework" "Accelerate"
! LINK-SAME: "-F/tmp/fw"

! NOMACHO: warning: argument unused during compilation: '-F/tmp/fw'
! NOMACHO: "-fc1"
! NOMACHO-NOT: "-F
