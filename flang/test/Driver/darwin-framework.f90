! Check that -F and -framework are passed to the Darwin linker, and that -F
! is accepted without a diagnostic when only compiling.

! RUN: %flang -### --target=aarch64-apple-darwin -F/tmp/fw -framework Accelerate \
! RUN:   %S/Inputs/hello.f90 2>&1 | FileCheck %s --check-prefix=LINK
! RUN: %flang -### --target=aarch64-apple-darwin -F/tmp/fw -c %S/Inputs/hello.f90 2>&1 \
! RUN:   | FileCheck %s --check-prefix=COMPILE --implicit-check-not=warning: \
! RUN:     --implicit-check-not=error:

! LINK-NOT: error:
! LINK-LABEL: "-fc1"
! LINK-NOT: "-F
! LINK: "{{.*}}ld{{(\.exe)?}}"
! LINK-SAME: "-framework" "Accelerate"
! LINK-SAME: "-F/tmp/fw"

! COMPILE: "-fc1"
! COMPILE-NOT: "-F
