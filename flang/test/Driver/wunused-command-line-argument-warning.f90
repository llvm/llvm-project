! Check the working of -W[no-]unused-command-line-argument

! RUN: %flang -c -o /dev/null %s -L. 2>&1 | FileCheck %s --check-prefix=WARN
! RUN: %flang -Wno-unused-command-line-argument -c -o /dev/null %s -L. 2>&1 | FileCheck %s --check-prefix=NOWARN --allow-empty
! RUN: %flang -Wunused-command-line-argument -c -o /dev/null %s -L. 2>&1 | FileCheck %s --check-prefix=WARN
! RUN: %flang -Wunused-command-line-argument -Wno-unused-command-line-argument -c -o /dev/null %s -L. 2>&1 | FileCheck %s --check-prefix=NOWARN --allow-empty
! RUN: %flang -Wno-unused-command-line-argument -Wunused-command-line-argument -c -o /dev/null %s -L. 2>&1 | FileCheck %s --check-prefix=WARN

! WARN: warning: argument unused during compilation: '-L.' [-Wunused-command-line-argument]
! NOWARN-NOT: argument unused during compilation
