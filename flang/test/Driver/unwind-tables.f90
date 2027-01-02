! Test that the unwind table options are forwarded to the frontend as
! -funwind-tables=<level>, with the same defaults as in clang.

! Asynchronous unwind tables by default on Linux.
! RUN: %flang -### --target=x86_64-unknown-linux-gnu %s 2>&1 | FileCheck %s --check-prefix=ASYNC
! RUN: %flang -### --target=aarch64-unknown-linux-gnu %s 2>&1 | FileCheck %s --check-prefix=ASYNC
! RUN: %flang -### --target=x86_64-unknown-linux-gnu -fno-asynchronous-unwind-tables %s 2>&1 | FileCheck %s --check-prefix=NONE
! RUN: %flang -### --target=x86_64-unknown-linux-gnu -fno-unwind-tables -fno-asynchronous-unwind-tables %s 2>&1 | FileCheck %s --check-prefix=NONE
! RUN: %flang -### --target=x86_64-unknown-linux-gnu -fno-asynchronous-unwind-tables -funwind-tables %s 2>&1 | FileCheck %s --check-prefix=SYNC
! RUN: %flang -### --target=x86_64-unknown-linux-gnu -fno-asynchronous-unwind-tables -fasynchronous-unwind-tables %s 2>&1 | FileCheck %s --check-prefix=ASYNC

! -fno-unwind-tables does not disable asynchronous unwind tables, as in clang.
! RUN: %flang -### --target=x86_64-unknown-linux-gnu -fno-unwind-tables %s 2>&1 | FileCheck %s --check-prefix=ASYNC
! RUN: %flang -### --target=x86_64-unknown-linux-gnu -fasynchronous-unwind-tables -funwind-tables %s 2>&1 | FileCheck %s --check-prefix=ASYNC

! No unwind tables by default on bare metal and AIX.
! RUN: %flang -### --target=aarch64-none-elf %s 2>&1 | FileCheck %s --check-prefix=NONE
! RUN: %flang -### --target=aarch64-none-elf -funwind-tables %s 2>&1 | FileCheck %s --check-prefix=SYNC
! RUN: %flang -### --target=aarch64-none-elf -fasynchronous-unwind-tables %s 2>&1 | FileCheck %s --check-prefix=ASYNC
! RUN: %flang -### --target=powerpc64-ibm-aix %s 2>&1 | FileCheck %s --check-prefix=NONE
! RUN: %flang -### --target=powerpc64-ibm-aix -funwind-tables %s 2>&1 | FileCheck %s --check-prefix=SYNC

! No flag is reported as unused, even one that does not decide the level.
! ASYNC-NOT: warning:
! ASYNC: "-fc1"{{.*}} "-funwind-tables=2"
! SYNC-NOT: warning:
! SYNC: "-fc1"{{.*}} "-funwind-tables=1"
! NONE-NOT: warning:
! NONE: "-fc1"
! NONE-NOT: "-funwind-tables
