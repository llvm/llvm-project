! Check driver handling of -f[no-]align-commons. Members of a COMMON block are
! padded by default. The options are forwarded to the frontend in the order
! they are given, and nothing is forwarded when neither is given.

! RUN: %flang -### -fsyntax-only %s 2>&1 | FileCheck --check-prefix=DEFAULT %s
! RUN: %flang -### -fsyntax-only -falign-commons %s 2>&1 | FileCheck --check-prefix=ALIGN %s
! RUN: %flang -### -fsyntax-only -fno-align-commons %s 2>&1 | FileCheck --check-prefix=NOALIGN %s
! RUN: %flang -### -fsyntax-only -fno-align-commons -falign-commons %s 2>&1 | FileCheck --check-prefix=BOTH %s

! DEFAULT: "-fc1"
! DEFAULT-NOT: "-f{{(no-)?}}align-commons"
! ALIGN: "-fc1"
! ALIGN-SAME: "-falign-commons"
! NOALIGN: "-fc1"
! NOALIGN-SAME: "-fno-align-commons"
! BOTH: "-fc1"
! BOTH-SAME: "-fno-align-commons" "-falign-commons"

end program
