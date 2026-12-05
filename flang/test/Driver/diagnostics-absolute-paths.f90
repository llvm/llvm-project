! Test the behavior of -fdiagnostics-absolute-paths: when enabled, flang prints
! absolute paths in its diagnostics instead of the (relative) path it was
! invoked with.

! UNSUPPORTED: system-windows

! RUN: rm -rf %t && split-file %s %t
! RUN: cd %t && not %flang_fc1 -fsyntax-only -Iinc main.f90 2>&1 \
! RUN:   | FileCheck %s --check-prefix=RELATIVE
! RUN: cd %t && not %flang_fc1 -fsyntax-only -Iinc -fdiagnostics-absolute-paths \
! RUN:     main.f90 2>&1 | FileCheck %s --check-prefix=ABSOLUTE
! RUN: cd %t/inc && not %flang_fc1 -fsyntax-only -I. -fdiagnostics-absolute-paths \
! RUN:     ../inc/../main.f90 2>&1 | FileCheck %s --check-prefix=DOTS

! RELATIVE: {{^}}inc/inc.h:1:3: error: No explicit type declared for 'y'
! RELATIVE: {{^}}main.f90:3:1: error: included here

! ABSOLUTE: {{^}}/{{.*}}/inc/inc.h:1:3: error: No explicit type declared for 'y'
! ABSOLUTE: {{^}}/{{.*}}/main.f90:3:1: error: included here

! DOTS: {{^}}/{{.*}}/inc/inc.h:1:3: error: No explicit type declared for 'y'
! DOTS: {{^}}/{{.*}}{{[^.]}}/main.f90:3:1: error: included here

!--- main.f90
program test
  implicit none
  include 'inc.h'
end program

!--- inc/inc.h
  y = 1

! Test that flang forwards -fdiagnostics-absolute-paths to flang -fc1 as
! expected.

! RUN: %flang -### -fdiagnostics-absolute-paths %s  2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-AP
! CHECK-AP: "-fc1"{{.*}} "-fdiagnostics-absolute-paths"

! RUN: %flang -### %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-NO-AP
! CHECK-NO-AP-NOT: "-fc1"{{.*}} "-fdiagnostics-absolute-paths"
