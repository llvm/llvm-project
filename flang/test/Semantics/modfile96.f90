! RUN: rm -rf %t && split-file %s %t && mkdir %t/a %t/b %t/c
! RUN: %flang_fc1 -fsyntax-only -J%t/a %t/a.f90
! RUN: %flang_fc1 -fsyntax-only -J%t/b %t/b.f90
! RUN: %flang_fc1 -fsyntax-only -I%t/b -J%t/b %t/needs-b.f90
! RUN: not %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/a -I%t/b -J%t/c %t/user1.f90 2>&1 | FileCheck --check-prefix=USER1 %s
! RUN: not %flang_fc1 -fsyntax-only -I%t/a -I%t/b -J%t/c %t/user2.f90 2>&1 | FileCheck --check-prefix=USER2 %s
! RUN: not %flang_fc1 -fsyntax-only -Wno-homonymous-module -I%t/a -I%t/b -J%t/c %t/user2.f90 2>&1 | FileCheck --check-prefix=QUIET %s
! RUN: %flang_fc1 -fsyntax-only -I%t/b -J%t/b %t/exports-b.f90
! RUN: not %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/a -I%t/b -J%t/c %t/user3.f90 2>&1 | FileCheck --check-prefix=USER3 %s
! RUN: %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/a -I%t/b -J%t/c %t/user4.f90 2>&1 | FileCheck --allow-empty --check-prefix=USER4 %s
! RUN: not %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/b -J%t/c %t/user1.f90 2>&1 | FileCheck --check-prefix=ONLYB %s
! RUN: not %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/a -I%t/b -J%t/c %t/user5.f90 2>&1 | FileCheck --check-prefix=USER5 %s
! RUN: mkdir %t/stale && %flang_fc1 -fsyntax-only -J%t/stale %t/stale.f90
! RUN: %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/stale -I%t/b -J%t/c %t/user6.f90 2>&1 | FileCheck --check-prefix=USER6 %s
! RUN: %flang_fc1 -fsyntax-only -I%t/stale -I%t/b -J%t/c %t/user6.f90 2>&1 | FileCheck --allow-empty --check-prefix=DEFAULT6 %s
! RUN: not %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/a -I%t/b -J%t/c %t/user7.f90 2>&1 | FileCheck --check-prefix=USER7 %s
! RUN: not %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/a -I%t/b -J%t/c %t/user8.f90 2>&1 | FileCheck --check-prefix=USER8 %s
! RUN: %flang_fc1 -fsyntax-only -I%t/a -J%t/a %t/exports-a.f90
! RUN: %flang_fc1 -fsyntax-only -I%t/a -I%t/b -J%t/c %t/user9.f90 2>&1 | FileCheck --check-prefix=USER9 %s
! RUN: %flang_fc1 -fsyntax-only -I%t/b -I%t/a -J%t/c %t/user9.f90 2>&1 | FileCheck --check-prefix=USER9 %s
! RUN: %flang_fc1 -fsyntax-only -Wno-homonymous-module -I%t/a -I%t/b -J%t/c %t/user9.f90 2>&1 | FileCheck --allow-empty --check-prefix=NOINUSE %s
! RUN: %flang_fc1 -fsyntax-only -Wno-homonymous-module -Whomonymous-module-search-order -I%t/a -I%t/b -J%t/c %t/user9.f90 2>&1 | FileCheck --check-prefix=MIXED %s
! RUN: not %flang_fc1 -fsyntax-only -I%t/a -I%t/b -J%t/c %t/user10.f90 2>&1 | FileCheck --check-prefix=USER10 %s
! RUN: not %flang_fc1 -fsyntax-only -pedantic -I%t/a -I%t/b -J%t/c %t/user1.f90 2>&1 | FileCheck --check-prefix=PEDANTIC %s
! RUN: mkdir %t/fake && %flang_fc1 -fsyntax-only -J%t/fake %t/fake-iso.f90
! RUN: %flang_fc1 -fsyntax-only -J%t/c %t/needs-iso.f90
! RUN: %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/fake -J%t/c %t/user11.f90 2>&1 | FileCheck --allow-empty --check-prefix=USER11 %s
! RUN: not %flang_fc1 -fsyntax-only -I%t/a -I%t/b -J%t/c %t/user12.f90 2>&1 | FileCheck --check-prefix=USER12 %s
! RUN: not %flang_fc1 -fsyntax-only -I%t/a -I%t/b -J%t/c %t/user13.f90 2>&1 | FileCheck --check-prefix=USER13 %s
! RUN: not %flang_fc1 -fsyntax-only -Whomonymous-module-search-order -I%t/a -I%t/b -J%t/c %t/user14.f90 2>&1 | FileCheck --check-prefix=USER14 %s
! RUN: mkdir %t/vendor && cp %t/b/modfile90.mod %t/vendor
! RUN: %flang_fc1 -fsyntax-only -fintrinsic-modules-path %t/vendor -I%t/a -I%t/b -J%t/c %t/user15.f90 2>&1 | FileCheck --check-prefix=USER15 %s
! RUN: mkdir %t/nest && %flang_fc1 -fsyntax-only -J%t/nest %t/nest-root.f90
! RUN: %flang_fc1 -fsyntax-only -I%t/nest -I%t/a -J%t/nest %t/nest-p.f90
! RUN: %flang_fc1 -fsyntax-only -I%t/nest -I%t/a -J%t/nest %t/nest-q.f90
! RUN: %flang_fc1 -fsyntax-only -I%t/nest -I%t/a -I%t/b -J%t/c %t/user16.f90 2>&1 | FileCheck --check-prefix=USER16 %s
! RUN: %flang_fc1 -fsyntax-only -cpp -I%t/a -I%t/b -J%t/c %t/user17.F90 2>&1 | FileCheck --check-prefix=USER17 %s
! RUN: mkdir %t/imp && %flang_fc1 -fsyntax-only -I%t/a -J%t/imp %t/implicit.f90
! RUN: bbc -I %t/imp -I %t/a -I %t/b -module %t/c -implicit-use-module modfile90imp %t/user18.f90 -o /dev/null 2>&1 | FileCheck --check-prefix=USER18 %s
! RUN: not %flang_fc1 -fsyntax-only -Werror -I%t/a -I%t/b -J%t/c %t/user9.f90 2>&1 | FileCheck --check-prefix=USER9 %s
! RUN: %flang_fc1 -fsyntax-only -Werror -Wno-homonymous-module -I%t/a -I%t/b -J%t/c %t/user9.f90 2>&1 | FileCheck --allow-empty --check-prefix=NOINUSE %s
! RUN: %flang_fc1 -fsyntax-only -pedantic -I%t/a -I%t/b -J%t/c %t/user9.f90 2>&1 | FileCheck --check-prefix=USER9 %s

! Two distinct modules named "modfile90" exist in directories a and b; only
! a's has "x".  Modules "modfile90needsb" (in a contained subprogram) and
! "modfile90exportsb" (at module scope) depend on b's.  A USE of "modfile90"
! in the program being compiled resolves to b's version because of that
! dependence, even though a's version appears earlier in the search path
! (user1, user3) or has already been read (user2).  Warn so that the
! subsequent errors can be understood.  No warning is emitted for the USE
! within a module file (user4) or when there is no other module with the
! same name (ONLYB).  An earlier module file in the search path is reported
! once per module, so repeated USEs warn about it once (user5).  A stale
! copy of b's module that appears earlier in the search path is also
! reported, but the program compiles (user6).  The search path cases are
! reported only with -Whomonymous-module-search-order; by default only a
! module already in use is (DEFAULT6).  The same holds when the module was
! already read for a module file (user7).  A module defined in the source
! being compiled was not selected by a checksum and is not reported (user8).
! When both modules have already been read for module files, the one not
! used is reported; here x comes from a's module through modfile90exportsa
! (user9).  The two warnings are controlled independently (NOINUSE, MIXED),
! also with -Werror; -pedantic enables both (PEDANTIC), and when both apply,
! only the module already in use is reported (user9).  A module that comes
! into use after an earlier USE was checked is still reported, at each USE
! (user10), as is an older module in the chain of already-read modules
! (user12), the parent module of a SUBMODULE statement (user13, user14), and
! a USE whose module name comes from a macro or is continued (user17).  The
! note is at the statement in the source being compiled that brought the
! other module in, also when that was through the module file of a parent
! submodule (user16); for a module used implicitly, it is in the module file
! (user18).  The module file that was read is reported, not a byte-identical
! copy of it read as an intrinsic module (user15).  A USE resolved this way
! to an intrinsic module is not diagnosed (user11), although here the
! nonintrinsic iso_fortran_env should be accessed (F2023 14.2.2 p3).

!--- a.f90
module modfile90
  integer, parameter :: n = 1
  integer :: x
end module

!--- b.f90
module modfile90
  integer, parameter :: n = 1
end module

!--- needs-b.f90
module modfile90needsb
contains
  subroutine s
    use modfile90
  end subroutine
end module

!--- exports-b.f90
module modfile90exportsb
  use modfile90
end module

!--- user1.f90
subroutine user1
  use modfile90needsb
  use modfile90
  implicit none
  x = 1
end subroutine

!--- user2.f90
module user2
  use modfile90, only: n
  use modfile90needsb
contains
  subroutine t
    use modfile90, only: x
  end subroutine
end module

!--- user3.f90
subroutine user3
  use modfile90exportsb
  use modfile90
  implicit none
  x = n
end subroutine

!--- user4.f90
subroutine user4
  use modfile90exportsb
  implicit none
  integer :: k
  k = n
end subroutine

!--- user5.f90
subroutine user5a
  use modfile90needsb
  use modfile90
  implicit none
  x = 1
end subroutine
subroutine user5b
  use modfile90needsb
  use modfile90
  implicit none
  x = 2
end subroutine

!--- stale.f90
module modfile90
  integer, parameter :: n = 2
end module

!--- user6.f90
subroutine user6
  use modfile90needsb
  use modfile90
  implicit none
  integer :: k
  k = n
end subroutine

!--- user7.f90
subroutine user7a
  use modfile90exportsb
  use modfile90
  implicit none
  x = 1
end subroutine
subroutine user7b
  use modfile90exportsb
  use modfile90
  implicit none
  x = 2
end subroutine

!--- user8.f90
module modfile90
  integer, parameter :: n = 3
end module
subroutine user8
  use modfile90needsb
  use modfile90
  implicit none
  x = n
end subroutine

!--- exports-a.f90
module modfile90exportsa
  use modfile90
end module

!--- user9.f90
subroutine user9
  use modfile90exportsa
  use modfile90exportsb
  use modfile90
  implicit none
  x = n
end subroutine

!--- user10.f90
subroutine user10a
  use modfile90needsb
  use modfile90
end subroutine
subroutine user10b
  use modfile90exportsa
end subroutine
subroutine user10c
  use modfile90exportsb
  use modfile90
  implicit none
  x = n
end subroutine
subroutine user10d
  use modfile90exportsb
  use modfile90
  implicit none
  x = n
end subroutine

!--- user12.f90
subroutine user12a
  use modfile90exportsb
  use modfile90exportsa
end subroutine
subroutine user12b
  use modfile90needsb
  use modfile90
  implicit none
  x = n
end subroutine

!--- user13.f90
subroutine user13
  use modfile90exportsa
  use modfile90needsb
end subroutine
submodule (modfile90) user13sm
contains
  subroutine u
    implicit none
    x = n
  end subroutine
end submodule

!--- user14.f90
subroutine user14a
  use modfile90needsb
end subroutine
submodule (modfile90) user14sm
contains
  subroutine u
    implicit none
    x = n
  end subroutine
end submodule
subroutine user14b
  use modfile90needsb
  use modfile90
end subroutine

!--- user15.f90
subroutine user15a
  use, intrinsic :: modfile90, only: n
end subroutine
subroutine user15b
  use modfile90exportsa
  use modfile90exportsb
  use modfile90
end subroutine

!--- nest-root.f90
module modfile90root
end module

!--- nest-p.f90
submodule (modfile90root) modfile90p
  use modfile90exportsa
end submodule

!--- nest-q.f90
submodule (modfile90root:modfile90p) modfile90q
end submodule

!--- user16.f90
submodule (modfile90root:modfile90q) user16sm
end submodule
subroutine user16
  use modfile90exportsb
  use modfile90
end subroutine

!--- user17.F90
#define MOD modfile90
subroutine user17a
  use modfile90exportsa
  use modfile90exportsb
  use MOD
end subroutine
subroutine user17b
  use modfile90exportsb
  use modfile&
  &90
end subroutine

!--- implicit.f90
module modfile90imp
  use modfile90, only: n
  private
  integer, public :: y
end module

!--- user18.f90
subroutine user18a
  use modfile90needsb
end subroutine
subroutine user18b
  use modfile90exportsb
  use modfile90
end subroutine

!--- fake-iso.f90
module iso_fortran_env
  integer :: not_intrinsic
end module

!--- needs-iso.f90
module modfile90needsiso
  use, intrinsic :: iso_fortran_env, only: int32
end module

!--- user11.f90
subroutine user11
  use modfile90needsiso
  use iso_fortran_env
end subroutine

!USER1: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90needsb' requires its checksum, but a different module file for 'modfile90' appears earlier in the module search path in '{{.*}}a{{/|\\}}modfile90.mod' [-Whomonymous-module-search-order]
!USER1: error: No explicit type declared for 'x'

!USER2: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90needsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER2: user2.f90:2:7: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use
!USER2: error: 'x' not found in module 'modfile90'

!QUIET-NOT: warning:
!QUIET: error: 'x' not found in module 'modfile90'

!USER3: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module file for 'modfile90' appears earlier in the module search path in '{{.*}}a{{/|\\}}modfile90.mod' [-Whomonymous-module-search-order]
!USER3: error: No explicit type declared for 'x'

!USER4-NOT: warning:
!USER4-NOT: error:

!ONLYB-NOT: warning:
!ONLYB: error: No explicit type declared for 'x'

!USER5: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90needsb' requires its checksum, but a different module file for 'modfile90' appears earlier in the module search path in '{{.*}}a{{/|\\}}modfile90.mod' [-Whomonymous-module-search-order]
!USER5-NOT: warning:
!USER5: error: No explicit type declared for 'x'
!USER5-NOT: warning:
!USER5: error: No explicit type declared for 'x'
!USER5-NOT: warning:

!USER6: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90needsb' requires its checksum, but a different module file for 'modfile90' appears earlier in the module search path in '{{.*}}stale{{/|\\}}modfile90.mod' [-Whomonymous-module-search-order]
!USER6-NOT: error:

!USER7: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module file for 'modfile90' appears earlier in the module search path in '{{.*}}a{{/|\\}}modfile90.mod' [-Whomonymous-module-search-order]
!USER7-NOT: warning:
!USER7: error: No explicit type declared for 'x'
!USER7-NOT: warning:
!USER7: error: No explicit type declared for 'x'
!USER7-NOT: warning:

!USER8-NOT: warning:
!USER8: error: No explicit type declared for 'x'

!USER9-NOT: appears earlier
!USER9: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER9: user9.f90:2:7: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90exportsa'
!USER9-NOT: appears earlier
!USER9-NOT: error:

!DEFAULT6-NOT: warning:
!DEFAULT6-NOT: error:

!NOINUSE-NOT: warning:

!MIXED: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module file for 'modfile90' appears earlier in the module search path in '{{.*}}a{{/|\\}}modfile90.mod' [-Whomonymous-module-search-order]
!MIXED-NOT: already in use

!USER10-NOT: warning:
!USER10: user10.f90:10:7: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER10: user10.f90:6:7: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90exportsa'
!USER10: error: No explicit type declared for 'x'
!USER10: user10.f90:16:7: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER10: user10.f90:6:7: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90exportsa'
!USER10: error: No explicit type declared for 'x'

!PEDANTIC: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90needsb' requires its checksum, but a different module file for 'modfile90' appears earlier in the module search path in '{{.*}}a{{/|\\}}modfile90.mod' [-Whomonymous-module-search-order]
!PEDANTIC: error: No explicit type declared for 'x'

!USER11-NOT: warning:

!USER12: user12.f90:7:7: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90needsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER12: user12.f90:3:7: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90exportsa'
!USER12: error: No explicit type declared for 'x'

!USER13: user13.f90:5:12: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90needsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER13: user13.f90:2:7: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90exportsa'
!USER13: error: No explicit type declared for 'x'

!USER14: user14.f90:4:12: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90needsb' requires its checksum, but a different module file for 'modfile90' appears earlier in the module search path in '{{.*}}a{{/|\\}}modfile90.mod' [-Whomonymous-module-search-order]
!USER14-NOT: warning:
!USER14: error: No explicit type declared for 'x'
!USER14-NOT: warning:

!USER15: user15.f90:7:7: warning: Module 'modfile90' from '{{.*}}{{/|\\}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER15: user15.f90:5:7: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90exportsa'

!USER16: user16.f90:5:7: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER16: user16.f90:1:26: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90exportsa'

!USER17: user17.F90:9:7: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER17: user17.F90:3:7: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90exportsa'
!USER17: user17.F90:5:7: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER17: user17.F90:3:7: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90exportsa'

!USER18: user18.f90:6:7: warning: Module 'modfile90' from '{{.*}}b{{/|\\}}modfile90.mod' is used because the module file for 'modfile90exportsb' requires its checksum, but a different module 'modfile90' is already in use; a program must not have two modules with the same name [-Whomonymous-module]
!USER18: modfile90imp.mod:{{.*}}: Module 'modfile90' from '{{.*}}a{{/|\\}}modfile90.mod' already in use through the module file for 'modfile90imp'
