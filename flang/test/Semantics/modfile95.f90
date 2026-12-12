! Verify that the module file of a module that omits, in a structure
! constructor, a component whose type has default initialization holds a
! constructor that can be read back with the same values.

! RUN: rm -rf %t && split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -J%t %t/def.f90
! RUN: FileCheck --input-file=%t/mf95.mod %s
! RUN: %flang_fc1 -fdebug-dump-symbols -J%t %t/use.f90 | FileCheck --check-prefix=USE %s

! CHECK: type(outer),parameter::c=outer(comp=inner(x=1_4),comps=[inner::inner(x=1_4),inner(x=1_4)])
! CHECK: type(outer)::h=outer(comp=inner(x=1_4),comps=[inner::inner(x=1_4),inner(x=1_4)])

! USE: x1, PARAMETER {{.*}} init:1_4
! USE: x2, PARAMETER {{.*}} init:2_4

!--- def.f90
module mf95
  type inner
    integer :: x = 1
  end type
  type outer
    type(inner) :: comp
    type(inner) :: comps(2)
  end type
  type(outer), parameter :: c = outer()
  type holder
    type(outer) :: h = outer()
  end type
end module

!--- use.f90
subroutine s
  use mf95
  integer, parameter :: x1 = c%comp%x
  integer, parameter :: x2 = sum(c%comps%x)
  type(holder) :: v
end subroutine

! RUN: rm -rf %t && split-file %s %t && mkdir %t/hermetic %t/use
! RUN: %flang_fc1 -fsyntax-only -J%t %t/m1.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/m2.f90
! RUN: FileCheck --check-prefix=M2 --input-file=%t/modfile95_m2.mod %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/client.f90
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -J%t/hermetic %t/m1.f90
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -J%t/hermetic %t/m2.f90
! RUN: cp %t/hermetic/modfile95_m2.mod %t/use
! RUN: %flang_fc1 -fsyntax-only -J%t/use %t/client.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/p2.f90
! RUN: FileCheck --check-prefix=P2 --input-file=%t/modfile95_p2.mod %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/pclient.f90

! Check that a RECORD of a USE-associated STRUCTURE survives module file
! write and read, including through a module that re-exports it.

! M2: {{^}}use modfile95_m1{{$}}
! M2: record/s/::v
! M2-NOT: structure /s/

! A USE-associated STRUCTURE that is PRIVATE gets no plain USE, so its
! definition must be written for the module file to be readable.
! P2: structure /s/
! P2: record/s/::y

!--- m1.f90
module modfile95_m1
  structure /s/
    integer :: i /88/
  end structure
end module
!--- m2.f90
module modfile95_m2
  use modfile95_m1
  record /s/ v
end module
!--- client.f90
program client
  use modfile95_m2
  record /s/ local ! /s/ reaches the client through m2's re-export
  print *, local%i, v%i
end program
!--- p2.f90
module modfile95_p2
  use modfile95_m1
  private
  record /s/, public :: y
end module
!--- pclient.f90
program pclient
  use modfile95_p2
  print *, y%i
end program
