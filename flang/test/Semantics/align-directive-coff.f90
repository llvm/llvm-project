! REQUIRES: x86-registered-target
! RUN: %python %S/test_errors.py %s %flang_fc1 -triple x86_64-pc-windows-msvc
! RUN: %flang_fc1 -fsyntax-only -triple x86_64-unknown-linux-gnu %s 2>&1 | FileCheck %s --check-prefix=ELF
! A COFF object file cannot express a section alignment above 8192 bytes, so
! a larger !DIR$ ALIGN alignment is an error on a COFF target, for any
! variable that the directive applies to: optimization can move a stack
! variable into a section. Other object formats accept it.

! ELF-NOT: error:
! ELF: warning: !DIR$ ALIGN is ignored for 'dummy' because it is a dummy argument
! ELF-NOT: error:
! ELF: warning: !DIR$ ALIGN is not yet implemented for ALLOCATABLE or POINTER 'alloc' and was ignored
! ELF-NOT: error:
! ELF: warning: !DIR$ ALIGN is ignored for 'in_common' because it is in COMMON or EQUIVALENCE storage
! ELF-NOT: error:

module coff_module
  !dir$ align(8192) :: ok
  real :: ok(100)
  !ERROR: !DIR$ ALIGN(16384) on 'bad' exceeds the largest alignment a COFF object file can express (8192)
  !dir$ align(16384) :: bad
  real :: bad(100)
  !ERROR: !DIR$ ALIGN(32768) on 'worse' exceeds the largest alignment a COFF object file can express (8192)
  !dir$ align(32768) :: worse
  real :: worse(100)
  ! The largest value that the directive takes: other object formats accept
  ! it.
  !ERROR: !DIR$ ALIGN(268435456) on 'largest' exceeds the largest alignment a COFF object file can express (8192)
  !dir$ align(268435456) :: largest
  real :: largest
end module

subroutine coff_saved()
  !ERROR: !DIR$ ALIGN(16384) on 'kept' exceeds the largest alignment a COFF object file can express (8192)
  !dir$ align(16384) :: kept
  real, save :: kept(100)
  call use_real(kept)
end subroutine

subroutine coff_stack()
  !dir$ align(8192) :: fits
  real :: fits(100)
  !ERROR: !DIR$ ALIGN(16384) on 'on_stack' exceeds the largest alignment a COFF object file can express (8192)
  !dir$ align(16384) :: on_stack
  real :: on_stack(100)
  ! One error for a name, however many directives name it.
  !dir$ align(16384) :: on_stack
  call use_real(fits)
  call use_real(on_stack)
end subroutine

! A directive that is ignored for another reason is not checked.
subroutine coff_ignored(dummy)
  !WARNING: !DIR$ ALIGN is ignored for 'dummy' because it is a dummy argument [-Wignored-directive]
  !dir$ align(16384) :: dummy
  real :: dummy(100)
  !WARNING: !DIR$ ALIGN is not yet implemented for ALLOCATABLE or POINTER 'alloc' and was ignored [-Wignored-directive]
  !dir$ align(16384) :: alloc
  real, allocatable :: alloc(:)
  !WARNING: !DIR$ ALIGN is ignored for 'in_common' because it is in COMMON or EQUIVALENCE storage [-Wignored-directive]
  !dir$ align(16384) :: in_common
  real :: in_common(100)
  common /coff_blk/ in_common
end subroutine
