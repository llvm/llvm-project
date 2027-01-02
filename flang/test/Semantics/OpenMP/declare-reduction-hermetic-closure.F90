!RUN: rm -rf %t && mkdir -p %t
!RUN: %flang_fc1 -fopenmp -fsyntax-only -fhermetic-module-files -J%t -DSTEP=1 %s
!
! A hermetic module file embeds the modules it depends on, so deleting those
! modules' own .mod files must not matter.  Remove them both and check each
! re-exporting module in turn.
!RUN: rm -f %t/drhc_red.mod %t/drhc_plain.mod
!
! Control: re-exporting an ordinary entity still works.
!RUN: %flang_fc1 -fopenmp -fsyntax-only -J%t -DSTEP=2 %s
!
! Test: re-exporting a DECLARE REDUCTION. The "drhc_red" module should be
! embedded in in "drhc_usered", and this should compile without errors.
!RUN: %flang_fc1 -fopenmp -fsyntax-only -J%t -DSTEP=3 %s
!
! The module names are deliberately unusual: flang searches the current
! directory for module files, and lit runs with the test's build directory as
! the working directory, so a common name is shadowed by the .mod another test
! in this directory leaves behind.

#if STEP == 1

module drhc_plain
  integer :: ordinary = 1
end module

module drhc_red
  !$omp declare reduction(drhc_add : integer : omp_out = omp_out + omp_in)
end module

! Re-export each of the two through a hermetic module file.
module drhc_useplain
  use drhc_plain
end module

module drhc_usered
  use drhc_red
end module

#elif STEP == 2

! Control: drhc_plain was embedded into drhc_useplain.mod, so this compiles
! even though drhc_plain.mod is gone.
subroutine use_plain
  use drhc_useplain
  implicit none
  print *, ordinary
end subroutine

#elif STEP == 3

! Test: drhc_red should be embedded into drhc_usered.mod, so this should
! compile even though drhc_red.mod is gone.
subroutine use_red
  use drhc_usered
  integer :: i, r
  r = 0
  !$omp parallel do reduction(drhc_add:r)
  do i = 1, 2
    r = r + i
  end do
end subroutine

#endif
