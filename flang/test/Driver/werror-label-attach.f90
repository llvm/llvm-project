! A warning promoted by -Werror keeps its "because:" attachment, and only the
! first line is relabeled "error:".

! RUN: not %flang_fc1 -fsyntax-only -pedantic -Werror %s 2>&1 | FileCheck %s --implicit-check-not=warning:
! CHECK: error: Semantic errors in
! CHECK: error: If the procedure's interface were explicit, this reference would be in error [-Werror,-W{{[a-z-]+}}]
! CHECK-NEXT: {{.+}}
! CHECK-NEXT: {{.+}}
! CHECK: because: Actual argument function associated with procedure dummy argument 'f=' is not compatible

character(6) function badExplicitLength(x)
  character(5), intent(in) :: x
  badExplicitLength = x
end function

subroutine subr3(f)
  character(5) f
  print *, f('abcde')
end subroutine

program main
  external badExplicitLength
  character(6) :: badExplicitLength
  call subr3(badExplicitLength)
end program
