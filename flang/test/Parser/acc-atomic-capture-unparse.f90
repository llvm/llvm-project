! RUN: %flang_fc1 -fopenacc -fdebug-unparse %s | FileCheck %s

! Check that unparsing the OpenACC atomic constructs keeps the directive
! keywords and the clause list so the output can be parsed again.

subroutine s(a, b, n, c)
  integer, intent(in) :: n
  real :: a(n), b(n)
  logical :: c
  integer :: i
  !$acc parallel loop
  do i = 1, n
    !$acc atomic capture
    b(i) = a(i)
    a(i) = a(i) + 1.0
    !$acc end atomic

    !$acc atomic capture if(c)
    b(i) = a(i)
    a(i) = a(i) + 1.0
    !$acc end atomic

    !$acc atomic read
    b(i) = a(i)

    !$acc atomic read if(c)
    b(i) = a(i)

    !$acc atomic write
    a(i) = b(i)

    !$acc atomic write if(c)
    a(i) = b(i)

    !$acc atomic update
    a(i) = a(i) + 1.0

    !$acc atomic update if(c)
    a(i) = a(i) + 1.0

    !$acc atomic if(c)
    a(i) = a(i) + 1.0
  end do
end subroutine

! CHECK: !$ACC PARALLEL LOOP
! CHECK: !$ACC ATOMIC CAPTURE{{$}}
! CHECK: !$ACC END ATOMIC
! CHECK: !$ACC ATOMIC CAPTURE IF(c){{$}}
! CHECK: !$ACC END ATOMIC
! CHECK: !$ACC ATOMIC READ{{$}}
! CHECK: !$ACC ATOMIC READ IF(c){{$}}
! CHECK: !$ACC ATOMIC WRITE{{$}}
! CHECK: !$ACC ATOMIC WRITE IF(c){{$}}
! CHECK: !$ACC ATOMIC UPDATE{{$}}
! CHECK: !$ACC ATOMIC UPDATE IF(c){{$}}
! CHECK: !$ACC ATOMIC UPDATE IF(c){{$}}
