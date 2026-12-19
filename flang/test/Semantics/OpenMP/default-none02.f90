!RUN: %python %S/../test_errors.py %s %flang -fopenmp
! Negative tests for default(none)

! Check that the same error is not displayed for every use of a symbol.
subroutine repeated_error()
  real :: B

  !$omp parallel default(none)
    ! ERROR: The DEFAULT(NONE) clause requires that 'b' must be listed in a data-sharing attribute clause
    B = B + 1.0 + B
  !$omp end parallel

  !$omp parallel default(none)
  !$omp critical
    ! ERROR: The DEFAULT(NONE) clause requires that 'b' must be listed in a data-sharing attribute clause
    B = B + 2.0 + B
    !$omp parallel default(none)
      ! ERROR: The DEFAULT(NONE) clause requires that 'b' must be listed in a data-sharing attribute clause
      B = B + 3.0 + B
    !$omp end parallel
  !$omp end critical
  !$omp end parallel
end subroutine

! A module variable use-associated inside a BLOCK is a distinct entity from
! the same-named host variable listed in the inner SHARED clause. The
! DEFAULT(NONE) check for the module variable must look up the association
! for that entity, not whichever association is bound to the same name in the
! construct's scope. Without the entity-based lookup, the host variable's
! explicit SHARED attribute is mistaken for the module variable's own DSA and
! an extra diagnostic is emitted on the inner directive.
module default_none_block_association
  integer :: i = 1
end module default_none_block_association

subroutine block_use_associated_entity()
  implicit none
  integer :: i
  !$omp parallel default(none)
    ! ERROR: The DEFAULT(NONE) clause requires that 'i' must be listed in a data-sharing attribute clause
    !$omp parallel shared(i)
      i =1
      block
        ! ERROR: The DEFAULT(NONE) clause requires that 'i' must be listed in a data-sharing attribute clause
        use default_none_block_association, only: i
        i = 1
        i = 2
      end block
    !$omp end parallel
  !$omp end parallel
end subroutine block_use_associated_entity
