! A variable that appears only in the depend clause of a target construct is
! not referenced in the region, so defaultmap(present) does not require it to
! be present on the device.
! REQUIRES: flang, amdgpu
! RUN: %libomptarget-compile-fortran-run-and-check-generic

program main
    implicit none
    integer :: a(8), q(4)
    a = 0
    q = 0

    !$omp target enter data map(to: a)

    !$omp target depend(inout: q) defaultmap(present: aggregate)
    a(1) = a(1) + 1
    !$omp end target

    !$omp target exit data map(from: a)

    print *, a(1)
end program

! CHECK: 1
