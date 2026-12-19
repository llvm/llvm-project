! The depend clause on 'target enter data', 'target update' and 'target exit
! data' orders them with the other tasks that name the same variable.
! REQUIRES: flang, amdgpu
! RUN: %libomptarget-compile-fortran-run-and-check-generic

program main
    implicit none
    integer, parameter :: n = 1024
    integer :: a(n), d, i, r, errors
    errors = 0

    !$omp parallel num_threads(4)
    !$omp single
    do r = 1, 20
        a = 0
        ! A host task that takes a while to fill 'a'.
        !$omp task depend(out: d) shared(a)
        call fill(a, n, r)
        !$omp end task

        ! Must wait for the host task: the device gets the filled array.
        !$omp target enter data map(to: a) depend(inout: d)

        !$omp target nowait depend(inout: d) map(alloc: a)
        do i = 1, n
            a(i) = a(i) + i
        end do
        !$omp end target

        ! Must wait for the kernel: the host gets its result.
        !$omp target update from(a) depend(inout: d)
        errors = errors + count(a /= [(r + i, i = 1, n)])

        !$omp target exit data map(delete: a) nowait depend(inout: d)
        !$omp taskwait
    end do
    !$omp end single
    !$omp end parallel

    print *, "errors:", errors
contains
    subroutine fill(a, n, r)
        integer :: n, a(n), r, i, k
        real :: x
        x = 0
        do k = 1, 200000
            x = x + sqrt(real(k))
        end do
        do i = 1, n
            a(i) = r + int(x - x)
        end do
    end subroutine
end program

! CHECK: errors: 0
