! REQUIRES: flang
! REQUIRES: gpu, amdgpu

! RUN: %libomptarget-compile-fortran-generic -O3  -fopenmp-assume-threads-oversubscription -fopenmp-assume-teams-oversubscription
! RUN: env LIBOMPTARGET_INFO=16 OMP_NUM_TEAMS=16 OMP_TEAMS_THREAD_LIMIT=16 %libomptarget-run-generic 2>&1 | %fcheck-generic
! RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=LOWTRIP
! RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=DEFAULT
! RUN: %libomptarget-compile-fortran-generic -O3 -fopenmp-target-fast -cpp -DNO_NESTED_PARALLELISM
! RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=TARGETFAST
! RUN: %libomptarget-compile-fortran-generic -O2 -fopenmp-assume-threads-oversubscription -fopenmp-assume-teams-oversubscription -fopenmp-assume-no-nested-parallelism -fopenmp-assume-no-thread-state -cpp -DNO_NESTED_PARALLELISM
! RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=FAST
module target_no_loop_mod
   implicit none
   integer :: global_iv
contains
   function add_one(i) result(r)
      !$omp declare target
      integer, intent(in) :: i
      integer :: r
      r = i + 1
   end function
end module

function check_errors(array) result (errors)
   integer, intent(in) :: array(1024)
   integer :: errors
   integer :: i
   errors = 0
   do i = 1, 1024
      if ( array( i) .ne. (i) ) then
         errors = errors + 1
      end if
   end do
end function

program main
   use omp_lib
   use target_no_loop_mod
   implicit none
   integer :: i,j,red
   integer :: k, n
   integer, allocatable :: dyn(:)
   integer, pointer :: p(:)
   integer, allocatable :: rt_array(:)
   integer, allocatable :: inner(:, :)
   integer :: array(1024), errors = 0
   integer :: big(1000000)
   array = 1

   ! No-loop kernel
   !$omp target teams distribute parallel do
   do i = 1, 1024
      array(i) = i
   end do
   errors = errors + check_errors(array)

   ! SPMD kernel (num_teams clause blocks promotion to no-loop)
   array = 1
   !$omp target teams distribute parallel do num_teams(3)
   do i = 1, 1024
      array(i) = i
   end do

   errors = errors + check_errors(array)

   ! No-loop kernel
   array = 1
   !$omp target teams distribute parallel do num_threads(64)
   do i = 1, 1024
      array(i) = i
    end do

   errors = errors + check_errors(array)

   ! SPMD kernel
   array = 1
   !$omp target parallel do
   do i = 1, 1024
      array(i) = i
   end do

   errors = errors + check_errors(array)

   ! Generic kernel
   array = 1
   !$omp target teams distribute
   do i = 1, 1024
      array(i) = i
   end do

   errors = errors + check_errors(array)

   ! SPMD kernel (reduction clause blocks promotion to no-loop)
   array = 1
   red =0
   !$omp target teams distribute parallel do reduction(+:red)
   do i = 1, 1024
      red = red + array(i)
   end do

   if (red .ne. 1024) then
      errors = errors + 1
   end if

   ! No-loop kernel
   !$omp target teams distribute parallel do
   do i = 1, 1000000
      big(i) = i
   end do
   do i = 1, 1000000
      if (big(i) .ne. i) then
         errors = errors + 1
      end if
   end do

   ! No-loop kernel, loop counter declared in a module
   array = 1
   !$omp target teams distribute parallel do
   do global_iv = 1, 1024
      array(global_iv) = global_iv
   end do
   errors = errors + check_errors(array)

   ! No-loop kernel with a step of two
   do i = 1, 1024
      array(i) = merge(i, 1, mod(i, 2) == 0)
   end do
   !$omp target teams distribute parallel do
   do i = 1, 1024, 2
      array(i) = i
   end do
   errors = errors + check_errors(array)

   ! No-loop kernel skipping iterations with cycle
   do i = 1, 1024
      array(i) = merge(i, 1, i <= 10)
   end do
   !$omp target teams distribute parallel do
   do i = 1, 1024
      if (i <= 10) cycle
      array(i) = i
   end do
   errors = errors + check_errors(array)

#ifndef NO_NESTED_PARALLELISM
   ! No-loop kernel with an inner parallel region
   array = 1
   !$omp target teams distribute parallel do
   do i = 1, 1024
      !$omp parallel
      if (omp_get_thread_num() == 0) array(i) = i
      !$omp end parallel
   end do
   errors = errors + check_errors(array)
#endif

   ! No-loop kernel (a chunk size other than one does not block promotion)
   array = 1
   !$omp target teams distribute parallel do schedule(static, 10)
   do i = 1, 1024
      array(i) = i
   end do
   errors = errors + check_errors(array)

   ! No-loop kernels, split spellings
   array = 1
   !$omp target teams
   !$omp distribute parallel do
   do i = 1, 1024
      array(i) = i
   end do
   !$omp end target teams
   errors = errors + check_errors(array)

   array = 1
   !$omp target
   !$omp teams
   !$omp distribute parallel do
   do i = 1, 1024
      array(i) = i
   end do
   !$omp end teams
   !$omp end target
   errors = errors + check_errors(array)

   array = 1
   !$omp target
   !$omp teams distribute parallel do
   do i = 1, 1024
      array(i) = i
   end do
   !$omp end target
   errors = errors + check_errors(array)

   n = 1024
   allocate(rt_array(n), inner(4, n))

   ! No-loop kernel calling a declare target function
   rt_array = 1
   !$omp target teams distribute parallel do
   do i = 1, 1024
      rt_array(i) = add_one(i - 1)
   end do
   errors = errors + check_errors(rt_array)

   ! No-loop kernel calling an OpenMP runtime function
   rt_array = 1
   !$omp target teams distribute parallel do
   do i = 1, 1024
      if (omp_get_num_teams() > 0) rt_array(i) = i
   end do
   errors = errors + check_errors(rt_array)

   ! No-loop kernel with an inner simd loop
   !$omp target teams distribute parallel do map(from: inner)
   do i = 1, 1024
      !$omp simd
      do k = 1, 4
         inner(k, i) = (i - 1) * 4 + k
      end do
   end do
   do i = 1, 1024
      do k = 1, 4
         if (inner(k, i) .ne. (i - 1) * 4 + k) errors = errors + 1
      end do
   end do

   ! No-loop kernel with a thread_limit clause
   rt_array = 1
   !$omp target teams distribute parallel do thread_limit(128)
   do i = 1, 1024
      rt_array(i) = i
   end do
   errors = errors + check_errors(rt_array)

   ! No-loop kernel with a thread_limit clause above the default block size
   rt_array = 1
   !$omp target teams distribute parallel do thread_limit(512)
   do i = 1, 1024
      rt_array(i) = i
   end do
   errors = errors + check_errors(rt_array)

   ! No-loop kernel with a num_threads clause at the default block size
   rt_array = 1
   !$omp target teams distribute parallel do num_threads(256)
   do i = 1, 1024
      rt_array(i) = i
   end do
   errors = errors + check_errors(rt_array)

   ! No-loop kernel with a num_threads clause above the default block size
   rt_array = 1
   !$omp target teams distribute parallel do num_threads(512)
   do i = 1, 1024
      rt_array(i) = i
   end do
   errors = errors + check_errors(rt_array)

   ! No-loop kernel with a loop length known only at run time
   array = 1
   !$omp target teams distribute parallel do
   do i = 1, n
      array(i) = i
   end do
   errors = errors + check_errors(array)

   ! No-loop kernel on an array sized at run time
   allocate(dyn(n))
   dyn = 1
   !$omp target teams distribute parallel do
   do i = 1, n
      dyn(i) = i
   end do
   errors = errors + check_errors(dyn)
   deallocate(dyn)

   ! No-loop kernel on an array reached through a pointer, mapped as a slice
   allocate(p(n))
   p = 1
   !$omp target teams distribute parallel do map(tofrom: p(1:n))
   do i = 1, n
      p(i) = i
   end do
   errors = errors + check_errors(p)
   deallocate(p)

   deallocate(rt_array, inner)

   print *,"number of errors: ", errors

end program main

! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! CHECK:  info: #Args: 3 Teams x Thrds:   64x  16
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
! CHECK:  info: #Args: 3 Teams x Thrds:   3x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! CHECK:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
! CHECK:  info: #Args: 3 Teams x Thrds:   1x  16
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} Generic mode
! CHECK:  info: #Args: 3 Teams x Thrds:   16x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
! CHECK:  info: #Args: 4 Teams x Thrds:   16x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel
! CHECK-SAME: with {{\[}}[[#TEAMS:]],1,1] blocks
! CHECK-SAME: and {{\[}}[[#THRDS:]],1,1] threads in SPMD-No-Loop mode
! CHECK-SAME: with tripcount [[#min(mul(TEAMS,THRDS),1000000)]]
! CHECK-COUNT-1: [64,1,1] blocks and [16,1,1] threads in SPMD-No-Loop mode
! CHECK: Launching kernel {{.*}} with [32,1,1] blocks
! CHECK-SAME: and [16,1,1] threads in SPMD-No-Loop mode
! CHECK-SAME: with tripcount 512
! CHECK-COUNT-6: [64,1,1] blocks and [16,1,1] threads in SPMD-No-Loop mode
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! CHECK-NEXT:  info: #Args: 4 Teams x Thrds:   64x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
! CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
! CHECK-COUNT-3: [64,1,1] blocks and [16,1,1] threads in SPMD-No-Loop mode
! CHECK:  number of errors: 0

! Without a thread limit, the no-loop kernel is too short for the default
! number of blocks, so it gets 32 threads per block and more blocks.
! LOWTRIP:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! LOWTRIP:  info: #Args: 3 Teams x Thrds:   32x  32
! LOWTRIP:  number of errors: 0

! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
! DEFAULT:  info: #Args: 3 Teams x Thrds:    3x{{ *[0-9]+}}
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x  64 (MaxFlatWorkGroupSize: 64)
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
! DEFAULT:  info: #Args: 3 Teams x Thrds:    1x{{ *[0-9]+}}
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} Generic mode
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel
! DEFAULT-SAME: with {{\[}}[[#TEAMS:]],1,1] blocks
! DEFAULT-SAME: and {{\[}}[[#THRDS:]],1,1] threads in SPMD-No-Loop mode
! DEFAULT-SAME: with tripcount [[#min(mul(TEAMS,THRDS),1000000)]]
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} and [128,1,1] threads in SPMD-No-Loop mode
! DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x 128 (MaxFlatWorkGroupSize: 128)
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} and [512,1,1] threads in SPMD-No-Loop mode
! DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x 512 (MaxFlatWorkGroupSize: 512)
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} and [256,1,1] threads in SPMD-No-Loop mode
! DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x 256 (MaxFlatWorkGroupSize: 256)
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} and [512,1,1] threads in SPMD-No-Loop mode
! DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x 512 (MaxFlatWorkGroupSize: 512)
! DEFAULT:  number of errors: 0

! FAST:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! FAST:  omptarget device {{[0-9]+}} info: Launching kernel
! FAST-NOT: No-Loop
! FAST:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! FAST:  omptarget device {{[0-9]+}} info: Launching kernel
! FAST-NOT: No-Loop
! FAST:  omptarget device {{[0-9]+}} info: Launching kernel
! FAST-NOT: No-Loop
! FAST:  omptarget device {{[0-9]+}} info: Launching kernel
! FAST-NOT: No-Loop
! FAST-COUNT-18: omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
! FAST:  number of errors: 0

! In Flang, -fopenmp-target-fast does not turn on the two oversubscription
! assumptions, so no kernel is promoted to no-loop.
! TARGETFAST-NOT: No-Loop
! TARGETFAST:  number of errors: 0
