! REQUIRES: flang
! REQUIRES: gpu, amdgpu

! RUN: %libomptarget-compile-fortran-generic -O3  -fopenmp-assume-threads-oversubscription -fopenmp-assume-teams-oversubscription
! RUN: env LIBOMPTARGET_INFO=16 OMP_NUM_TEAMS=16 OMP_TEAMS_THREAD_LIMIT=16 %libomptarget-run-generic 2>&1 | %fcheck-generic
! RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=LOWTRIP
! RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=DEFAULT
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
   implicit none
   integer :: i,j,red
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
! DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x  64
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
! DEFAULT:  info: #Args: 3 Teams x Thrds:    1x{{ *[0-9]+}}
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} Generic mode
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
! DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel
! DEFAULT-SAME: with {{\[}}[[#TEAMS:]],1,1] blocks
! DEFAULT-SAME: and {{\[}}[[#THRDS:]],1,1] threads in SPMD-No-Loop mode
! DEFAULT-SAME: with tripcount [[#min(mul(TEAMS,THRDS),1000000)]]
! DEFAULT:  number of errors: 0

