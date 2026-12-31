! RUN: split-file %s %t
! RUN: %flang_fc1 -emit-fir -fopenmp -fopenmp-version=52 %t/omp52.f90 -o - | FileCheck %t/omp52.f90
! RUN: %flang_fc1 -emit-fir -fopenmp -fopenmp-version=51 %t/omp51.f90 -o - | FileCheck %t/omp51.f90

!--- omp52.f90
! CHECK-LABEL: func.func @_QPtarget_teams_if_modifier
subroutine target_teams_if_modifier(cond)
  logical, intent(in) :: cond

  ! CHECK: omp.target {{.*}}host_eval(%{{.*}} -> %[[IF:.*]] : i1)
  ! CHECK: omp.teams if(%[[IF]])
  !$omp target teams if(teams: cond)
  call foo()
  !$omp end target teams
end subroutine target_teams_if_modifier

! CHECK-LABEL: func.func @_QPtarget_teams_if_unmodified
subroutine target_teams_if_unmodified(cond)
  logical, intent(in) :: cond

  ! CHECK: omp.target {{.*}}if(%{{.*}}) host_eval(%{{.*}} -> %[[IF:.*]] : i1)
  ! CHECK: omp.teams if(%[[IF]])
  !$omp target teams if(cond)
  call foo()
  !$omp end target teams
end subroutine target_teams_if_unmodified

! CHECK-LABEL: func.func @_QPtarget_teams_if_target_only
subroutine target_teams_if_target_only(cond)
  logical, intent(in) :: cond

  ! CHECK: omp.target {{.*}}if(%{{.*}}) map_entries({{.*}}) {
  ! CHECK: omp.teams {
  !$omp target teams if(target: cond)
  call foo()
  !$omp end target teams
end subroutine target_teams_if_target_only

! CHECK-LABEL: func.func @_QPtarget_teams_distribute_parallel_do_if
subroutine target_teams_distribute_parallel_do_if(cond)
  logical, intent(in) :: cond
  integer :: i

  ! CHECK: omp.target {{.*}}host_eval({{.*}}-> %[[IF:.*]] : {{.*}}i1)
  ! CHECK: omp.teams if(%[[IF]])
  !$omp target teams distribute parallel do if(teams: cond)
  do i = 1, 10
    call foo()
  end do
  !$omp end target teams distribute parallel do
end subroutine target_teams_distribute_parallel_do_if

!--- omp51.f90
! CHECK-LABEL: func.func @_QPtarget_teams_if_unmodified_51
subroutine target_teams_if_unmodified_51(cond)
  logical, intent(in) :: cond

  ! CHECK: omp.target {{.*}}if(%{{.*}}) map_entries({{.*}}) {
  ! CHECK: omp.teams {
  !$omp target teams if(cond)
  call foo()
  !$omp end target teams
end subroutine target_teams_if_unmodified_51
