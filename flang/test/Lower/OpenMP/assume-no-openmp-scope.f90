! RUN: split-file %s %t
! RUN: %flang_fc1 -emit-llvm -fopenmp -fopenmp-version=52 -o - %t/bare.f90 | FileCheck %s --check-prefixes=SCOPE,ATTR \
! RUN:   --implicit-check-not='"llvm.assume"="{{([^"]*,)?}}omp_no_openmp{{(,[^"]*)?}}"'
! RUN: %flang_fc1 -emit-llvm -fopenmp -fopenmp-version=60 -o - %s | FileCheck %s --check-prefixes=SCOPE,CONDITIONAL,ATTR \
! RUN:   --implicit-check-not='"llvm.assume"="{{([^"]*,)?}}omp_no_openmp{{(,[^"]*)?}}"'

!--- bare.f90
! SCOPE-LABEL: define {{.*}}@assume_no_openmp_loose_(
subroutine assume_no_openmp_loose(value)
  integer :: value
  !$omp assume no_openmp holds(value > 0)
    ! SCOPE: call void @llvm.assume(
    ! SCOPE: call void @external_helper_(
    ! SCOPE-SAME: ) #[[NO_OPENMP:[0-9]+]]
    call external_helper(value)
  !$omp end assume
end subroutine

! SCOPE-LABEL: define {{.*}}@assume_no_openmp_(
subroutine assume_no_openmp(value)
  integer :: value
  ! SCOPE: call void @external_helper_(
  ! SCOPE-NOT: #[[NO_OPENMP]]{{([^0-9]|$)}}
  ! SCOPE-SAME: {{$}}
  call external_helper(value)
  !$omp assume no_openmp
  block
    ! SCOPE: call void @external_helper_(
    ! SCOPE-SAME: ) #[[NO_OPENMP]]{{([^0-9]|$)}}
    call external_helper(value)
  end block
  !$omp end assume
  ! SCOPE: call void @external_helper_(
  ! SCOPE-NOT: #[[NO_OPENMP]]{{([^0-9]|$)}}
  ! SCOPE-SAME: {{$}}
  call external_helper(value)
end subroutine

! SCOPE-LABEL: define {{.*}}@assume_no_openmp_holds_first_(
subroutine assume_no_openmp_holds_first(value)
  integer :: value
  !$omp assume holds(value > 0) no_openmp
  block
    ! SCOPE: call void @llvm.assume(
    ! SCOPE: call void @external_helper_(
    ! SCOPE-SAME: ) #[[NO_OPENMP]]{{([^0-9]|$)}}
    call external_helper(value)
  end block
end subroutine

! SCOPE-LABEL: define {{.*}}@assume_no_openmp_nested_(
subroutine assume_no_openmp_nested(callback, value)
  integer :: value
  interface
    subroutine callback(value)
      integer :: value
    end subroutine
  end interface
  ! SCOPE: call void %{{[^ (]+}}(
  ! SCOPE-NOT: #[[NO_OPENMP]]{{([^0-9]|$)}}
  ! SCOPE-SAME: {{$}}
  call callback(value)
  !$omp assume no_openmp
    ! SCOPE: call void %{{[^ (]+}}(
    ! SCOPE-SAME: ) #[[NO_OPENMP]]{{([^0-9]|$)}}
    call callback(value)
    !$omp assume no_openmp
    block
      if (value > 0) then
        ! SCOPE: call void %{{[^ (]+}}(
        ! SCOPE-SAME: ) #[[NO_OPENMP]]{{([^0-9]|$)}}
        call callback(value)
      end if
    end block
    ! SCOPE: call void %{{[^ (]+}}(
    ! SCOPE-SAME: ) #[[NO_OPENMP]]{{([^0-9]|$)}}
    call callback(value)
  !$omp end assume
  ! SCOPE: call void %{{[^ (]+}}(
  ! SCOPE-NOT: #[[NO_OPENMP]]{{([^0-9]|$)}}
  ! SCOPE-SAME: {{$}}
  call callback(value)
end subroutine

!--- conditional.f90
! CONDITIONAL-LABEL: define {{.*}}@assume_no_openmp_conditional_(
subroutine assume_no_openmp_conditional(callback, value)
  integer :: value
  interface
    subroutine callback(value)
      integer :: value
    end subroutine
  end interface
  ! CONDITIONAL: call void @external_helper_(
  ! CONDITIONAL-NOT: #[[NO_OPENMP]]{{([^0-9]|$)}}
  ! CONDITIONAL-SAME: {{$}}
  call external_helper(value)
  !$omp assume holds(value > 0) no_openmp(.true.)
  block
    ! CONDITIONAL: call void @llvm.assume(
    ! CONDITIONAL: call void @external_helper_(
    ! CONDITIONAL-SAME: ) #[[NO_OPENMP]]{{([^0-9]|$)}}
    call external_helper(value)
    !$omp assume no_openmp(.false.)
    block
      ! CONDITIONAL: call void %{{[^ (]+}}(
      ! CONDITIONAL-SAME: ) #[[NO_OPENMP]]{{([^0-9]|$)}}
      call callback(value)
    end block
  end block
  !$omp assume no_openmp(.false.) holds(value > 0)
  block
    ! CONDITIONAL: call void @llvm.assume(
    ! CONDITIONAL: call void @external_helper_(
    ! CONDITIONAL-NOT: #[[NO_OPENMP]]{{([^0-9]|$)}}
    ! CONDITIONAL-SAME: {{$}}
    call external_helper(value)
    !$omp assume no_openmp(.not. .false._1)
    block
      ! CONDITIONAL: call void %{{[^ (]+}}(
      ! CONDITIONAL-SAME: ) #[[NO_OPENMP]]{{([^0-9]|$)}}
      call callback(value)
    end block
    ! CONDITIONAL: call void @external_helper_(
    ! CONDITIONAL-NOT: #[[NO_OPENMP]]{{([^0-9]|$)}}
    ! CONDITIONAL-SAME: {{$}}
    call external_helper(value)
  end block
  ! CONDITIONAL: call void @external_helper_(
  ! CONDITIONAL-NOT: #[[NO_OPENMP]]{{([^0-9]|$)}}
  ! CONDITIONAL-SAME: {{$}}
  ! CONDITIONAL: ret void
  call external_helper(value)
end subroutine

! ATTR: attributes #[[NO_OPENMP]] = { {{.*}}"llvm.assume"="omp_no_openmp"
