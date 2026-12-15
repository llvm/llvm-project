! The specialization depends on the IR Flang emits (readonly INTENT(IN)
! arguments, pass-by-reference calls) and on the O3 pass order, so this
! needs the optimized LLVM IR. Pass ordering is checked in
! llvm/test/Other/new-pm-defaults.ll.

! RUN: %flang -O3 -mllvm -force-specialization -S -emit-llvm %s -o - | FileCheck %s

module brute_force
  implicit none
  integer, public :: fallback_sink
  integer, volatile, public :: global_fence = 1
contains
  subroutine top_level_caller()
    integer :: temp
    temp = 2
    call digits_2(temp)
  end subroutine top_level_caller

  recursive subroutine digits_2(arg1)
    integer, intent(in) :: arg1
    integer :: temp_inner

    if (global_fence == 1) then
      if (arg1 == 2) then
        temp_inner = arg1
        call digits_2(temp_inner)
      else
        fallback_sink = arg1 * 5 + 12
      end if
    end if
  end subroutine digits_2
end module brute_force

! CHECK: define void @{{.*}}top_level_caller
! CHECK: call {{.*}}void @{{.*}}digits_2{{.*}}.specialized.
