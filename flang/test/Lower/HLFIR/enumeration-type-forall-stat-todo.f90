! Test that NEXT/PREVIOUS with STAT= in a mask or a bound inside FORALL hits
! the TODO diagnostic.
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -cpp -DFORALL_MASK -o - %s 2>&1 | FileCheck %s
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -cpp -DNESTED_BOUND -o - %s 2>&1 | FileCheck %s
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -cpp -DWHERE_MASK -o - %s 2>&1 | FileCheck %s

! CHECK: not yet implemented: NEXT/PREVIOUS with STAT= in a mask or bound inside FORALL
module enum_forall_mod
  enumeration type :: color
    enumerator :: red, green, blue
  end enumeration type
end module

subroutine test_forall_next_stat(a, st, st2, r)
  use enum_forall_mod
  type(color), intent(in) :: a(3)
  integer, intent(out) :: st(3), st2(3, 3)
  integer :: r(3, 3), i, j
#if defined(FORALL_MASK)
  forall (i = 1:3, next(a(i), stat=st(i)) /= blue)
    r(i, 1) = i
  end forall
#elif defined(NESTED_BOUND)
  forall (i = 1:3)
    forall (j = 1:int(next(a(i), stat=st(i))))
      r(i, j) = i
    end forall
  end forall
#elif defined(WHERE_MASK)
  forall (i = 1:3)
    where (int(next(a, stat=st2(i, :))) > i)
      r(i, :) = i
    end where
  end forall
#endif
end subroutine
