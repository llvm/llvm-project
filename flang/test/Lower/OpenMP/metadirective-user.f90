! Test lowering of OpenMP metadirective with user={condition()} selectors.

! RUN: %flang_fc1 -fopenmp -emit-hlfir -fopenmp-version=50 %s -o - | FileCheck %s
! RUN: %flang_fc1 -fopenmp -emit-hlfir -fopenmp-version=51 %s -o - | FileCheck %s
! RUN: %flang_fc1 -fopenmp -emit-hlfir -fopenmp-version=52 -cpp -DOMP_52 %s -o - | FileCheck %s

!===----------------------------------------------------------------------===!
! Static (constant-folded) user conditions
!===----------------------------------------------------------------------===!

! CHECK-LABEL: func.func @_QPtest_condition_true()
! CHECK:         omp.taskyield
! CHECK-NOT:     fir.if
! CHECK:         return
subroutine test_condition_true()
  !$omp metadirective &
  !$omp & when(user={condition(.true.)}: taskyield) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! CHECK-LABEL: func.func @_QPtest_condition_false()
! CHECK-NOT:     omp.taskwait
! CHECK-NOT:     fir.if
! CHECK:         return
subroutine test_condition_false()
  !$omp metadirective &
  !$omp & when(user={condition(.false.)}: taskwait) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! CHECK-LABEL: func.func @_QPtest_condition_score()
! CHECK-NOT:     omp.taskyield
! CHECK:         omp.taskwait
! CHECK:         return
subroutine test_condition_score()
  !$omp metadirective &
  !$omp & when(user={condition(.true.)}: taskyield) &
  !$omp & when(user={condition(score(2): .true.)}: taskwait) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! All three score 5. The first is a strict subset of the third, which ties
! with the second, so the second is selected.
! CHECK-LABEL: func.func @_QPtest_condition_strict_subset_tie()
! CHECK-NOT:     omp.taskyield
! CHECK-NOT:     omp.barrier
! CHECK:         omp.taskwait
! CHECK-NOT:     omp.barrier
! CHECK:         return
subroutine test_condition_strict_subset_tie()
  !$omp metadirective &
  !$omp & when(user={condition(score(4): .true.)}: taskyield) &
  !$omp & when(device={kind(host)}, implementation={vendor(score(3): llvm)}: taskwait) &
  !$omp & when(user={condition(score(3): .true.)}, device={kind(host)}: barrier)
end subroutine

! CHECK-LABEL: func.func @_QPtest_begin_condition_true()
! CHECK:         omp.parallel
! CHECK:           omp.terminator
! CHECK-NOT:     fir.if
! CHECK:         return
subroutine test_begin_condition_true()
  integer :: x
  x = 0
#ifdef OMP_52
  !$omp begin metadirective &
  !$omp & when(user={condition(.true.)}: parallel) &
  !$omp & otherwise(nothing)
#else
  !$omp begin metadirective &
  !$omp & when(user={condition(.true.)}: parallel)
#endif
  x = 1
  !$omp end metadirective
end subroutine

! CHECK-LABEL: func.func @_QPtest_begin_condition_false()
! CHECK-NOT:     omp.parallel
! CHECK-NOT:     fir.if
! CHECK:         return
subroutine test_begin_condition_false()
  integer :: x
  x = 0
#ifdef OMP_52
  !$omp begin metadirective &
  !$omp & when(user={condition(.false.)}: parallel) &
  !$omp & otherwise(nothing)
#else
  !$omp begin metadirective &
  !$omp & when(user={condition(.false.)}: parallel)
#endif
  x = 1
  !$omp end metadirective
end subroutine

! Constant conditions of any LOGICAL kind are resolved statically.

! CHECK-LABEL: func.func @_QPtest_condition_true_kind8()
! CHECK-NOT:     fir.if
! CHECK:         omp.taskyield
! CHECK-NOT:     fir.if
! CHECK:         return
subroutine test_condition_true_kind8()
  !$omp metadirective &
  !$omp & when(user={condition(.true._8)}: taskyield) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! CHECK-LABEL: func.func @_QPtest_condition_false_kind8()
! CHECK-NOT:     omp.taskwait
! CHECK-NOT:     fir.if
! CHECK:         return
subroutine test_condition_false_kind8()
  !$omp metadirective &
  !$omp & when(user={condition(.false._8)}: taskwait) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! CHECK-LABEL: func.func @_QPtest_condition_true_kind1()
! CHECK-NOT:     fir.if
! CHECK:         omp.taskyield
! CHECK-NOT:     fir.if
! CHECK:         return
subroutine test_condition_true_kind1()
  !$omp metadirective &
  !$omp & when(user={condition(.true._1)}: taskyield) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! CHECK-LABEL: func.func @_QPtest_condition_true_kind2()
! CHECK-NOT:     fir.if
! CHECK:         omp.taskyield
! CHECK-NOT:     fir.if
! CHECK:         return
subroutine test_condition_true_kind2()
  !$omp metadirective &
  !$omp & when(user={condition(.true._2)}: taskyield) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! CHECK-LABEL: func.func @_QPtest_condition_score_kind8()
! CHECK-NOT:     omp.taskyield
! CHECK-NOT:     fir.if
! CHECK:         omp.taskwait
! CHECK-NOT:     fir.if
! CHECK:         return
subroutine test_condition_score_kind8()
  !$omp metadirective &
  !$omp & when(user={condition(.true._8)}: taskyield) &
  !$omp & when(user={condition(score(2): .true._8)}: taskwait) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

!===----------------------------------------------------------------------===!
! Dynamic (runtime) user conditions
!===----------------------------------------------------------------------===!

! CHECK-LABEL: func.func @_QPtest_dynamic_condition(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK-NEXT:    }
! CHECK:         return
subroutine test_dynamic_condition(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(user={condition(flag)}: barrier) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! CHECK-LABEL: func.func @_QPtest_dynamic_condition_expr(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<i32>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[C1000:.*]] = arith.constant 1000 : i32
! CHECK:         %[[CMP:.*]] = arith.cmpi sgt, %[[LOAD]], %[[C1000]] : i32
! CHECK:         fir.if %[[CMP]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK-NEXT:    }
! CHECK:         return
subroutine test_dynamic_condition_expr(n)
  integer, intent(in) :: n
  !$omp metadirective &
  !$omp & when(user={condition(n > 1000)}: barrier) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! A directive clause on a dynamically selected variant is lowered inside its
! runtime-selected region.
! CHECK-LABEL: func.func @_QPtest_dynamic_variant_clause(
! CHECK:         fir.if %{{.*}} {
! CHECK:           omp.task if(%{{.*}}) {
! CHECK:             fir.call @_QPfoo()
! CHECK:             omp.terminator
! CHECK:           }
! CHECK:         } else {
! CHECK:           fir.call @_QPfoo()
! CHECK:         }
! CHECK:         return
subroutine test_dynamic_variant_clause(select, task_cond)
  logical, intent(in) :: select, task_cond
  !$omp begin metadirective &
  !$omp & when(user={condition(select)}: task if(task_cond)) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
  call foo()
  !$omp end metadirective
end subroutine

! Symbols bound to TARGET region arguments in a dynamically selected variant
! must not leak into the fallback body.
! CHECK-LABEL: func.func @_QPtest_dynamic_target_body(
! CHECK:         %[[X:.*]]:2 = hlfir.declare {{.*}}uniq_name("{{.*}}Ex")
! CHECK:         fir.if %{{.*}} {
! CHECK:           %[[MAP:.*]] = omp.map.info var_ptr(%[[X]]#1
! CHECK:           omp.target {{.*}}%[[MAP]] -> %[[ARG:[a-zA-Z0-9_]+]]
! CHECK:             %[[LOCAL:.*]]:2 = hlfir.declare %[[ARG]]
! CHECK:             fir.load %[[LOCAL]]#0
! CHECK:             hlfir.assign {{.*}} to %[[LOCAL]]#0
! CHECK:             omp.terminator
! CHECK:         } else {
! CHECK:           fir.load %[[X]]#0
! CHECK:           hlfir.assign {{.*}} to %[[X]]#0
! CHECK:         }
! CHECK:         return
subroutine test_dynamic_target_body(select, x)
  logical, intent(in) :: select
  integer :: x
  !$omp begin metadirective &
  !$omp & when(user={condition(select)}: target) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
  x = x + 1
  !$omp end metadirective
end subroutine

! A later dynamic condition must also use the enclosing bindings, even when
! the TARGET body does not reference the condition variable.
! CHECK-LABEL: func.func @_QPtest_dynamic_target_next_condition(
! CHECK:         %[[B:.*]]:2 = hlfir.declare {{.*}}uniq_name("{{.*}}Eb")
! CHECK:         fir.if %{{.*}} {
! CHECK:           omp.target
! CHECK:             fir.call @_QPfoo()
! CHECK:             omp.terminator
! CHECK:         } else {
! CHECK:           %[[LOAD:.*]] = fir.load %[[B]]#0
! CHECK:           %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:           fir.if %[[COND]] {
! CHECK:             omp.parallel
! CHECK:               fir.call @_QPfoo()
! CHECK:           } else {
! CHECK:             fir.call @_QPfoo()
! CHECK:           }
! CHECK:         }
! CHECK:         return
subroutine test_dynamic_target_next_condition(a, b)
  logical, intent(in) :: a, b
  !$omp begin metadirective &
  !$omp & when(user={condition(a)}: target) &
  !$omp & when(user={condition(b)}: parallel) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
  call foo()
  !$omp end metadirective
end subroutine

! A dynamic condition expression can create statement temporaries. Their
! cleanup must be emitted before entering the fir.if that selects a variant.
! CHECK-LABEL: func.func @_QPtest_dynamic_condition_cleanup_before_branch()
! CHECK:         %[[STR:.*]] = fir.address_of
! CHECK:         %[[ASSOC:.*]]:3 = hlfir.associate
! CHECK:         %[[CALL:.*]] = fir.call @_QPgetbool(
! CHECK:         %[[COND:.*]] = fir.convert %[[CALL]] : (!fir.logical<4>) -> i1
! CHECK:         hlfir.end_associate %[[ASSOC]]#1, %[[ASSOC]]#2
! CHECK-NEXT:    fir.if %[[COND]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           omp.taskwait
! CHECK:         }
! CHECK:         return
subroutine test_dynamic_condition_cleanup_before_branch()
  interface
    function getbool(s) result(r)
      character(*), intent(in) :: s
      logical :: r
    end function
  end interface
  !$omp metadirective &
  !$omp & when(user={condition(getbool("hello"))}: barrier) &
#ifdef OMP_52
  !$omp & otherwise(taskwait)
#else
  !$omp & default(taskwait)
#endif
end subroutine

! Both when clauses pass vendor(llvm) statically. The first has a dynamic
! condition so becomes a runtime branch; the second is fully static and
! becomes the fallback.
! CHECK-LABEL: func.func @_QPtest_mixed_static_dynamic(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<i32>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[C100:.*]] = arith.constant 100 : i32
! CHECK:         %[[CMP:.*]] = arith.cmpi sgt, %[[LOAD]], %[[C100]] : i32
! CHECK:         fir.if %[[CMP]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           omp.taskwait
! CHECK:         }
! CHECK:         return
subroutine test_mixed_static_dynamic(n)
  integer, intent(in) :: n
  !$omp metadirective &
  !$omp & when(implementation={vendor(llvm)}, user={condition(n > 100)}: barrier) &
  !$omp & when(implementation={vendor(llvm)}: taskwait) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! The dynamic user condition remains part of ranking even without a score, so it
! wins over its static subset despite appearing later in declaration order.
! CHECK-LABEL: func.func @_QPtest_mixed_static_dynamic_reordered(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           omp.taskwait
! CHECK:         }
! CHECK:         return
subroutine test_mixed_static_dynamic_reordered(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(implementation={vendor(llvm)}: taskwait) &
  !$omp & when(implementation={vendor(llvm)}, user={condition(flag)}: barrier) &
#ifdef OMP_52
  !$omp & otherwise(taskyield)
#else
  !$omp & default(taskyield)
#endif
end subroutine

! Dynamic candidate whose static traits don't match is skipped entirely.
! CHECK-LABEL: func.func @_QPtest_dynamic_static_mismatch(
! CHECK-NOT:     fir.if
! CHECK:         omp.taskyield
! CHECK:         return
subroutine test_dynamic_static_mismatch(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(implementation={vendor("unknown")}, user={condition(flag)}: barrier) &
#ifdef OMP_52
  !$omp & otherwise(taskyield)
#else
  !$omp & default(taskyield)
#endif
end subroutine

! Dynamic candidates must still satisfy non-user static traits. This construct
! selector does not match outside a parallel construct, so the fallback wins.
! CHECK-LABEL: func.func @_QPtest_dynamic_construct_mismatch(
! CHECK-NOT:     fir.if
! CHECK-NOT:     omp.barrier
! CHECK:         omp.taskwait
! CHECK:         return
subroutine test_dynamic_construct_mismatch(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(construct={parallel}, user={condition(flag)}: barrier) &
#ifdef OMP_52
  !$omp & otherwise(taskwait)
#else
  !$omp & default(taskwait)
#endif
end subroutine

! A higher-scored static candidate is selected before a lower-scored dynamic
! candidate, even when the dynamic condition could be true at runtime.
! CHECK-LABEL: func.func @_QPtest_dynamic_static_score_order(
! CHECK-NOT:     fir.if
! CHECK-NOT:     omp.barrier
! CHECK:         omp.taskwait
! CHECK:         return
subroutine test_dynamic_static_score_order(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(user={condition(flag)}: barrier) &
  !$omp & when(device={kind(host)}: taskwait) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! The score on condition(high) makes that dynamic candidate rank before the
! lexically earlier condition(low) candidate and the unscored static candidate:
!
!   if (high) barrier
!   else if (low) taskyield
!   else taskwait
!
! CHECK-LABEL: func.func @_QPtest_dynamic_user_score_order(
! CHECK-SAME:    %[[LOW_ARG:[^,]*]]: !fir.ref<!fir.logical<4>>
! CHECK-SAME:    %[[HIGH_ARG:.*]]: !fir.ref<!fir.logical<4>>
! CHECK-DAG:     %[[LOW_DECL:.*]]:2 = hlfir.declare %[[LOW_ARG]]
! CHECK-DAG:     %[[HIGH_DECL:.*]]:2 = hlfir.declare %[[HIGH_ARG]]
! CHECK:         %[[HIGH_LOAD:.*]] = fir.load %[[HIGH_DECL]]#0
! CHECK:         %[[HIGH_COND:.*]] = fir.convert %[[HIGH_LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[HIGH_COND]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           %[[LOW_LOAD:.*]] = fir.load %[[LOW_DECL]]#0
! CHECK:           %[[LOW_COND:.*]] = fir.convert %[[LOW_LOAD]] : (!fir.logical<4>) -> i1
! CHECK:           fir.if %[[LOW_COND]] {
! CHECK:             omp.taskyield
! CHECK:           } else {
! CHECK:             omp.taskwait
! CHECK:           }
! CHECK:         }
! CHECK:         return
subroutine test_dynamic_user_score_order(low, high)
  logical, intent(in) :: low, high
  !$omp metadirective &
  !$omp & when(device={kind(host)}, user={condition(low)}: taskyield) &
  !$omp & when(user={condition(score(1000): high)}: barrier) &
  !$omp & when(device={kind(host)}: taskwait)
end subroutine

! Under extension(match_none), the runtime condition selects the variant when it
! is false. Its score is still available for ranking that false path.
! CHECK-LABEL: func.func @_QPtest_dynamic_user_score_match_none(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         %[[TRUE:.*]] = arith.constant true
! CHECK:         %[[NOT_COND:.*]] = arith.xori %[[COND]], %[[TRUE]] : i1
! CHECK:         fir.if %[[NOT_COND]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           omp.taskwait
! CHECK:         }
! CHECK:         return
subroutine test_dynamic_user_score_match_none(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(implementation={extension(match_none)}, user={condition(score(5): flag)}: barrier) &
#ifdef OMP_52
  !$omp & otherwise(taskwait)
#else
  !$omp & default(taskwait)
#endif
end subroutine

! Under extension(match_any), a dynamic condition can be the selector that makes
! the candidate applicable when no static trait matches.
! CHECK-LABEL: func.func @_QPtest_dynamic_user_match_any_runtime(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           omp.taskwait
! CHECK:         }
! CHECK:         return
subroutine test_dynamic_user_match_any_runtime(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(implementation={extension(match_any), vendor(gnu)}, user={condition(flag)}: barrier) &
#ifdef OMP_52
  !$omp & otherwise(taskwait)
#else
  !$omp & default(taskwait)
#endif
end subroutine

! Under extension(match_any), a candidate already satisfied by a static trait does
! not need a runtime condition guard.
! CHECK-LABEL: func.func @_QPtest_dynamic_user_match_any_static(
! CHECK-NOT:     fir.if
! CHECK:         omp.barrier
! CHECK-NOT:     fir.if
! CHECK-NOT:     omp.taskwait
! CHECK:         return
subroutine test_dynamic_user_match_any_static(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(implementation={extension(match_any), vendor(llvm)}, user={condition(flag)}: barrier) &
#ifdef OMP_52
  !$omp & otherwise(taskwait)
#else
  !$omp & default(taskwait)
#endif
end subroutine

! Under extension(match_any), the dynamic condition score only affects ranking
! on the guarded path where the condition is true.
! CHECK-LABEL: func.func @_QPtest_dynamic_user_match_any_static_score(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           omp.taskwait
! CHECK:         }
! CHECK:         return
subroutine test_dynamic_user_match_any_static_score(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(implementation={extension(match_any), vendor(llvm)}, user={condition(score(100): flag)}: barrier) &
  !$omp & when(user={condition(score(10): .true.)}: taskwait) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! The omitted directive's selector includes its condition, so the BARRIER
! selector is a strict subset of it and nothing is selected when `flag` is true,
! as with an explicit NOTHING.
! CHECK-LABEL: func.func @_QPtest_dynamic_implicit_nothing_tie_break(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:    } else {
! CHECK-NEXT:      omp.barrier
! CHECK-NEXT:    }
! CHECK-NEXT:    return
subroutine test_dynamic_implicit_nothing_tie_break(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(implementation={vendor(llvm)}, user={condition(flag)}:) &
  !$omp & when(implementation={vendor(llvm)}: barrier)
end subroutine

! CHECK-LABEL: func.func @_QPtest_two_dynamic(
! CHECK-SAME:    %[[ARG0:[^,]*]]: !fir.ref<!fir.logical<4>>
! CHECK-SAME:    %[[ARG1:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECLA:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[DECLB:.*]]:2 = hlfir.declare %[[ARG1]]
! CHECK:         %[[LOADA:.*]] = fir.load %[[DECLA]]#0
! CHECK:         %[[CONDA:.*]] = fir.convert %[[LOADA]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[CONDA]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           %[[LOADB:.*]] = fir.load %[[DECLB]]#0
! CHECK:           %[[CONDB:.*]] = fir.convert %[[LOADB]] : (!fir.logical<4>) -> i1
! CHECK:           fir.if %[[CONDB]] {
! CHECK:             omp.taskwait
! CHECK:           } else {
! CHECK:             omp.taskyield
! CHECK:           }
! CHECK:         }
! CHECK:         return
subroutine test_two_dynamic(a, b)
  logical, intent(in) :: a, b
  !$omp metadirective &
  !$omp & when(user={condition(a)}: barrier) &
  !$omp & when(user={condition(b)}: taskwait) &
#ifdef OMP_52
  !$omp & otherwise(taskyield)
#else
  !$omp & default(taskyield)
#endif
end subroutine

! CHECK-LABEL: func.func @_QPtest_three_dynamic(
! CHECK-SAME:    %[[A:[^,]*]]: !fir.ref<!fir.logical<4>>
! CHECK-SAME:    %[[B:[^,]*]]: !fir.ref<!fir.logical<4>>
! CHECK-SAME:    %[[C:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DA:.*]]:2 = hlfir.declare %[[A]]
! CHECK:         %[[DB:.*]]:2 = hlfir.declare %[[B]]
! CHECK:         %[[DC:.*]]:2 = hlfir.declare %[[C]]
! CHECK:         %[[LA:.*]] = fir.load %[[DA]]#0
! CHECK:         %[[CA:.*]] = fir.convert %[[LA]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[CA]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           %[[LB:.*]] = fir.load %[[DB]]#0
! CHECK:           %[[CB:.*]] = fir.convert %[[LB]] : (!fir.logical<4>) -> i1
! CHECK:           fir.if %[[CB]] {
! CHECK:             omp.taskwait
! CHECK:           } else {
! CHECK:             %[[LC:.*]] = fir.load %[[DC]]#0
! CHECK:             %[[CC:.*]] = fir.convert %[[LC]] : (!fir.logical<4>) -> i1
! CHECK:             fir.if %[[CC]] {
! CHECK:               omp.taskyield
! CHECK:             } else {
! CHECK:             }
! CHECK:           }
! CHECK:         }
! CHECK:         return
subroutine test_three_dynamic(a, b, c)
  logical, intent(in) :: a, b, c
  !$omp metadirective &
  !$omp & when(user={condition(a)}: barrier) &
  !$omp & when(user={condition(b)}: taskwait) &
  !$omp & when(user={condition(c)}: taskyield) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! `aimag(z) > 0.0` is a different condition, so it's still tested when
! `real(z) > 0.0` is false.
! CHECK-LABEL: func.func @_QPtest_complex_part_else_path(
! CHECK:         %[[RE:.*]] = fir.extract_value %{{.*}}, [0 : index]
! CHECK:         %[[RECOND:.*]] = arith.cmpf ogt, %[[RE]]
! CHECK:         fir.if %[[RECOND]] {
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK:           %[[IM:.*]] = fir.extract_value %{{.*}}, [1 : index]
! CHECK:           %[[IMCOND:.*]] = arith.cmpf ogt, %[[IM]]
! CHECK:           fir.if %[[IMCOND]] {
! CHECK-NEXT:        omp.taskwait
! CHECK:         return
subroutine test_complex_part_else_path(z)
  complex, intent(in) :: z
  !$omp metadirective &
  !$omp & when(user={condition(real(z) > 0.0)}: taskyield) &
  !$omp & when(user={condition(aimag(z) > 0.0)}: taskwait)
end subroutine

! CHECK-LABEL: func.func @_QPtest_multi_dynamic_multi_static(
! CHECK-SAME:    %[[A:[^,]*]]: !fir.ref<!fir.logical<4>>
! CHECK-SAME:    %[[B:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DA:.*]]:2 = hlfir.declare %[[A]]
! CHECK:         %[[DB:.*]]:2 = hlfir.declare %[[B]]
! CHECK:         %[[LA:.*]] = fir.load %[[DA]]#0
! CHECK:         %[[CA:.*]] = fir.convert %[[LA]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[CA]] {
! CHECK:           omp.barrier
! CHECK:         } else {
! CHECK:           %[[LB:.*]] = fir.load %[[DB]]#0
! CHECK:           %[[CB:.*]] = fir.convert %[[LB]] : (!fir.logical<4>) -> i1
! CHECK:           fir.if %[[CB]] {
! CHECK:             omp.taskyield
! CHECK:           } else {
! CHECK:             omp.taskwait
! CHECK:           }
! CHECK:         }
! CHECK:         return
subroutine test_multi_dynamic_multi_static(a, b)
  logical, intent(in) :: a, b
  ! dynamic + vendor(llvm) -> kept
  !$omp metadirective &
  !$omp & when(implementation={vendor(llvm)}, user={condition(a)}: barrier) &
  ! dynamic + vendor("unknown") -> skipped (static mismatch)
  !$omp & when(implementation={vendor("unknown")}, user={condition(.true.)}: taskwait) &
  ! dynamic + vendor(llvm) -> kept
  !$omp & when(implementation={vendor(llvm)}, user={condition(b)}: taskyield) &
  ! static + vendor(llvm) -> best static fallback
  !$omp & when(implementation={vendor(llvm)}: taskwait) &
#ifdef OMP_52
  !$omp & otherwise(nothing)
#else
  !$omp & default(nothing)
#endif
end subroutine

! Both candidates score 5. The conditions differ, so neither selector is a
! subset of the other and `a` is tested first.
! CHECK-LABEL: func.func @_QPtest_distinct_conditions(
! CHECK-SAME:    %[[ARG0:[^,]*]]: !fir.ref<!fir.logical<4>>
! CHECK-SAME:    %[[ARG1:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECLA:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[DECLB:.*]]:2 = hlfir.declare %[[ARG1]]
! CHECK:         %[[LOADA:.*]] = fir.load %[[DECLA]]#0
! CHECK:         %[[CONDA:.*]] = fir.convert %[[LOADA]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[CONDA]] {
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK:           %[[LOADB:.*]] = fir.load %[[DECLB]]#0
! CHECK:           %[[CONDB:.*]] = fir.convert %[[LOADB]] : (!fir.logical<4>) -> i1
! CHECK:           fir.if %[[CONDB]] {
! CHECK-NEXT:        omp.taskwait
! CHECK:         return
subroutine test_distinct_conditions(a, b)
  logical, intent(in) :: a, b
  !$omp metadirective &
  !$omp & when(user={condition(a)}, &
  !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
  !$omp & when(user={condition(b)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm)}: taskwait)
end subroutine

! All three score 5. The first is a strict subset of the third, which ties with
! the second, so `b` is tested first and TASKYIELD is never selected.
! CHECK-LABEL: func.func @_QPtest_distinct_conditions_three_way(
! CHECK-SAME:    %[[ARG0:[^,]*]]: !fir.ref<!fir.logical<4>>
! CHECK-SAME:    %[[ARG1:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECLA:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[DECLB:.*]]:2 = hlfir.declare %[[ARG1]]
! CHECK-NOT:     omp.taskyield
! CHECK:         %[[LOADB:.*]] = fir.load %[[DECLB]]#0
! CHECK:         %[[CONDB:.*]] = fir.convert %[[LOADB]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[CONDB]] {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    } else {
! CHECK-NOT:       omp.taskyield
! CHECK:           %[[LOADA:.*]] = fir.load %[[DECLA]]#0
! CHECK:           %[[CONDA:.*]] = fir.convert %[[LOADA]] : (!fir.logical<4>) -> i1
! CHECK:           fir.if %[[CONDA]] {
! CHECK-NEXT:        omp.barrier
! CHECK-NOT:     omp.taskyield
! CHECK:         return
subroutine test_distinct_conditions_three_way(a, b)
  logical, intent(in) :: a, b
  !$omp metadirective &
  !$omp & when(user={condition(a)}, &
  !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
  !$omp & when(user={condition(b)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm)}: taskwait) &
  !$omp & when(user={condition(a)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm)}: barrier)
end subroutine

! With the same condition, the first selector is a strict subset of the second.
! CHECK-LABEL: func.func @_QPtest_same_condition(
! CHECK:         fir.if
! CHECK-NEXT:      omp.taskwait
! CHECK-NOT:     omp.taskyield
! CHECK:         return
subroutine test_same_condition(a)
  logical, intent(in) :: a
  !$omp metadirective &
  !$omp & when(user={condition(a)}, &
  !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
  !$omp & when(user={condition(a)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm)}: taskwait)
end subroutine

! Outer parentheses don't change the condition.
! CHECK-LABEL: func.func @_QPtest_parenthesized_condition(
! CHECK:         fir.if
! CHECK-NEXT:      omp.taskwait
! CHECK-NOT:     omp.taskyield
! CHECK:         return
subroutine test_parenthesized_condition(a)
  logical, intent(in) :: a
  !$omp metadirective &
  !$omp & when(user={condition((a))}, &
  !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
  !$omp & when(user={condition(a)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm)}: taskwait)
end subroutine

! Only parentheses are ignored, so `v .and. v` is a different condition from
! `v` and is tested first. `v` is VOLATILE, so it's still tested when
! `v .and. v` is false.
! CHECK-LABEL: func.func @_QPtest_repeated_volatile_condition(
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare
! CHECK:         %[[LOAD1:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[LOAD2:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[AND:.*]] = fir.logical_and %[[LOAD1]], %[[LOAD2]]
! CHECK:         %[[COND:.*]] = fir.convert %[[AND]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    } else {
! CHECK-NEXT:      fir.load %[[DECL]]#0
! CHECK-NEXT:    }
! CHECK-NEXT:    return
subroutine test_repeated_volatile_condition(v)
  logical, volatile :: v
  !$omp metadirective &
  !$omp & when(user={condition(v .and. v)}: taskwait) &
  !$omp & when(user={condition(v)}, implementation={vendor(llvm)}:)
end subroutine

! `a .and. a` is also tested first. It's false only when `a` is, so `a` isn't
! tested again.
! CHECK-LABEL: func.func @_QPtest_repeated_condition(
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare
! CHECK:         %[[LOAD1:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[LOAD2:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[AND:.*]] = fir.logical_and %[[LOAD1]], %[[LOAD2]]
! CHECK:         %[[COND:.*]] = fir.convert %[[AND]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    } else {
! CHECK-NEXT:    }
! CHECK-NEXT:    return
subroutine test_repeated_condition(a)
  logical, intent(in) :: a
  !$omp metadirective &
  !$omp & when(user={condition(a .and. a)}: taskwait) &
  !$omp & when(user={condition(a)}, implementation={vendor(llvm)}:)
end subroutine

! Under match_none, both candidates score 3 and `a` is tested first.
! CHECK-LABEL: func.func @_QPtest_distinct_conditions_match_none(
! CHECK-SAME:    %[[ARG0:[^,]*]]: !fir.ref<!fir.logical<4>>
! CHECK-SAME:    %[[ARG1:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECLA:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[DECLB:.*]]:2 = hlfir.declare %[[ARG1]]
! CHECK:         %[[LOADA:.*]] = fir.load %[[DECLA]]#0
! CHECK:         %[[CONDA:.*]] = fir.convert %[[LOADA]] : (!fir.logical<4>) -> i1
! CHECK:         %[[NOTA:.*]] = arith.xori %[[CONDA]]
! CHECK:         fir.if %[[NOTA]] {
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK:           %[[LOADB:.*]] = fir.load %[[DECLB]]#0
! CHECK:           %[[CONDB:.*]] = fir.convert %[[LOADB]] : (!fir.logical<4>) -> i1
! CHECK:           %[[TRUEB:.*]] = arith.constant true
! CHECK:           %[[NOTB:.*]] = arith.xori %[[CONDB]], %[[TRUEB]] : i1
! CHECK:           fir.if %[[NOTB]] {
! CHECK-NEXT:        omp.taskwait
! CHECK:         return
subroutine test_distinct_conditions_match_none(a, b)
  logical, intent(in) :: a, b
  !$omp metadirective &
  !$omp & when(user={condition(score(2): a)}, &
  !$omp &      implementation={extension(match_none)}: taskyield) &
  !$omp & when(user={condition(b)}, device={arch(nvptx)}, &
  !$omp &      implementation={extension(match_none)}: taskwait)
end subroutine

! Under match_any, the first WHEN also matches through `vendor(llvm)` when `a` is
! false. Both score 3 and the conditions differ, so TASKYIELD is always selected.
! CHECK-LABEL: func.func @_QPtest_distinct_conditions_match_any(
! CHECK-NOT:     {{fir.if|omp.taskwait}}
! CHECK:         omp.taskyield
! CHECK-NOT:     {{fir.if|omp.taskwait}}
! CHECK:         return
subroutine test_distinct_conditions_match_any(a, b)
  logical, intent(in) :: a, b
  !$omp metadirective &
  !$omp & when(user={condition(a)}, &
  !$omp &      implementation={vendor(score(2): llvm), extension(match_any)}: &
  !$omp &      taskyield) &
  !$omp & when(user={condition(b)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(1): llvm), extension(match_any)}: &
  !$omp &      taskwait)
end subroutine

! A constant condition is different from a runtime condition.
! CHECK-LABEL: func.func @_QPtest_constant_and_runtime_conditions_match_any(
! CHECK-NOT:     {{fir.if|omp.taskwait}}
! CHECK:         omp.taskyield
! CHECK-NOT:     {{fir.if|omp.taskwait}}
! CHECK:         return
subroutine test_constant_and_runtime_conditions_match_any(b)
  logical, intent(in) :: b
  !$omp metadirective &
  !$omp & when(user={condition(.true.)}, &
  !$omp &      implementation={vendor(score(2): llvm), extension(match_any)}: &
  !$omp &      taskyield) &
  !$omp & when(user={condition(b)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(1): llvm), extension(match_any)}: &
  !$omp &      taskwait)
end subroutine

! Both WHEN clauses score 1. A runtime condition is also different from a
! constant condition when it comes first, so the first selector isn't a strict
! subset of the second and `x` is tested first.
! CHECK-LABEL: func.func @_QPtest_runtime_then_constant_conditions(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    }
! CHECK-NEXT:    return
subroutine test_runtime_then_constant_conditions(x)
  logical, intent(in) :: x
  !$omp metadirective &
  !$omp & when(user={condition(x)}: taskyield) &
  !$omp & when(user={condition(.true.)}, &
  !$omp &      implementation={vendor(llvm)}: taskwait)
end subroutine

! The first and third WHEN clauses are identical, so the first wins the tie, also
! through `vendor(llvm)` when `a` is false.
! CHECK-LABEL: func.func @_QPtest_same_condition_match_any(
! CHECK-NOT:     {{fir.if|omp.taskwait|omp.barrier}}
! CHECK:         omp.taskyield
! CHECK-NOT:     {{fir.if|omp.taskwait|omp.barrier}}
! CHECK:         return
subroutine test_same_condition_match_any(a)
  logical, intent(in) :: a
  !$omp metadirective &
  !$omp & when(user={condition(a)}, &
  !$omp &      implementation={vendor(score(2): llvm), extension(match_any)}: &
  !$omp &      taskyield) &
  !$omp & when(user={condition(command_argument_count() > 0)}, &
  !$omp &      implementation={vendor(score(2): llvm)}: taskwait) &
  !$omp & when(user={condition(a)}, &
  !$omp &      implementation={vendor(score(2): llvm), extension(match_any)}: &
  !$omp &      barrier)
end subroutine

! Both WHEN clauses score 3. The second also matches through `vendor(llvm)` when
! `a` is false, and its selector still includes the condition, so the first is
! its strict subset and TASKYIELD is always selected.
! CHECK-LABEL: func.func @_QPtest_unconditional_and_runtime_condition_match_any(
! CHECK-NOT:     {{fir.if|omp.taskwait}}
! CHECK:         omp.taskyield
! CHECK-NOT:     {{fir.if|omp.taskwait}}
! CHECK:         return
subroutine test_unconditional_and_runtime_condition_match_any(a)
  logical, intent(in) :: a
  !$omp metadirective &
  !$omp & when(implementation={vendor(score(2): llvm), extension(match_any)}: &
  !$omp &      taskwait) &
  !$omp & when(user={condition(a)}, &
  !$omp &      implementation={vendor(score(2): llvm), extension(match_any)}: &
  !$omp &      taskyield)
end subroutine

! Both WHEN clauses score 5, and the second adds `kind(host)` to the same
! condition but omits its directive. The first selector is a strict subset of
! the second whether `a` is true or false, when the first still matches through
! `vendor(llvm)`, so nothing is selected.
! CHECK-LABEL: func.func @_QPtest_omitted_directive_match_any(
! CHECK-NOT:     {{fir.if|omp.taskwait}}
! CHECK:         return
subroutine test_omitted_directive_match_any(a)
  logical, intent(in) :: a
  !$omp metadirective &
  !$omp & when(user={condition(a)}, &
  !$omp &      implementation={vendor(score(4): llvm), extension(match_any)}: &
  !$omp &      taskwait) &
  !$omp & when(user={condition(a)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm), extension(match_any)}:)
end subroutine

! Under match_any, the first WHEN clause also matches through `vendor(llvm)` when
! `flag` is false. Its selector includes the condition, so the BARRIER selector
! is a strict subset of it and nothing is selected, as with an explicit NOTHING.
! CHECK-LABEL: func.func @_QPtest_omitted_directive_match_any_unconditional(
! CHECK-NOT:     {{fir.if|omp.barrier}}
! CHECK:         return
subroutine test_omitted_directive_match_any_unconditional(flag)
  logical, intent(in) :: flag
  !$omp metadirective &
  !$omp & when(implementation={vendor(llvm), extension(match_any)}, &
  !$omp &      user={condition(flag)}:) &
  !$omp & when(implementation={vendor(llvm), extension(match_any)}: barrier)
end subroutine

! All three WHEN clauses score 1. The third omits its directive but keeps its
! condition, so the first selector is a strict subset of it. The second is
! explicit, so it wins the tie with the third, and TASKWAIT is always selected.
! CHECK-LABEL: func.func @_QPtest_omitted_directive_keeps_condition(
! CHECK-NOT:     {{fir.if|omp.taskyield}}
! CHECK:         omp.taskwait
! CHECK-NOT:     {{fir.if|omp.taskyield}}
! CHECK:         return
subroutine test_omitted_directive_keeps_condition(b)
  logical, intent(in) :: b
  !$omp metadirective &
  !$omp & when(user={condition(b)}: taskyield) &
  !$omp & when(user={condition(.true.)}, implementation={vendor(llvm)}: &
  !$omp &      taskwait) &
  !$omp & when(user={condition(b)}, implementation={vendor(llvm)}:)
end subroutine

! All three WHEN clauses score 1. Under match_none, the third requires `a` to be
! false, so the first selector isn't a strict subset of it. TASKYIELD is
! selected when `a` is true and TASKWAIT otherwise, as with an explicit NOTHING.
! CHECK-LABEL: func.func @_QPtest_omitted_directive_match_none(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    }
! CHECK-NEXT:    return
subroutine test_omitted_directive_match_none(a)
  logical, intent(in) :: a
  !$omp metadirective &
  !$omp & when(user={condition(a)}: taskyield) &
  !$omp & when(implementation={vendor(llvm)}: taskwait) &
  !$omp & when(user={condition(a)}, implementation={extension(match_none)}:)
end subroutine

! All three WHEN clauses score 1. Under match_any, the third applies through
! `b` despite `vendor(gnu)`, and the first selector is a strict subset of it.
! The second is explicit, so it wins the tie with the third, and TASKWAIT is
! always selected, as with an explicit NOTHING.
! CHECK-LABEL: func.func @_QPtest_omitted_directive_match_any_inapplicable(
! CHECK-NOT:     {{fir.if|omp.taskyield}}
! CHECK:         omp.taskwait
! CHECK-NOT:     {{fir.if|omp.taskyield}}
! CHECK:         return
subroutine test_omitted_directive_match_any_inapplicable(b)
  logical, intent(in) :: b
  !$omp metadirective &
  !$omp & when(user={condition(b)}: taskyield) &
  !$omp & when(user={condition(.true.)}, implementation={vendor(llvm)}: &
  !$omp &      taskwait) &
  !$omp & when(user={condition(b)}, &
  !$omp &      implementation={vendor(gnu), extension(match_any)}:)
end subroutine

! The second WHEN clause omits its directive but keeps its condition's score,
! so it scores 6 against 5 and nothing is selected when `b` is true. Otherwise
! both score 5 with different conditions, and TASKWAIT is selected.
! CHECK-LABEL: func.func @_QPtest_omitted_directive_condition_score(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:    } else {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    }
! CHECK-NEXT:    return
subroutine test_omitted_directive_condition_score(b)
  logical, intent(in) :: b
  !$omp metadirective &
  !$omp & when(user={condition(.not. b)}, &
  !$omp &      implementation={vendor(score(4): llvm), extension(match_any)}: &
  !$omp &      taskwait) &
  !$omp & when(user={condition(score(1): b)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm), extension(match_any)}:)
end subroutine

! Without match_any, the omitted directive also keeps its condition's score, so
! it scores 3 against 2 and nothing is selected when `b` is true.
! CHECK-LABEL: func.func @_QPtest_omitted_directive_plain_condition_score(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK:         %[[LOAD:.*]] = fir.load %[[DECL]]#0
! CHECK:         %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:    } else {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    }
! CHECK-NEXT:    return
subroutine test_omitted_directive_plain_condition_score(b)
  logical, intent(in) :: b
  !$omp metadirective &
  !$omp & when(implementation={vendor(score(1): llvm)}: taskwait) &
  !$omp & when(user={condition(score(2): b)}:)
end subroutine

! Both WHEN clauses score 5, and the second also matches through `vendor(llvm)`
! when `a` is false. The ISA names differ, so neither selector is a strict
! subset of the other and TASKWAIT is always selected.
! CHECK-LABEL: func.func @_QPtest_isa_names_match_any(
! CHECK-NOT:     {{fir.if|omp.taskyield}}
! CHECK:         omp.taskwait
! CHECK-NOT:     {{fir.if|omp.taskyield}}
! CHECK:         return
subroutine test_isa_names_match_any(a)
  logical, intent(in) :: a
  !$omp metadirective &
  !$omp & when(device={isa("sse4")}, &
  !$omp &      implementation={vendor(llvm), extension(match_any)}: taskwait) &
  !$omp & when(user={condition(a)}, device={isa("avx")}, &
  !$omp &      implementation={vendor(llvm), extension(match_any)}: taskyield)
end subroutine

! Constant conditions are compared by truth value, whatever their kind.
! CHECK-LABEL: func.func @_QPtest_constant_condition_kinds(
! CHECK-NOT:     omp.taskyield
! CHECK:         omp.taskwait
! CHECK-NOT:     omp.taskyield
! CHECK:         return
subroutine test_constant_condition_kinds()
  !$omp metadirective &
  !$omp & when(user={condition(.true._8)}, &
  !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
  !$omp & when(user={condition(.true._4)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm)}: taskwait)
end subroutine

! A false constant of any kind makes the third WHEN clause inapplicable, so the
! first two tie and TASKYIELD is selected.
! CHECK-LABEL: func.func @_QPtest_false_constant_condition_kind(
! CHECK-NOT:     {{fir.if|omp.taskwait|omp.barrier}}
! CHECK:         omp.taskyield
! CHECK-NOT:     {{fir.if|omp.taskwait|omp.barrier}}
! CHECK:         return
subroutine test_false_constant_condition_kind(b)
  logical, intent(in) :: b
  !$omp metadirective &
  !$omp & when(device={kind(host)}, implementation={vendor(score(3): llvm)}: &
  !$omp &      taskyield) &
  !$omp & when(user={condition(b)}, implementation={vendor(score(4): llvm)}: &
  !$omp &      taskwait) &
  !$omp & when(user={condition(.false._8)}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm)}: barrier)
end subroutine

! Calls to intrinsics without arguments are evaluated at runtime.
! CHECK-LABEL: func.func @_QPtest_intrinsic_call_conditions(
! CHECK:         arith.cmpi sgt, %{{.*}}, %c0
! CHECK:         fir.if
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK:           arith.cmpi sgt, %{{.*}}, %c1
! CHECK:           fir.if
! CHECK-NEXT:        omp.taskwait
! CHECK:         return
subroutine test_intrinsic_call_conditions()
  !$omp metadirective &
  !$omp & when(user={condition(command_argument_count() > 0)}, &
  !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
  !$omp & when(user={condition(command_argument_count() > 1)}, &
  !$omp &      device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm)}: taskwait)
end subroutine

module metadirective_user_a
contains
  logical function predicate()
    predicate = .true.
  end function
  logical function invoke(p)
    interface
      logical function p()
      end function
    end interface
    invoke = p()
  end function
end module

module metadirective_user_b
contains
  logical function predicate()
    predicate = .false.
  end function
end module

! The conditions pass different procedures with the same name, so `a` is
! tested first.
! CHECK-LABEL: func.func @_QPtest_same_name_conditions(
! CHECK:         fir.address_of(@_QMmetadirective_user_aPpredicate)
! CHECK:         fir.if
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK:           fir.address_of(@_QMmetadirective_user_bPpredicate)
! CHECK:           fir.if
! CHECK-NEXT:        omp.taskwait
! CHECK:         return
subroutine test_same_name_conditions()
  use metadirective_user_a, only: a => predicate, invoke
  use metadirective_user_b, only: b => predicate
  !$omp metadirective &
  !$omp & when(user={condition(invoke(a))}, &
  !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
  !$omp & when(user={condition(invoke(b))}, device={kind(host)}, &
  !$omp &      implementation={vendor(score(3): llvm)}: taskwait)
end subroutine

! `a` and `b` are the first dummy arguments of different procedures, but they
! are different variables, so `a` is tested first.
! CHECK-LABEL: func.func private @_QFtest_host_dummy_conditionsPinner(
! CHECK-SAME:    %[[ARG0:[^,]*]]: !fir.ref<!fir.logical<4>>
! CHECK:         %[[A:.*]]:2 = hlfir.declare {{.*}}"_QFtest_host_dummy_conditionsEa"
! CHECK:         %[[B:.*]]:2 = hlfir.declare %[[ARG0]] {{.*}}"_QFtest_host_dummy_conditionsFinnerEb"
! CHECK:         %[[LOADA:.*]] = fir.load %[[A]]#0
! CHECK:         %[[CONDA:.*]] = fir.convert %[[LOADA]]
! CHECK:         fir.if %[[CONDA]] {
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK:           %[[LOADB:.*]] = fir.load %[[B]]#0
! CHECK:           %[[CONDB:.*]] = fir.convert %[[LOADB]]
! CHECK:           fir.if %[[CONDB]] {
! CHECK-NEXT:        omp.taskwait
! CHECK:         return
subroutine test_host_dummy_conditions(a)
  logical, intent(in) :: a
  call inner(a)
contains
  subroutine inner(b)
    logical, intent(in) :: b
    !$omp metadirective &
    !$omp & when(user={condition(a)}, &
    !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
    !$omp & when(user={condition(b)}, device={kind(host)}, &
    !$omp &      implementation={vendor(score(3): llvm)}: taskwait)
  end subroutine
end subroutine

! `a .and. b` is not the same condition as `a`, so it is tested first.
! CHECK-LABEL: func.func private @_QFtest_host_dummy_and_conditionPinner(
! CHECK:         %[[A:.*]]:2 = hlfir.declare {{.*}}"_QFtest_host_dummy_and_conditionEa"
! CHECK:         fir.logical_and
! CHECK:         fir.if
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK:           %[[LOADA:.*]] = fir.load %[[A]]#0
! CHECK:           %[[CONDA:.*]] = fir.convert %[[LOADA]]
! CHECK:           fir.if %[[CONDA]] {
! CHECK-NEXT:        omp.taskwait
! CHECK:         return
subroutine test_host_dummy_and_condition(a)
  logical, intent(in) :: a
  call inner(a)
contains
  subroutine inner(b)
    logical, intent(in) :: b
    !$omp metadirective &
    !$omp & when(user={condition(a .and. b)}, &
    !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
    !$omp & when(user={condition(a)}, device={kind(host)}, &
    !$omp &      implementation={vendor(score(3): llvm)}: taskwait)
  end subroutine
end subroutine

! The array constructors have lengths from different dummy arguments.
! CHECK-LABEL: func.func private @_QFtest_host_dummy_lengthsPinner(
! CHECK-SAME:    %[[ARG0:[^,]*]]: !fir.ref<i32>
! CHECK:         %[[M:.*]]:2 = hlfir.declare %[[ARG0]] {{.*}}"_QFtest_host_dummy_lengthsFinnerEm"
! CHECK:         fir.if
! CHECK-NEXT:      omp.taskyield
! CHECK-NEXT:    } else {
! CHECK:           fir.load %[[M]]#0
! CHECK:           %[[CMPM:.*]] = hlfir.cmpchar eq
! CHECK:           fir.if %[[CMPM]] {
! CHECK-NEXT:        omp.taskwait
! CHECK:         return
subroutine test_host_dummy_lengths(n)
  integer, intent(in) :: n
  call inner(n)
contains
  subroutine inner(m)
    integer, intent(in) :: m
    !$omp metadirective &
    !$omp & when(user={condition(maxval([character(len=n)::]) == '')}, &
    !$omp &      implementation={vendor(score(4): llvm)}: taskyield) &
    !$omp & when(user={condition(maxval([character(len=m)::]) == '')}, &
    !$omp &      device={kind(host)}, &
    !$omp &      implementation={vendor(score(3): llvm)}: taskwait)
  end subroutine
end subroutine

! `real(z)` and `aimag(z)` are different conditions, so the first selector isn't
! a strict subset of the second, and TASKWAIT is selected when `real(z) > 0.0`.
! CHECK-LABEL: func.func @_QPtest_complex_part_conditions(
! CHECK:         %[[Z:.*]] = fir.load
! CHECK:         %[[RE:.*]] = fir.extract_value %[[Z]], [0 : index]
! CHECK:         %[[COND:.*]] = arith.cmpf ogt, %[[RE]]
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    } else {
! CHECK-NEXT:    }
! CHECK-NEXT:    return
subroutine test_complex_part_conditions(z)
  complex, intent(in) :: z
  !$omp metadirective &
  !$omp & when(user={condition(real(z) > 0.0)}: taskwait) &
  !$omp & when(user={condition(aimag(z) > 0.0)}, &
  !$omp &      implementation={vendor(llvm)}:)
end subroutine

! `a` and `b` have the same values but different lower bounds, so the conditions
! differ and `lbound(a, dim=d) >= 0` is tested first.
! CHECK-LABEL: func.func @_QPtest_lbound_conditions(
! CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<i32>
! CHECK:         %[[D:.*]]:2 = hlfir.declare %[[ARG0]]
! CHECK-NOT:     fir.if
! CHECK:         %[[C0:.*]] = arith.constant 0 : index
! CHECK:         %[[LOADD:.*]] = fir.load %[[D]]#0 : !fir.ref<i32>
! CHECK:         %[[SH:.*]] = fir.shape_shift %[[C0]], %{{.*}} : (index, index) -> !fir.shapeshift<1>
! CHECK:         %[[BOX:.*]] = fir.embox %{{.*}}(%[[SH]])
! CHECK:         %[[BCONV:.*]] = fir.convert %[[BOX]] : (!fir.box<!fir.array<2xi32>>) -> !fir.box<none>
! CHECK:         %[[LB:.*]] = fir.call @_FortranALboundDim(%[[BCONV]], %[[LOADD]],
! CHECK:         %[[LB32:.*]] = fir.convert %[[LB]] : (i64) -> i32
! CHECK:         %[[C0_I32:.*]] = arith.constant 0 : i32
! CHECK:         %[[COND:.*]] = arith.cmpi sge, %[[LB32]], %[[C0_I32]] : i32
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    } else {
! CHECK-NOT:       omp.
! CHECK:         return
subroutine test_lbound_conditions(d)
  integer, intent(in) :: d
  integer, parameter :: a(0:1) = [1, 2]
  integer, parameter :: b(2:3) = [1, 2]
  !$omp metadirective &
  !$omp & when(user={condition(lbound(a, dim=d) >= 0)}: taskwait) &
  !$omp & when(user={condition(lbound(b, dim=d) >= 0)}, &
  !$omp &      implementation={vendor(llvm)}:)
end subroutine

! The same named constant has the same lower bounds, so the first selector is a
! strict subset of the second and TASKWAIT is tested first.
! CHECK-LABEL: func.func @_QPtest_same_lbound_condition(
! CHECK:         fir.call @_FortranALboundDim
! CHECK:         %[[COND:.*]] = arith.cmpi sge
! CHECK:         fir.if %[[COND]] {
! CHECK-NEXT:      omp.taskwait
! CHECK-NEXT:    } else {
subroutine test_same_lbound_condition(d)
  integer, intent(in) :: d
  integer, parameter :: a(0:1) = [1, 2]
  !$omp metadirective &
  !$omp & when(user={condition(lbound(a, dim=d) >= 0)}: taskyield) &
  !$omp & when(user={condition(lbound(a, dim=d) >= 0)}, &
  !$omp &      implementation={vendor(llvm)}: taskwait)
end subroutine
