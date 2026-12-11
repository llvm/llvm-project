! Test lowering of conditional arguments (F2023 R1526 to R1528) whose
! consequent-args are scalars of numeric or logical type.
! RUN: %flang_fc1 -emit-hlfir -o - %s | FileCheck %s

module m
  implicit none
  interface
    subroutine takes_int(x)
      integer, intent(in) :: x
    end subroutine
    subroutine takes_int_inout(x)
      integer, intent(inout) :: x
    end subroutine
    subroutine takes_optional_int(x)
      integer, intent(in), optional :: x
    end subroutine
    subroutine takes_int_value(x)
      integer, value :: x
    end subroutine
    subroutine takes_int_array(x)
      integer, intent(in) :: x(2)
    end subroutine
    integer function int_func(x)
      integer, intent(in) :: x
    end function
  end interface
end module

module enum_m
  implicit none
  enumeration type :: color
    enumerator :: red, green, blue
  end enumeration type
end module

! The chain yields the address of the chosen variable. The address is declared,
! so that later passes can tell that it can't be absent, and passed as is.
! CHECK-LABEL: func.func @_QPtest_simple_intent_in(
! CHECK-SAME:    %[[FLAG:.*]]: !fir.ref<!fir.logical<4>> {fir.bindc_name = "flag"},
! CHECK-SAME:    %[[X:.*]]: !fir.ref<i32> {fir.bindc_name = "x"},
! CHECK-SAME:    %[[Y:.*]]: !fir.ref<i32> {fir.bindc_name = "y"})
subroutine test_simple_intent_in(flag, x, y)
  use m
  logical :: flag
  integer :: x, y
  ! CHECK-DAG: %[[FLAG_DECL:.*]]:2 = hlfir.declare %[[FLAG]]
  ! CHECK-DAG: %[[X_DECL:.*]]:2 = hlfir.declare %[[X]]
  ! CHECK-DAG: %[[Y_DECL:.*]]:2 = hlfir.declare %[[Y]]

  call takes_int((flag ? x : y))
  ! CHECK: %[[FLAG_LOAD:.*]] = fir.load %[[FLAG_DECL]]#0
  ! CHECK: %[[COND:.*]] = fir.convert %[[FLAG_LOAD]] : (!fir.logical<4>) -> i1
  ! CHECK: %[[ADDR:.*]] = fir.if %[[COND]] -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[X_DECL]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   fir.result %[[Y_DECL]]#0 : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPtakes_int(%[[VAR]]#0)
end subroutine

! .NIL. makes the chain yield a presence flag too, which guards the
! preparation of the OPTIONAL dummy argument. The chosen address may be absent,
! so its declaration has the OPTIONAL attribute.
! CHECK-LABEL: func.func @_QPtest_nil_optional(
subroutine test_nil_optional(flag, x)
  use m
  logical :: flag
  integer :: x
  ! CHECK: %[[X:.*]]:2 = hlfir.declare {{.*}}test_nil_optionalEx"

  call takes_optional_int((flag ? x : .NIL.))
  ! CHECK: %[[RES:.*]]:2 = fir.if %{{.*}} -> (!fir.ref<i32>, i1) {
  ! CHECK:   %[[TRUE:.*]] = arith.constant true
  ! CHECK:   fir.result %[[X]]#0, %[[TRUE]] : !fir.ref<i32>, i1
  ! CHECK: } else {
  ! CHECK:   %[[ABSENT:.*]] = fir.absent !fir.ref<i32>
  ! CHECK:   %[[FALSE:.*]] = arith.constant false
  ! CHECK:   fir.result %[[ABSENT]], %[[FALSE]] : !fir.ref<i32>, i1
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[RES]]#0 uniq_name(".cond.arg") fortran_attrs<optional>
  ! CHECK: %[[ARG:.*]] = fir.if %[[RES]]#1 -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[VAR]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   %[[ABSENT_ARG:.*]] = fir.absent !fir.ref<i32>
  ! CHECK:   fir.result %[[ABSENT_ARG]] : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: fir.call @_QPtakes_optional_int(%[[ARG]])
end subroutine

! Each condition after the first is evaluated in the else region of the
! previous one.
! CHECK-LABEL: func.func @_QPtest_multi_branch(
subroutine test_multi_branch(f1, f2, x, y, z)
  use m
  logical :: f1, f2
  integer :: x, y, z
  ! CHECK-DAG: %[[F1:.*]]:2 = hlfir.declare {{.*}}test_multi_branchEf1"
  ! CHECK-DAG: %[[F2:.*]]:2 = hlfir.declare {{.*}}test_multi_branchEf2"
  ! CHECK-DAG: %[[X:.*]]:2 = hlfir.declare {{.*}}test_multi_branchEx"
  ! CHECK-DAG: %[[Y:.*]]:2 = hlfir.declare {{.*}}test_multi_branchEy"
  ! CHECK-DAG: %[[Z:.*]]:2 = hlfir.declare {{.*}}test_multi_branchEz"

  call takes_int((f1 ? x : f2 ? y : z))
  ! CHECK: %[[F1_LOAD:.*]] = fir.load %[[F1]]#0
  ! CHECK: %[[COND1:.*]] = fir.convert %[[F1_LOAD]] : (!fir.logical<4>) -> i1
  ! CHECK: %[[ADDR:.*]] = fir.if %[[COND1]] -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[X]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   %[[F2_LOAD:.*]] = fir.load %[[F2]]#0
  ! CHECK:   %[[COND2:.*]] = fir.convert %[[F2_LOAD]] : (!fir.logical<4>) -> i1
  ! CHECK:   %[[INNER:.*]] = fir.if %[[COND2]] -> (!fir.ref<i32>) {
  ! CHECK:     fir.result %[[Y]]#0 : !fir.ref<i32>
  ! CHECK:   } else {
  ! CHECK:     fir.result %[[Z]]#0 : !fir.ref<i32>
  ! CHECK:   }
  ! CHECK:   fir.result %[[INNER]] : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPtakes_int(%[[VAR]]#0)
end subroutine

! An INTENT(INOUT) dummy argument is associated with the chosen variable
! itself, not with a copy.
! CHECK-LABEL: func.func @_QPtest_intent_inout(
subroutine test_intent_inout(flag, x, y)
  use m
  logical :: flag
  integer :: x, y
  ! CHECK-DAG: %[[X:.*]]:2 = hlfir.declare {{.*}}test_intent_inoutEx"
  ! CHECK-DAG: %[[Y:.*]]:2 = hlfir.declare {{.*}}test_intent_inoutEy"

  call takes_int_inout((flag ? x : y))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[X]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   fir.result %[[Y]]#0 : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPtakes_int_inout(%[[VAR]]#0)
end subroutine

! An expression consequent-arg is evaluated in its region and stored to a
! temporary.
! CHECK-LABEL: func.func @_QPtest_expression(
subroutine test_expression(flag, x, y)
  use m
  logical :: flag
  integer :: x, y
  ! CHECK-DAG: %[[TMP:.*]] = fir.alloca i32 {{.*}}.cond.arg.tmp
  ! CHECK-DAG: %[[X:.*]]:2 = hlfir.declare {{.*}}test_expressionEx"
  ! CHECK-DAG: %[[Y:.*]]:2 = hlfir.declare {{.*}}test_expressionEy"

  call takes_int((flag ? x + 1 : y))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   %[[X_LOAD:.*]] = fir.load %[[X]]#0 : !fir.ref<i32>
  ! CHECK:   %[[SUM:.*]] = arith.addi %[[X_LOAD]], %{{.*}} : i32
  ! CHECK:   fir.store %[[SUM]] to %[[TMP]] : !fir.ref<i32>
  ! CHECK:   fir.result %[[TMP]] : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   fir.result %[[Y]]#0 : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPtakes_int(%[[VAR]]#0)
end subroutine

! The temporary that a consequent-arg needs is cleaned up in its region.
! CHECK-LABEL: func.func @_QPtest_cleanup(
subroutine test_cleanup(flag, x, y)
  use m
  logical :: flag
  integer :: x, y
  ! CHECK-DAG: %[[TMP:.*]] = fir.alloca i32 {{.*}}.cond.arg.tmp
  ! CHECK-DAG: %[[Y:.*]]:2 = hlfir.declare {{.*}}test_cleanupEy"

  call takes_int((flag ? int_func(x + 1) : y))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   %[[ASSOC:.*]]:3 = hlfir.associate %{{.*}} {adapt.valuebyref}
  ! CHECK:   %[[CALL:.*]] = fir.call @_QPint_func(%[[ASSOC]]#0)
  ! CHECK:   fir.store %[[CALL]] to %[[TMP]] : !fir.ref<i32>
  ! CHECK:   hlfir.end_associate %[[ASSOC]]#1, %[[ASSOC]]#2 : !fir.ref<i32>, i1
  ! CHECK:   fir.result %[[TMP]] : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   fir.result %[[Y]]#0 : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPtakes_int(%[[VAR]]#0)
end subroutine

! A subobject of a named constant isn't a variable, but lowering keeps the
! constant in memory. Its address is passed, as for a plain actual argument:
! an array dummy argument is sequence associated with the element and those
! that follow it (F2023 15.5.2.12).
! CHECK-LABEL: func.func @_QPtest_named_constant_element(
subroutine test_named_constant_element(flag, i, y)
  use m
  logical :: flag
  integer :: i, y(2)
  integer, parameter :: c(3) = [1, 2, 3]
  ! CHECK-DAG: %[[C:.*]]:2 = hlfir.declare {{.*}}test_named_constant_elementECc"
  ! CHECK-DAG: %[[Y:.*]]:2 = hlfir.declare {{.*}}test_named_constant_elementEy"

  call takes_int_array((flag ? c(i) : y(1)))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   %[[C_ELEMENT:.*]] = hlfir.designate %[[C]]#0 (%{{.*}})
  ! CHECK:   fir.result %[[C_ELEMENT]] : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   %[[Y_ELEMENT:.*]] = hlfir.designate %[[Y]]#0 (%{{.*}})
  ! CHECK:   fir.result %[[Y_ELEMENT]] : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: %[[ARRAY:.*]] = fir.convert %[[VAR]]#0 : (!fir.ref<i32>) -> !fir.ref<!fir.array<2xi32>>
  ! CHECK: fir.call @_QPtakes_int_array(%[[ARRAY]])
end subroutine

! A consequent-arg that is an OPTIONAL dummy argument of the caller may be
! absent (F2023 15.5.2.13 p4), so its presence is tested.
! CHECK-LABEL: func.func @_QPtest_optional_consequent_arg(
subroutine test_optional_consequent_arg(flag, opt, y)
  use m
  logical :: flag
  integer, optional :: opt
  integer :: y
  ! CHECK-DAG: %[[OPT:.*]]:2 = hlfir.declare {{.*}}test_optional_consequent_argEopt"
  ! CHECK-DAG: %[[Y:.*]]:2 = hlfir.declare {{.*}}test_optional_consequent_argEy"

  call takes_optional_int((flag ? opt : y))
  ! CHECK: %[[RES:.*]]:2 = fir.if %{{.*}} -> (!fir.ref<i32>, i1) {
  ! CHECK:   %[[IS_PRESENT:.*]] = fir.is_present %[[OPT]]#0 : (!fir.ref<i32>) -> i1
  ! CHECK:   fir.result %[[OPT]]#0, %[[IS_PRESENT]] : !fir.ref<i32>, i1
  ! CHECK: } else {
  ! CHECK:   %[[TRUE:.*]] = arith.constant true
  ! CHECK:   fir.result %[[Y]]#0, %[[TRUE]] : !fir.ref<i32>, i1
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[RES]]#0 uniq_name(".cond.arg") fortran_attrs<optional>
  ! CHECK: %[[ARG:.*]] = fir.if %[[RES]]#1 -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[VAR]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   %[[ABSENT:.*]] = fir.absent !fir.ref<i32>
  ! CHECK:   fir.result %[[ABSENT]] : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: fir.call @_QPtakes_optional_int(%[[ARG]])

  ! The dummy argument isn't OPTIONAL: no presence flag.
  call takes_int((flag ? opt : y))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[OPT]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   fir.result %[[Y]]#0 : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPtakes_int(%[[VAR]]#0)
end subroutine

! CHECK-LABEL: func.func @_QPtest_value(
subroutine test_value(flag, x, y)
  use m
  logical :: flag
  integer :: x, y

  call takes_int_value((flag ? x : y))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: %[[VALUE:.*]] = fir.load %[[VAR]]#0 : !fir.ref<i32>
  ! CHECK: fir.call @_QPtakes_int_value(%[[VALUE]])
end subroutine

! A VOLATILE consequent-arg makes the address volatile. Its declaration has no
! VOLATILE attribute, because the type of the address already says so.
! CHECK-LABEL: func.func @_QPtest_volatile(
subroutine test_volatile(flag, v, x)
  use m
  logical :: flag
  integer, volatile :: v
  integer :: x
  ! CHECK-DAG: %[[V:.*]]:2 = hlfir.declare {{.*}}test_volatileEv"
  ! CHECK-DAG: %[[X:.*]]:2 = hlfir.declare {{.*}}test_volatileEx"

  call takes_int_value((flag ? v : x))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32, volatile>) {
  ! CHECK:   fir.result %[[V]]#0 : !fir.ref<i32, volatile>
  ! CHECK: } else {
  ! CHECK:   %[[X_VOLATILE:.*]] = fir.volatile_cast %[[X]]#0 : (!fir.ref<i32>) -> !fir.ref<i32, volatile>
  ! CHECK:   fir.result %[[X_VOLATILE]] : !fir.ref<i32, volatile>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: %[[VALUE:.*]] = fir.load %[[VAR]]#0 : !fir.ref<i32, volatile>
  ! CHECK: fir.call @_QPtakes_int_value(%[[VALUE]])
end subroutine

! Inside its own subprogram, an external procedure has an explicit interface
! (F2023 15.4.2.1), so it may reference itself with a conditional argument.
! Lowering characterizes the dummy arguments of such a reference from the
! actual arguments.
! CHECK-LABEL: func.func @_QPtest_self_reference(
recursive subroutine test_self_reference(flag, x, y, n)
  logical :: flag
  integer :: x, y, n
  ! CHECK-DAG: %[[FLAG:.*]]:2 = hlfir.declare {{.*}}test_self_referenceEflag"
  ! CHECK-DAG: %[[X:.*]]:2 = hlfir.declare {{.*}}test_self_referenceEx"
  ! CHECK-DAG: %[[Y:.*]]:2 = hlfir.declare {{.*}}test_self_referenceEy"

  if (n > 0) call test_self_reference(flag, (flag ? x : y), y, n - 1)
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[X]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   fir.result %[[Y]]#0 : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPtest_self_reference(%[[FLAG]]#0, %[[VAR]]#0, %[[Y]]#0, %{{.*}})
end subroutine

! CHECK-LABEL: func.func @_QPtest_intrinsic(
subroutine test_intrinsic(flag, x, y, r)
  logical :: flag
  integer :: x, y, r

  r = abs((flag ? x : y))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.load %[[VAR]]#0 : !fir.ref<i32>
end subroutine

! B of SIGN may have another kind than A (F2023 16.9.189). Lowering converts
! the arguments of SIGN for REAL.
! CHECK-LABEL: func.func @_QPtest_intrinsic_sign_kinds(
subroutine test_intrinsic_sign_kinds(flag, x, d, e, r)
  logical :: flag
  real :: x, r
  real(8) :: d, e

  r = sign(x, (flag ? d : e))
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %{{.*}} uniq_name(".cond.arg") :
  ! CHECK: %[[B:.*]] = fir.load %[[VAR]]#0 : !fir.ref<f64>
  ! CHECK: %[[A:.*]] = fir.convert %{{.*}} : (f32) -> f64
  ! CHECK: math.copysign %[[A]], %[[B]]
end subroutine

! Y of CMPLX is lowered as a dynamically optional argument: an absent
! consequent-arg gives a zero imaginary part.
! CHECK-LABEL: func.func @_QPtest_intrinsic_optional(
subroutine test_intrinsic_optional(flag, x, y, yopt, z)
  logical :: flag
  real :: x, y
  real, optional :: yopt
  complex :: z
  ! CHECK-DAG: %[[Y:.*]]:2 = hlfir.declare {{.*}}test_intrinsic_optionalEy"
  ! CHECK-DAG: %[[YOPT:.*]]:2 = hlfir.declare {{.*}}test_intrinsic_optionalEyopt"

  z = cmplx(x, (flag ? yopt : y))
  ! CHECK: %[[RES:.*]]:2 = fir.if %{{.*}} -> (!fir.ref<f32>, i1) {
  ! CHECK:   %[[IS_PRESENT:.*]] = fir.is_present %[[YOPT]]#0 : (!fir.ref<f32>) -> i1
  ! CHECK:   fir.result %[[YOPT]]#0, %[[IS_PRESENT]] : !fir.ref<f32>, i1
  ! CHECK: } else {
  ! CHECK:   %[[TRUE:.*]] = arith.constant true
  ! CHECK:   fir.result %[[Y]]#0, %[[TRUE]] : !fir.ref<f32>, i1
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[RES]]#0 uniq_name(".cond.arg") fortran_attrs<optional>
  ! CHECK: %[[IMAG:.*]] = fir.if %[[RES]]#1 -> (f32) {
  ! CHECK:   %[[VALUE:.*]] = fir.load %[[VAR]]#0 : !fir.ref<f32>
  ! CHECK:   fir.result %[[VALUE]] : f32
  ! CHECK: } else {
  ! CHECK:   %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
  ! CHECK:   fir.result %[[ZERO]] : f32
  ! CHECK: }
  ! CHECK: fir.insert_value %{{.*}}, %[[IMAG]], [1 : index]
end subroutine

! STAT of NEXT is assigned through the chosen variable.
! CHECK-LABEL: func.func @_QPtest_next_stat(
subroutine test_next_stat(flag, c, r, s1, s2)
  use enum_m
  logical :: flag
  type(color) :: c, r
  integer :: s1, s2
  ! CHECK-DAG: %[[S1:.*]]:2 = hlfir.declare {{.*}}test_next_statEs1"
  ! CHECK-DAG: %[[S2:.*]]:2 = hlfir.declare {{.*}}test_next_statEs2"

  r = next(c, stat=(flag ? s1 : s2))
  ! CHECK: %[[STAT:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[S1]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   fir.result %[[S2]]#0 : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[STAT_VAR:.*]]:2 = hlfir.declare %[[STAT]] uniq_name(".cond.arg") :
  ! CHECK: hlfir.assign %{{.*}} to %[[STAT_VAR]]#0 : i32, !fir.ref<i32>
end subroutine
