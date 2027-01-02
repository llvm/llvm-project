! Test lowering of TRANSFER intrinsic to HLFIR
! RUN: %flang_fc1 -emit-hlfir -o - %s | FileCheck %s

subroutine transfer_scalar_char(k8, ch)
  integer(8) :: k8
  character(8) :: ch
  ch = transfer(k8, ch)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_scalar_char(
! CHECK:         %[[CH:.*]]:2 = hlfir.declare %{{.*}} typeparams %{{.*}} {{.*}}uniq_name("_QFtransfer_scalar_charEch")
! CHECK:         %[[K8:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_scalar_charEk8")
! CHECK:         %[[RES:.*]] = hlfir.transfer %[[K8]]#0, %[[CH]]#0 : (!fir.ref<i64>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
! CHECK:         hlfir.assign %[[RES]] to %[[CH]]#0 : !hlfir.expr<!fir.char<1,8>>, !fir.ref<!fir.char<1,8>>
! CHECK:         hlfir.destroy %[[RES]] : !hlfir.expr<!fir.char<1,8>>

subroutine transfer_scalar_trivial(x, k8)
  real(8) :: x
  integer(8) :: k8
  k8 = transfer(x, 0_8)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_scalar_trivial(
! CHECK:         %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_scalar_trivialEx")
! CHECK:         %[[RES:.*]] = hlfir.transfer %[[X]]#0, %{{.*}} : (!fir.ref<f64>, i64) -> i64
! CHECK:         hlfir.assign %[[RES]] to %{{.*}} : i64, !fir.ref<i64>

subroutine transfer_array_mold(ch, k8)
  character(8) :: ch(10)
  integer(8) :: k8(10)
  k8 = transfer(ch, k8)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_array_mold(
! CHECK:         %[[CH:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) typeparams %{{.*}} {{.*}}uniq_name("_QFtransfer_array_moldEch")
! CHECK:         %[[K8:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) {{.*}}uniq_name("_QFtransfer_array_moldEk8")
! CHECK:         %[[RES:.*]] = hlfir.transfer %[[CH]]#0, %[[K8]]#0 : (!fir.ref<!fir.array<10x!fir.char<1,8>>>, !fir.ref<!fir.array<10xi64>>) -> !hlfir.expr<10xi64>
! CHECK:         hlfir.assign %[[RES]] to %[[K8]]#0 : !hlfir.expr<10xi64>, !fir.ref<!fir.array<10xi64>>

subroutine transfer_size(x, i, n)
  real :: x(4)
  integer :: i(:), n
  i = transfer(x, i, n)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_size(
! CHECK:         %[[I:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_sizeEi")
! CHECK:         %[[N:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_sizeEn")
! CHECK:         %[[X:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) {{.*}}uniq_name("_QFtransfer_sizeEx")
! CHECK:         %[[SIZE:.*]] = fir.load %[[N]]#0 : !fir.ref<i32>
! CHECK:         %[[RES:.*]] = hlfir.transfer %[[X]]#0, %[[I]]#0 size %[[SIZE]] : (!fir.ref<!fir.array<4xf32>>, !fir.box<!fir.array<?xi32>>, i32) -> !hlfir.expr<?xi32>

subroutine transfer_assumed_length(k8, ch)
  integer(8) :: k8
  character(*) :: ch
  ch = transfer(k8, ch)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_assumed_length(
! CHECK:         %[[CH:.*]]:2 = hlfir.declare %{{.*}} typeparams %{{.*}} {{.*}}uniq_name("_QFtransfer_assumed_lengthEch")
! CHECK:         %[[RES:.*]] = hlfir.transfer %{{.*}}, %[[CH]]#0 : (!fir.ref<i64>, !fir.boxchar<1>) -> !hlfir.expr<!fir.char<1,?>>

subroutine transfer_pointer_allocatable(p, a, r)
  integer(8), pointer :: p
  real, allocatable :: a(:)
  real :: r(2)
  r = transfer(p, a)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_pointer_allocatable(
! CHECK:         %[[A:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_pointer_allocatableEa")
! CHECK:         %[[P:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_pointer_allocatableEp")
! CHECK:         %[[P_BOX:.*]] = fir.load %[[P]]#0 : !fir.ref<!fir.box<!fir.ptr<i64>>>
! CHECK:         %[[P_ADDR:.*]] = fir.box_addr %[[P_BOX]] : (!fir.box<!fir.ptr<i64>>) -> !fir.ptr<i64>
! CHECK:         %[[A_BOX:.*]] = fir.load %[[A]]#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
! CHECK:         %[[RES:.*]] = hlfir.transfer %[[P_ADDR]], %[[A_BOX]] : (!fir.ptr<i64>, !fir.box<!fir.heap<!fir.array<?xf32>>>) -> !hlfir.expr<2xf32>

subroutine transfer_polymorphic_mold(x, mold, res)
  type t
    integer :: i
  end type
  integer :: x
  class(t) :: mold
  type(t) :: res
  res = transfer(x, mold)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_polymorphic_mold(
! CHECK:         %[[MOLD:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_polymorphic_moldEmold")
! CHECK:         %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_polymorphic_moldEx")
! CHECK:         %[[RES:.*]] = hlfir.transfer %[[X]]#0, %[[MOLD]]#0 : (!fir.ref<i32>, !fir.class<!fir.type<_QFtransfer_polymorphic_moldTt{i:i32}>>) -> !hlfir.expr<!fir.type<_QFtransfer_polymorphic_moldTt{i:i32}>?>

subroutine transfer_logical_literal_mold(i, b)
  integer :: i
  logical :: b
  b = transfer(i, .true.)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_logical_literal_mold(
! CHECK:         %[[I:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_logical_literal_moldEi")
! CHECK:         %[[TRUE:.*]] = arith.constant true
! CHECK:         %[[MOLD:.*]] = fir.convert %[[TRUE]] : (i1) -> !fir.logical<4>
! CHECK:         %[[RES:.*]] = hlfir.transfer %[[I]]#0, %[[MOLD]] : (!fir.ref<i32>, !fir.logical<4>) -> !fir.logical<4>

subroutine transfer_logical_value_source(r)
  real :: r
  r = transfer(r > 0., r)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_logical_value_source(
! CHECK:         %[[R:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_logical_value_sourceEr")
! CHECK:         %[[CMP:.*]] = arith.cmpf ogt
! CHECK:         %[[LOGICAL:.*]] = fir.convert %[[CMP]] : (i1) -> !fir.logical<4>
! CHECK:         %[[RES:.*]] = hlfir.transfer %[[LOGICAL]], %[[R]]#0 : (!fir.logical<4>, !fir.ref<f32>) -> f32
