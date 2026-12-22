! Test lowering of TRANSFER intrinsic with UNSIGNED arguments to HLFIR
! RUN: %flang_fc1 -funsigned -emit-hlfir %s -o - | FileCheck %s

subroutine transfer_unsigned_literal_mold(x, u)
  integer :: x
  unsigned :: u
  u = transfer(x, 0u)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_unsigned_literal_mold(
! CHECK:  %[[U:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_unsigned_literal_moldEu")
! CHECK:  %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_unsigned_literal_moldEx")
! CHECK:  %[[C0:.*]] = arith.constant 0 : i32
! CHECK:  %[[MOLD:.*]] = fir.convert %[[C0]] : (i32) -> ui32
! CHECK:  %[[RES:.*]] = hlfir.transfer %[[X]]#0, %[[MOLD]] : (!fir.ref<i32>, ui32) -> ui32
! CHECK:  hlfir.assign %[[RES]] to %[[U]]#0 : ui32, !fir.ref<ui32>

subroutine transfer_unsigned_named_constant_mold(x, u)
  integer :: x
  unsigned :: u
  unsigned, parameter :: m = 0u
  u = transfer(x, m)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_unsigned_named_constant_mold(
! CHECK:  %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_unsigned_named_constant_moldEx")
! CHECK:  %[[C0:.*]] = arith.constant 0 : i32
! CHECK:  %[[MOLD:.*]] = fir.convert %[[C0]] : (i32) -> ui32
! CHECK:  hlfir.transfer %[[X]]#0, %[[MOLD]] : (!fir.ref<i32>, ui32) -> ui32

subroutine transfer_unsigned_mold_size(x, u)
  integer :: x(4)
  unsigned :: u(4)
  u = transfer(x, 0u, 4)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_unsigned_mold_size(
! CHECK:  %[[X:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) {{.*}}uniq_name("_QFtransfer_unsigned_mold_sizeEx")
! CHECK:  %[[C0:.*]] = arith.constant 0 : i32
! CHECK:  %[[SIZE:.*]] = arith.constant 4 : i32
! CHECK:  %[[MOLD:.*]] = fir.convert %[[C0]] : (i32) -> ui32
! CHECK:  hlfir.transfer %[[X]]#0, %[[MOLD]] size %[[SIZE]] : (!fir.ref<!fir.array<4xi32>>, ui32, i32) -> !hlfir.expr<{{.*}}xui32>

subroutine transfer_unsigned_expr_mold(x, u, v)
  integer :: x
  unsigned :: u, v
  u = transfer(x, 1u + v)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_unsigned_expr_mold(
! CHECK:  %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_unsigned_expr_moldEx")
! CHECK:  %[[ADD:.*]] = arith.addi %{{.*}}, %{{.*}} : i32
! CHECK:  %[[MOLD:.*]] = fir.convert %[[ADD]] : (i32) -> ui32
! CHECK:  hlfir.transfer %[[X]]#0, %[[MOLD]] : (!fir.ref<i32>, ui32) -> ui32

subroutine transfer_unsigned_expr_source(i, v)
  integer :: i
  unsigned :: v
  i = transfer(1u + v, i)
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_unsigned_expr_source(
! CHECK:  %[[I:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFtransfer_unsigned_expr_sourceEi")
! CHECK:  %[[ADD:.*]] = arith.addi %{{.*}}, %{{.*}} : i32
! CHECK:  %[[SOURCE:.*]] = fir.convert %[[ADD]] : (i32) -> ui32
! CHECK:  hlfir.transfer %[[SOURCE]], %[[I]]#0 : (ui32, !fir.ref<i32>) -> i32

subroutine transfer_unsigned_array_constant_mold(x, u)
  integer :: x(4)
  unsigned :: u(4)
  u = transfer(x, [0u])
end subroutine
! CHECK-LABEL: func.func @_QPtransfer_unsigned_array_constant_mold(
! CHECK:  %[[X:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) {{.*}}uniq_name("_QFtransfer_unsigned_array_constant_moldEx")
! CHECK:  %[[MOLD:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) uniq_name("_QQro.1xu4.0") {{.*}}
! CHECK:  hlfir.transfer %[[X]]#0, %[[MOLD]]#0 : (!fir.ref<!fir.array<4xi32>>, !fir.ref<!fir.array<1xui32>>) -> !hlfir.expr<4xui32>
