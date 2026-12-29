// Test that the redundant fir.[un]pack_array operations
// are optimized away, when the source is statically known
// to be contiguous.
// RUN: fir-opt --optimize-array-repacking %s | FileCheck %s

// FIR is produced by compiling the sources with -mllvm -inline-all.
// module inner
// contains
//   subroutine inner_repack1(x)
//     real :: x(:)
//   end subroutine inner_repack1
//   subroutine inner_repack2(x)
//     real :: x(:,:)
//   end subroutine inner_repack2
// end module inner
//
// module types
//   type t
//     integer :: i
//   end type t
//   type pdt(k)
//     integer, kind :: k
//     real(k) :: a
//   end type pdt
// end module types
//
// module inner_ignore_tkr
//   use types
// contains
//   subroutine repack_pdt(x)
//     !dir$ ignore_tkr(k) x
//     type(pdt(4)) :: x(:)
//   end subroutine repack_pdt
//   subroutine repack_real(x)
//     !dir$ ignore_tkr(k) x
//     real :: x(:)
//   end subroutine repack_real
//   subroutine repack_t(x)
//     !dir$ ignore_tkr(t) x
//     type(t) :: x(:)
//   end subroutine repack_t
//   subroutine repack_char(x)
//     !dir$ ignore_tkr(k) x
//     character(*) :: x(:)
//   end subroutine repack_char
// end module inner_ignore_tkr

// subroutine test_explicit_shape_cst(x)
//   real :: x(100)
//   call repack(x(1:50))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine test_explicit_shape_cst
//
// CHECK-LABEL:   func.func @_QPtest_explicit_shape_cst(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_explicit_shape_cst(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "x"}) {
  %c50 = arith.constant 50 : index
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c100 : (index) -> !fir.shape<1>
  %2 = fir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtest_explicit_shape_cstEx") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<100xf32>>
  %3 = fir.shape %c50 : (index) -> !fir.shape<1>
  %4 = fir.array_coor %2(%1) %c1 : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, index) -> !fir.ref<f32>
  %5 = fir.convert %4 : (!fir.ref<f32>) -> !fir.ref<!fir.array<50xf32>>
  %6 = fir.embox %5(%3) : (!fir.ref<!fir.array<50xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<50xf32>>
  %7 = fir.convert %6 : (!fir.box<!fir.array<50xf32>>) -> !fir.box<!fir.array<?xf32>>
  %8 = fir.dummy_scope : !fir.dscope
  %9 = fir.pack_array %7 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %10 = fir.declare %9 dummy_scope %8 uniq_name("_QFtest_explicit_shape_cstFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %9 to %7 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_explicit_shape_var(x, n, l, u)
//   integer :: n, l, u
//   real :: x(n)
//   call repack(x(l:u))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine test_explicit_shape_var
//
// CHECK-LABEL:   func.func @_QPtest_explicit_shape_var(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_explicit_shape_var(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "l"}, %arg3: !fir.ref<i32> {fir.bindc_name = "u"}) {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 uniq_name("_QFtest_explicit_shape_varEl") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFtest_explicit_shape_varEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.declare %arg3 dummy_scope %0 uniq_name("_QFtest_explicit_shape_varEu") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.load %2 : !fir.ref<i32>
  %5 = fir.convert %4 : (i32) -> index
  %6 = arith.cmpi sgt, %5, %c0 : index
  %7 = arith.select %6, %5, %c0 : index
  %8 = fir.shape %7 : (index) -> !fir.shape<1>
  %9 = fir.declare %arg0(%8) dummy_scope %0 uniq_name("_QFtest_explicit_shape_varEx") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  %10 = fir.load %1 : !fir.ref<i32>
  %11 = fir.load %3 : !fir.ref<i32>
  %12 = fir.convert %10 : (i32) -> index
  %13 = fir.convert %11 : (i32) -> index
  %14 = fir.slice %12, %13, %c1 : (index, index, index) -> !fir.slice<1>
  %15 = fir.embox %9(%8) [%14] : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.slice<1>) -> !fir.box<!fir.array<?xf32>>
  %16 = fir.dummy_scope : !fir.dscope
  %17 = fir.pack_array %15 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %18 = fir.declare %17 dummy_scope %16 uniq_name("_QFtest_explicit_shape_varFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %17 to %15 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_assumed_size_cst(x)
//   real :: x(*)
//   call repack(x(1:50))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine test_assumed_size_cst
//
// CHECK-LABEL:   func.func @_QPtest_assumed_size_cst(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_assumed_size_cst(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "x"}) {
  %c50 = arith.constant 50 : index
  %c1 = arith.constant 1 : index
  %c-1 = arith.constant -1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c-1 : (index) -> !fir.shape<1>
  %2 = fir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtest_assumed_size_cstEx") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  %3 = fir.shape %c50 : (index) -> !fir.shape<1>
  %4 = fir.array_coor %2(%1) %c1 : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, index) -> !fir.ref<f32>
  %5 = fir.convert %4 : (!fir.ref<f32>) -> !fir.ref<!fir.array<50xf32>>
  %6 = fir.embox %5(%3) : (!fir.ref<!fir.array<50xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<50xf32>>
  %7 = fir.convert %6 : (!fir.box<!fir.array<50xf32>>) -> !fir.box<!fir.array<?xf32>>
  %8 = fir.dummy_scope : !fir.dscope
  %9 = fir.pack_array %7 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %10 = fir.declare %9 dummy_scope %8 uniq_name("_QFtest_assumed_size_cstFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %9 to %7 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_assumed_size_var(x, l, u)
//   integer :: l, u
//   real :: x(*)
//   call repack(x(l:u))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine test_assumed_size_var
//
// CHECK-LABEL:   func.func @_QPtest_assumed_size_var(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_assumed_size_var(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "l"}, %arg2: !fir.ref<i32> {fir.bindc_name = "u"}) {
  %c1 = arith.constant 1 : index
  %c-1 = arith.constant -1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFtest_assumed_size_varEl") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg2 dummy_scope %0 uniq_name("_QFtest_assumed_size_varEu") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.shape %c-1 : (index) -> !fir.shape<1>
  %4 = fir.declare %arg0(%3) dummy_scope %0 uniq_name("_QFtest_assumed_size_varEx") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  %5 = fir.load %1 : !fir.ref<i32>
  %6 = fir.load %2 : !fir.ref<i32>
  %7 = fir.convert %5 : (i32) -> index
  %8 = fir.convert %6 : (i32) -> index
  %9 = fir.slice %7, %8, %c1 : (index, index, index) -> !fir.slice<1>
  %10 = fir.embox %4(%3) [%9] : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.slice<1>) -> !fir.box<!fir.array<?xf32>>
  %11 = fir.dummy_scope : !fir.dscope
  %12 = fir.pack_array %10 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %13 = fir.declare %12 dummy_scope %11 uniq_name("_QFtest_assumed_size_varFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %12 to %10 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_allocatable_cst(x)
//   real, allocatable :: x(:)
//   call repack(x(10:50))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine test_allocatable_cst
//
// CHECK-LABEL:   func.func @_QPtest_allocatable_cst(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_allocatable_cst(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>> {fir.bindc_name = "x"}) {
  %c0 = arith.constant 0 : index
  %c41 = arith.constant 41 : index
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFtest_allocatable_cstEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %3 = fir.shape %c41 : (index) -> !fir.shape<1>
  %4 = fir.box_addr %2 : (!fir.box<!fir.heap<!fir.array<?xf32>>>) -> !fir.heap<!fir.array<?xf32>>
  %5:3 = fir.box_dims %2, %c0 : (!fir.box<!fir.heap<!fir.array<?xf32>>>, index) -> (index, index, index)
  %6 = fir.shape_shift %5#0, %5#1 : (index, index) -> !fir.shapeshift<1>
  %7 = fir.array_coor %4(%6) %c10 : (!fir.heap<!fir.array<?xf32>>, !fir.shapeshift<1>, index) -> !fir.ref<f32>
  %8 = fir.convert %7 : (!fir.ref<f32>) -> !fir.ref<!fir.array<41xf32>>
  %9 = fir.embox %8(%3) : (!fir.ref<!fir.array<41xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<41xf32>>
  %10 = fir.convert %9 : (!fir.box<!fir.array<41xf32>>) -> !fir.box<!fir.array<?xf32>>
  %11 = fir.dummy_scope : !fir.dscope
  %12 = fir.pack_array %10 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %13 = fir.declare %12 dummy_scope %11 uniq_name("_QFtest_allocatable_cstFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %12 to %10 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_allocatable_var(x, l, u)
//   integer :: l, u
//   real, allocatable :: x(:)
//   call repack(x(l:u))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine test_allocatable_var
//
// CHECK-LABEL:   func.func @_QPtest_allocatable_var(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_allocatable_var(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "l"}, %arg2: !fir.ref<i32> {fir.bindc_name = "u"}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFtest_allocatable_varEl") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg2 dummy_scope %0 uniq_name("_QFtest_allocatable_varEu") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFtest_allocatable_varEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %4 = fir.load %3 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %5 = fir.load %1 : !fir.ref<i32>
  %6 = fir.load %2 : !fir.ref<i32>
  %7 = fir.convert %5 : (i32) -> index
  %8 = fir.convert %6 : (i32) -> index
  %9 = fir.box_addr %4 : (!fir.box<!fir.heap<!fir.array<?xf32>>>) -> !fir.heap<!fir.array<?xf32>>
  %10:3 = fir.box_dims %4, %c0 : (!fir.box<!fir.heap<!fir.array<?xf32>>>, index) -> (index, index, index)
  %11 = fir.shape_shift %10#0, %10#1 : (index, index) -> !fir.shapeshift<1>
  %12 = fir.slice %7, %8, %c1 : (index, index, index) -> !fir.slice<1>
  %13 = fir.embox %9(%11) [%12] : (!fir.heap<!fir.array<?xf32>>, !fir.shapeshift<1>, !fir.slice<1>) -> !fir.box<!fir.array<?xf32>>
  %14 = fir.dummy_scope : !fir.dscope
  %15 = fir.pack_array %13 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %16 = fir.declare %15 dummy_scope %14 uniq_name("_QFtest_allocatable_varFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %15 to %13 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_allocatable_full(x)
//   real, allocatable :: x(:,:)
//   call repack(x(:,:))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_allocatable_full
//
// CHECK-LABEL:   func.func @_QPtest_allocatable_full(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_allocatable_full(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>> {fir.bindc_name = "x"}) {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFtest_allocatable_fullEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>
  %3:3 = fir.box_dims %2, %c0 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>, index) -> (index, index, index)
  %4:3 = fir.box_dims %2, %c1 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>, index) -> (index, index, index)
  %5 = arith.addi %3#0, %3#1 : index
  %6 = arith.subi %5, %c1 : index
  %7 = arith.addi %4#0, %4#1 : index
  %8 = arith.subi %7, %c1 : index
  %9 = fir.box_addr %2 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>) -> !fir.heap<!fir.array<?x?xf32>>
  %10 = fir.shape_shift %3#0, %3#1, %4#0, %4#1 : (index, index, index, index) -> !fir.shapeshift<2>
  %11 = fir.slice %3#0, %6, %c1, %4#0, %8, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %12 = fir.embox %9(%10) [%11] : (!fir.heap<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.dummy_scope : !fir.dscope
  %14 = fir.pack_array %12 heap innermost : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %15 = fir.declare %14 dummy_scope %13 uniq_name("_QFtest_allocatable_fullFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %14 to %12 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// subroutine test_explicit_shape_cst_chain(x)
//   real :: x(100)
//   call repack(x(1:50))
// contains
//   subroutine repack(x)
//     use inner
//     real :: x(:)
//     call inner_repack1(x)
//   end subroutine repack
// end subroutine test_explicit_shape_cst_chain
//
// CHECK-LABEL:   func.func @_QPtest_explicit_shape_cst_chain(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_explicit_shape_cst_chain(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "x"}) {
  %c50 = arith.constant 50 : index
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c100 : (index) -> !fir.shape<1>
  %2 = fir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtest_explicit_shape_cst_chainEx") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<100xf32>>
  %3 = fir.shape %c50 : (index) -> !fir.shape<1>
  %4 = fir.array_coor %2(%1) %c1 : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, index) -> !fir.ref<f32>
  %5 = fir.convert %4 : (!fir.ref<f32>) -> !fir.ref<!fir.array<50xf32>>
  %6 = fir.embox %5(%3) : (!fir.ref<!fir.array<50xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<50xf32>>
  %7 = fir.convert %6 : (!fir.box<!fir.array<50xf32>>) -> !fir.box<!fir.array<?xf32>>
  %8 = fir.dummy_scope : !fir.dscope
  %9 = fir.pack_array %7 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %10 = fir.declare %9 dummy_scope %8 uniq_name("_QFtest_explicit_shape_cst_chainFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  %11 = fir.rebox %10 : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %12 = fir.dummy_scope : !fir.dscope
  %13 = fir.pack_array %11 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %14 = fir.declare %13 dummy_scope %12 uniq_name("_QMinnerFinner_repack1Ex") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %13 to %11 heap : !fir.box<!fir.array<?xf32>>
  fir.unpack_array %9 to %7 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_explicit_shape_var_chain(x, n, l, u)
//   integer :: n, l, u
//   real :: x(n)
//   call repack(x(l:u))
// contains
//   subroutine repack(x)
//     use inner
//     real :: x(:)
//     call inner_repack1(x)
//   end subroutine repack
// end subroutine test_explicit_shape_var_chain
//
// CHECK-LABEL:   func.func @_QPtest_explicit_shape_var_chain(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_explicit_shape_var_chain(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "l"}, %arg3: !fir.ref<i32> {fir.bindc_name = "u"}) {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 uniq_name("_QFtest_explicit_shape_var_chainEl") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFtest_explicit_shape_var_chainEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.declare %arg3 dummy_scope %0 uniq_name("_QFtest_explicit_shape_var_chainEu") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.load %2 : !fir.ref<i32>
  %5 = fir.convert %4 : (i32) -> index
  %6 = arith.cmpi sgt, %5, %c0 : index
  %7 = arith.select %6, %5, %c0 : index
  %8 = fir.shape %7 : (index) -> !fir.shape<1>
  %9 = fir.declare %arg0(%8) dummy_scope %0 uniq_name("_QFtest_explicit_shape_var_chainEx") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  %10 = fir.load %1 : !fir.ref<i32>
  %11 = fir.load %3 : !fir.ref<i32>
  %12 = fir.convert %10 : (i32) -> index
  %13 = fir.convert %11 : (i32) -> index
  %14 = fir.slice %12, %13, %c1 : (index, index, index) -> !fir.slice<1>
  %15 = fir.embox %9(%8) [%14] : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.slice<1>) -> !fir.box<!fir.array<?xf32>>
  %16 = fir.dummy_scope : !fir.dscope
  %17 = fir.pack_array %15 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %18 = fir.declare %17 dummy_scope %16 uniq_name("_QFtest_explicit_shape_var_chainFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  %19 = fir.rebox %18 : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %20 = fir.dummy_scope : !fir.dscope
  %21 = fir.pack_array %19 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %22 = fir.declare %21 dummy_scope %20 uniq_name("_QMinnerFinner_repack1Ex") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %21 to %19 heap : !fir.box<!fir.array<?xf32>>
  fir.unpack_array %17 to %15 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_assumed_size_cst_chain(x)
//   real :: x(*)
//   call repack(x(1:50))
// contains
//   subroutine repack(x)
//     use inner
//     real :: x(:)
//     call inner_repack1(x)
//   end subroutine repack
// end subroutine test_assumed_size_cst_chain
//
// CHECK-LABEL:   func.func @_QPtest_assumed_size_cst_chain(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_assumed_size_cst_chain(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "x"}) {
  %c50 = arith.constant 50 : index
  %c1 = arith.constant 1 : index
  %c-1 = arith.constant -1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c-1 : (index) -> !fir.shape<1>
  %2 = fir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtest_assumed_size_cst_chainEx") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  %3 = fir.shape %c50 : (index) -> !fir.shape<1>
  %4 = fir.array_coor %2(%1) %c1 : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, index) -> !fir.ref<f32>
  %5 = fir.convert %4 : (!fir.ref<f32>) -> !fir.ref<!fir.array<50xf32>>
  %6 = fir.embox %5(%3) : (!fir.ref<!fir.array<50xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<50xf32>>
  %7 = fir.convert %6 : (!fir.box<!fir.array<50xf32>>) -> !fir.box<!fir.array<?xf32>>
  %8 = fir.dummy_scope : !fir.dscope
  %9 = fir.pack_array %7 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %10 = fir.declare %9 dummy_scope %8 uniq_name("_QFtest_assumed_size_cst_chainFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  %11 = fir.rebox %10 : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %12 = fir.dummy_scope : !fir.dscope
  %13 = fir.pack_array %11 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %14 = fir.declare %13 dummy_scope %12 uniq_name("_QMinnerFinner_repack1Ex") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %13 to %11 heap : !fir.box<!fir.array<?xf32>>
  fir.unpack_array %9 to %7 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_assumed_size_var_chain(x, l, u)
//   integer :: l, u
//   real :: x(*)
//   call repack(x(l:u))
// contains
//   subroutine repack(x)
//     use inner
//     real :: x(:)
//     call inner_repack1(x)
//   end subroutine repack
// end subroutine test_assumed_size_var_chain
//
// CHECK-LABEL:   func.func @_QPtest_assumed_size_var_chain(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_assumed_size_var_chain(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "l"}, %arg2: !fir.ref<i32> {fir.bindc_name = "u"}) {
  %c1 = arith.constant 1 : index
  %c-1 = arith.constant -1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFtest_assumed_size_var_chainEl") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg2 dummy_scope %0 uniq_name("_QFtest_assumed_size_var_chainEu") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.shape %c-1 : (index) -> !fir.shape<1>
  %4 = fir.declare %arg0(%3) dummy_scope %0 uniq_name("_QFtest_assumed_size_var_chainEx") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  %5 = fir.load %1 : !fir.ref<i32>
  %6 = fir.load %2 : !fir.ref<i32>
  %7 = fir.convert %5 : (i32) -> index
  %8 = fir.convert %6 : (i32) -> index
  %9 = fir.slice %7, %8, %c1 : (index, index, index) -> !fir.slice<1>
  %10 = fir.embox %4(%3) [%9] : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.slice<1>) -> !fir.box<!fir.array<?xf32>>
  %11 = fir.dummy_scope : !fir.dscope
  %12 = fir.pack_array %10 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %13 = fir.declare %12 dummy_scope %11 uniq_name("_QFtest_assumed_size_var_chainFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  %14 = fir.rebox %13 : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %15 = fir.dummy_scope : !fir.dscope
  %16 = fir.pack_array %14 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %17 = fir.declare %16 dummy_scope %15 uniq_name("_QMinnerFinner_repack1Ex") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %16 to %14 heap : !fir.box<!fir.array<?xf32>>
  fir.unpack_array %12 to %10 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_allocatable_cst_chain(x)
//   real, allocatable :: x(:)
//   call repack(x(10:50))
// contains
//   subroutine repack(x)
//     use inner
//     real :: x(:)
//     call inner_repack1(x)
//   end subroutine repack
// end subroutine test_allocatable_cst_chain
//
// CHECK-LABEL:   func.func @_QPtest_allocatable_cst_chain(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_allocatable_cst_chain(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>> {fir.bindc_name = "x"}) {
  %c0 = arith.constant 0 : index
  %c41 = arith.constant 41 : index
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFtest_allocatable_cst_chainEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %3 = fir.shape %c41 : (index) -> !fir.shape<1>
  %4 = fir.box_addr %2 : (!fir.box<!fir.heap<!fir.array<?xf32>>>) -> !fir.heap<!fir.array<?xf32>>
  %5:3 = fir.box_dims %2, %c0 : (!fir.box<!fir.heap<!fir.array<?xf32>>>, index) -> (index, index, index)
  %6 = fir.shape_shift %5#0, %5#1 : (index, index) -> !fir.shapeshift<1>
  %7 = fir.array_coor %4(%6) %c10 : (!fir.heap<!fir.array<?xf32>>, !fir.shapeshift<1>, index) -> !fir.ref<f32>
  %8 = fir.convert %7 : (!fir.ref<f32>) -> !fir.ref<!fir.array<41xf32>>
  %9 = fir.embox %8(%3) : (!fir.ref<!fir.array<41xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<41xf32>>
  %10 = fir.convert %9 : (!fir.box<!fir.array<41xf32>>) -> !fir.box<!fir.array<?xf32>>
  %11 = fir.dummy_scope : !fir.dscope
  %12 = fir.pack_array %10 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %13 = fir.declare %12 dummy_scope %11 uniq_name("_QFtest_allocatable_cst_chainFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  %14 = fir.rebox %13 : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %15 = fir.dummy_scope : !fir.dscope
  %16 = fir.pack_array %14 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %17 = fir.declare %16 dummy_scope %15 uniq_name("_QMinnerFinner_repack1Ex") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %16 to %14 heap : !fir.box<!fir.array<?xf32>>
  fir.unpack_array %12 to %10 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_allocatable_var_chain(x, l, u)
//   integer :: l, u
//   real, allocatable :: x(:)
//   call repack(x(l:u))
// contains
//   subroutine repack(x)
//     use inner
//     real :: x(:)
//     call inner_repack1(x)
//   end subroutine repack
// end subroutine test_allocatable_var_chain
//
// CHECK-LABEL:   func.func @_QPtest_allocatable_var_chain(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_allocatable_var_chain(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "l"}, %arg2: !fir.ref<i32> {fir.bindc_name = "u"}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFtest_allocatable_var_chainEl") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg2 dummy_scope %0 uniq_name("_QFtest_allocatable_var_chainEu") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFtest_allocatable_var_chainEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %4 = fir.load %3 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %5 = fir.load %1 : !fir.ref<i32>
  %6 = fir.load %2 : !fir.ref<i32>
  %7 = fir.convert %5 : (i32) -> index
  %8 = fir.convert %6 : (i32) -> index
  %9 = fir.box_addr %4 : (!fir.box<!fir.heap<!fir.array<?xf32>>>) -> !fir.heap<!fir.array<?xf32>>
  %10:3 = fir.box_dims %4, %c0 : (!fir.box<!fir.heap<!fir.array<?xf32>>>, index) -> (index, index, index)
  %11 = fir.shape_shift %10#0, %10#1 : (index, index) -> !fir.shapeshift<1>
  %12 = fir.slice %7, %8, %c1 : (index, index, index) -> !fir.slice<1>
  %13 = fir.embox %9(%11) [%12] : (!fir.heap<!fir.array<?xf32>>, !fir.shapeshift<1>, !fir.slice<1>) -> !fir.box<!fir.array<?xf32>>
  %14 = fir.dummy_scope : !fir.dscope
  %15 = fir.pack_array %13 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %16 = fir.declare %15 dummy_scope %14 uniq_name("_QFtest_allocatable_var_chainFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  %17 = fir.rebox %16 : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %18 = fir.dummy_scope : !fir.dscope
  %19 = fir.pack_array %17 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %20 = fir.declare %19 dummy_scope %18 uniq_name("_QMinnerFinner_repack1Ex") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %19 to %17 heap : !fir.box<!fir.array<?xf32>>
  fir.unpack_array %15 to %13 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine test_allocatable_full_chain(x)
//   real, allocatable :: x(:,:)
//   call repack(x(:,:))
// contains
//   subroutine repack(x)
//     use inner
//     real :: x(:,:)
//     call inner_repack2(x)
//   end subroutine repack
// end subroutine test_allocatable_full_chain
//
// CHECK-LABEL:   func.func @_QPtest_allocatable_full_chain(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_allocatable_full_chain(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>> {fir.bindc_name = "x"}) {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFtest_allocatable_full_chainEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>
  %3:3 = fir.box_dims %2, %c0 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>, index) -> (index, index, index)
  %4:3 = fir.box_dims %2, %c1 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>, index) -> (index, index, index)
  %5 = arith.addi %3#0, %3#1 : index
  %6 = arith.subi %5, %c1 : index
  %7 = arith.addi %4#0, %4#1 : index
  %8 = arith.subi %7, %c1 : index
  %9 = fir.box_addr %2 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>) -> !fir.heap<!fir.array<?x?xf32>>
  %10 = fir.shape_shift %3#0, %3#1, %4#0, %4#1 : (index, index, index, index) -> !fir.shapeshift<2>
  %11 = fir.slice %3#0, %6, %c1, %4#0, %8, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %12 = fir.embox %9(%10) [%11] : (!fir.heap<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.dummy_scope : !fir.dscope
  %14 = fir.pack_array %12 heap innermost : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %15 = fir.declare %14 dummy_scope %13 uniq_name("_QFtest_allocatable_full_chainFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  %16 = fir.rebox %15 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %17 = fir.dummy_scope : !fir.dscope
  %18 = fir.pack_array %16 heap innermost : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %19 = fir.declare %18 dummy_scope %17 uniq_name("_QMinnerFinner_repack2Ex") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %18 to %16 heap : !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %14 to %12 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The first dimension is full, the second is partial.
// subroutine test_full_dim_section(x, n, m)
//   integer :: n, m
//   real :: x(3, n)
//   call repack(x(:, 1:m))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_full_dim_section
//
// CHECK-LABEL:   func.func @_QPtest_full_dim_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_full_dim_section(%arg0: !fir.ref<!fir.array<3x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "m"}) {
  %c3 = arith.constant 3 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_full_dim_sectionEm") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_full_dim_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.shape %c3, %5 : (index, index) -> !fir.shape<2>
  %7 = fir.declare %arg0(%6) dummy_scope %0 arg 1 uniq_name("_QFtest_full_dim_sectionEx") : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<3x?xf32>>
  %8 = fir.load %1 : !fir.ref<i32>
  %9 = fir.convert %8 : (i32) -> index
  %10 = fir.slice %c1, %c3, %c1, %c1, %9, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %11 = fir.embox %7(%6) [%10] : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<3x?xf32>>
  %12 = fir.convert %11 : (!fir.box<!fir.array<3x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.dummy_scope : !fir.dscope
  %14 = fir.pack_array %12 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %15 = fir.declare %14 dummy_scope %13 arg 1 uniq_name("_QFtest_full_dim_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %14 to %12 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The scalar subscript selects a single element of the last dimension.
// subroutine test_rank_reducing_section(x, n, k)
//   integer :: n, k
//   real :: x(3, n, 2)
//   call repack(x(:, :, k))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_rank_reducing_section
//
// CHECK-LABEL:   func.func @_QPtest_rank_reducing_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_rank_reducing_section(%arg0: !fir.ref<!fir.array<3x?x2xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "k"}) {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_rank_reducing_sectionEk") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_rank_reducing_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.shape %c3, %5, %c2 : (index, index, index) -> !fir.shape<3>
  %7 = fir.declare %arg0(%6) dummy_scope %0 arg 1 uniq_name("_QFtest_rank_reducing_sectionEx") : (!fir.ref<!fir.array<3x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<3x?x2xf32>>
  %8 = fir.load %1 : !fir.ref<i32>
  %9 = fir.convert %8 : (i32) -> i64
  %10 = fir.undefined index
  %11 = fir.slice %c1, %c3, %c1, %c1, %5, %c1, %9, %10, %10 : (index, index, index, index, index, index, i64, index, index) -> !fir.slice<3>
  %12 = fir.embox %7(%6) [%11] : (!fir.ref<!fir.array<3x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<3x?xf32>>
  %13 = fir.convert %12 : (!fir.box<!fir.array<3x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.dummy_scope : !fir.dscope
  %15 = fir.pack_array %13 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %16 = fir.declare %15 dummy_scope %14 arg 1 uniq_name("_QFtest_rank_reducing_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %15 to %13 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The triplet j:j selects a single element of the second dimension.
// subroutine test_single_element_section(x, n, j)
//   integer :: n, j
//   real :: x(3, n, 4)
//   call repack(x(:, j:j, 2))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_single_element_section
//
// CHECK-LABEL:   func.func @_QPtest_single_element_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_single_element_section(%arg0: !fir.ref<!fir.array<3x?x4xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "j"}) {
  %c4 = arith.constant 4 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_single_element_sectionEj") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_single_element_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.shape %c3, %5, %c4 : (index, index, index) -> !fir.shape<3>
  %7 = fir.declare %arg0(%6) dummy_scope %0 arg 1 uniq_name("_QFtest_single_element_sectionEx") : (!fir.ref<!fir.array<3x?x4xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<3x?x4xf32>>
  %8 = fir.load %1 : !fir.ref<i32>
  %9 = fir.convert %8 : (i32) -> index
  %10 = fir.undefined index
  %11 = fir.slice %c1, %c3, %c1, %9, %9, %c1, %c2, %10, %10 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %12 = fir.embox %7(%6) [%11] : (!fir.ref<!fir.array<3x?x4xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<3x?xf32>>
  %13 = fir.convert %12 : (!fir.box<!fir.array<3x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.dummy_scope : !fir.dscope
  %15 = fir.pack_array %13 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %16 = fir.declare %15 dummy_scope %14 arg 1 uniq_name("_QFtest_single_element_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %15 to %13 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The first dimension is full, with non-default lower bounds.
// subroutine test_nondefault_lbs_section(x, n, m)
//   integer :: n, m
//   real :: x(0:4, -1:n)
//   call repack(x(:, 1:m))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_nondefault_lbs_section
//
// CHECK-LABEL:   func.func @_QPtest_nondefault_lbs_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_nondefault_lbs_section(%arg0: !fir.ref<!fir.array<5x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "m"}) {
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c-1 = arith.constant -1 : index
  %c5 = arith.constant 5 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_nondefault_lbs_sectionEm") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_nondefault_lbs_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.addi %4, %c2 : index
  %6 = arith.maxsi %5, %c0 : index
  %7 = fir.shape_shift %c0, %c5, %c-1, %6 : (index, index, index, index) -> !fir.shapeshift<2>
  %8 = fir.declare %arg0(%7) dummy_scope %0 arg 1 uniq_name("_QFtest_nondefault_lbs_sectionEx") : (!fir.ref<!fir.array<5x?xf32>>, !fir.shapeshift<2>, !fir.dscope) -> !fir.ref<!fir.array<5x?xf32>>
  %9 = fir.load %1 : !fir.ref<i32>
  %10 = fir.convert %9 : (i32) -> index
  %11 = fir.slice %c0, %c4, %c1, %c1, %10, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %12 = fir.embox %8(%7) [%11] : (!fir.ref<!fir.array<5x?xf32>>, !fir.shapeshift<2>, !fir.slice<2>) -> !fir.box<!fir.array<5x?xf32>>
  %13 = fir.convert %12 : (!fir.box<!fir.array<5x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.dummy_scope : !fir.dscope
  %15 = fir.pack_array %13 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %16 = fir.declare %15 dummy_scope %14 arg 1 uniq_name("_QFtest_nondefault_lbs_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %15 to %13 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The triplet 1:n selects the whole first dimension of extent max(n, 0).
// subroutine test_explicit_full_dim_section(x, n, m)
//   integer :: n, m
//   real :: x(n, m)
//   call repack(x(1:n, 2:3))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_explicit_full_dim_section
//
// CHECK-LABEL:   func.func @_QPtest_explicit_full_dim_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_explicit_full_dim_section(%arg0: !fir.ref<!fir.array<?x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "m"}) {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_explicit_full_dim_sectionEm") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_explicit_full_dim_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.load %1 : !fir.ref<i32>
  %7 = fir.convert %6 : (i32) -> index
  %8 = arith.maxsi %7, %c0 : index
  %9 = fir.shape %5, %8 : (index, index) -> !fir.shape<2>
  %10 = fir.declare %arg0(%9) dummy_scope %0 arg 1 uniq_name("_QFtest_explicit_full_dim_sectionEx") : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<?x?xf32>>
  %11 = fir.slice %c1, %4, %c1, %c2, %c3, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %12 = fir.embox %10(%9) [%11] : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x2xf32>>
  %13 = fir.convert %12 : (!fir.box<!fir.array<?x2xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.dummy_scope : !fir.dscope
  %15 = fir.pack_array %13 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %16 = fir.declare %15 dummy_scope %14 arg 1 uniq_name("_QFtest_explicit_full_dim_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %15 to %13 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The triplet 0:n selects the whole first dimension of extent max(n + 1, 0).
// subroutine test_explicit_bounds_section(x, n, m)
//   integer :: n, m
//   real :: x(0:n, m)
//   call repack(x(0:n, 2:3))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_explicit_bounds_section
//
// CHECK-LABEL:   func.func @_QPtest_explicit_bounds_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_explicit_bounds_section(%arg0: !fir.ref<!fir.array<?x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "m"}) {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_explicit_bounds_sectionEm") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_explicit_bounds_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.addi %4, %c1 : index
  %6 = arith.maxsi %5, %c0 : index
  %7 = fir.load %1 : !fir.ref<i32>
  %8 = fir.convert %7 : (i32) -> index
  %9 = arith.maxsi %8, %c0 : index
  %10 = fir.shape_shift %c0, %6, %c1, %9 : (index, index, index, index) -> !fir.shapeshift<2>
  %11 = fir.declare %arg0(%10) dummy_scope %0 arg 1 uniq_name("_QFtest_explicit_bounds_sectionEx") : (!fir.ref<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.dscope) -> !fir.ref<!fir.array<?x?xf32>>
  %12 = fir.slice %c0, %4, %c1, %c2, %c3, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %13 = fir.embox %11(%10) [%12] : (!fir.ref<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x2xf32>>
  %14 = fir.convert %13 : (!fir.box<!fir.array<?x2xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %15 = fir.dummy_scope : !fir.dscope
  %16 = fir.pack_array %14 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %17 = fir.declare %16 dummy_scope %15 arg 1 uniq_name("_QFtest_explicit_bounds_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %16 to %14 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The triplet l:u selects the whole first dimension of extent
// max(u - l + 1, 0).
// subroutine test_var_lb_explicit_bounds_section(x, l, u, m)
//   integer :: l, u, m
//   real :: x(l:u, m)
//   call repack(x(l:u, 2:3))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_var_lb_explicit_bounds_section
//
// CHECK-LABEL:   func.func @_QPtest_var_lb_explicit_bounds_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_var_lb_explicit_bounds_section(%arg0: !fir.ref<!fir.array<?x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "l"}, %arg2: !fir.ref<i32> {fir.bindc_name = "u"}, %arg3: !fir.ref<i32> {fir.bindc_name = "m"}) {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_var_lb_explicit_bounds_sectionEl") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg3 dummy_scope %0 arg 4 uniq_name("_QFtest_var_lb_explicit_bounds_sectionEm") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_var_lb_explicit_bounds_sectionEu") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.load %1 : !fir.ref<i32>
  %5 = fir.convert %4 : (i32) -> index
  %6 = fir.load %3 : !fir.ref<i32>
  %7 = fir.convert %6 : (i32) -> index
  %8 = arith.subi %7, %5 : index
  %9 = arith.addi %8, %c1 : index
  %10 = arith.maxsi %9, %c0 : index
  %11 = fir.load %2 : !fir.ref<i32>
  %12 = fir.convert %11 : (i32) -> index
  %13 = arith.maxsi %12, %c0 : index
  %14 = fir.shape_shift %5, %10, %c1, %13 : (index, index, index, index) -> !fir.shapeshift<2>
  %15 = fir.declare %arg0(%14) dummy_scope %0 arg 1 uniq_name("_QFtest_var_lb_explicit_bounds_sectionEx") : (!fir.ref<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.dscope) -> !fir.ref<!fir.array<?x?xf32>>
  %16 = fir.slice %5, %7, %c1, %c2, %c3, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %17 = fir.embox %15(%14) [%16] : (!fir.ref<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x2xf32>>
  %18 = fir.convert %17 : (!fir.box<!fir.array<?x2xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %19 = fir.dummy_scope : !fir.dscope
  %20 = fir.pack_array %18 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %21 = fir.declare %20 dummy_scope %19 arg 1 uniq_name("_QFtest_var_lb_explicit_bounds_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %20 to %18 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The first dimension of the allocatable array is full.
// subroutine test_allocatable_section(x)
//   real, allocatable :: x(:,:)
//   call repack(x(:, 2:3))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_allocatable_section
//
// CHECK-LABEL:   func.func @_QPtest_allocatable_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_allocatable_section(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>> {fir.bindc_name = "x"}) {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtest_allocatable_sectionEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>
  %3:3 = fir.box_dims %2, %c0 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>, index) -> (index, index, index)
  %4 = arith.addi %3#0, %3#1 : index
  %5 = arith.subi %4, %c1 : index
  %6 = fir.box_addr %2 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>) -> !fir.heap<!fir.array<?x?xf32>>
  %7:3 = fir.box_dims %2, %c1 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>, index) -> (index, index, index)
  %8 = fir.shape_shift %3#0, %3#1, %7#0, %7#1 : (index, index, index, index) -> !fir.shapeshift<2>
  %9 = fir.slice %3#0, %5, %c1, %c2, %c3, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %10 = fir.embox %6(%8) [%9] : (!fir.heap<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x2xf32>>
  %11 = fir.convert %10 : (!fir.box<!fir.array<?x2xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %12 = fir.dummy_scope : !fir.dscope
  %13 = fir.pack_array %11 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.declare %13 dummy_scope %12 arg 1 uniq_name("_QFtest_allocatable_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %13 to %11 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The same as test_rank_reducing_section, with fir.rebox.
// subroutine test_rebox_rank_reducing_section(x, n, k)
//   integer :: n, k
//   real :: x(3, n, 2)
//   call repack(x, k)
// contains
//   subroutine repack(x, k)
//     use inner
//     integer :: k
//     real :: x(:,:,:)
//     call inner_repack2(x(:, :, k))
//   end subroutine repack
// end subroutine test_rebox_rank_reducing_section
//
// CHECK-LABEL:   func.func @_QPtest_rebox_rank_reducing_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_rebox_rank_reducing_section(%arg0: !fir.ref<!fir.array<3x?x2xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "k"}) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_rebox_rank_reducing_sectionEk") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_rebox_rank_reducing_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.shape %c3, %5, %c2 : (index, index, index) -> !fir.shape<3>
  %7 = fir.declare %arg0(%6) dummy_scope %0 arg 1 uniq_name("_QFtest_rebox_rank_reducing_sectionEx") : (!fir.ref<!fir.array<3x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<3x?x2xf32>>
  %8 = fir.embox %7(%6) : (!fir.ref<!fir.array<3x?x2xf32>>, !fir.shape<3>) -> !fir.box<!fir.array<3x?x2xf32>>
  %9 = fir.convert %8 : (!fir.box<!fir.array<3x?x2xf32>>) -> !fir.box<!fir.array<?x?x?xf32>>
  %10 = fir.dummy_scope : !fir.dscope
  %11 = fir.declare %1 dummy_scope %10 arg 2 uniq_name("_QFtest_rebox_rank_reducing_sectionFrepackEk") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %12 = fir.pack_array %9 heap whole : (!fir.box<!fir.array<?x?x?xf32>>) -> !fir.box<!fir.array<?x?x?xf32>>
  %13 = fir.declare %12 dummy_scope %10 arg 1 uniq_name("_QFtest_rebox_rank_reducing_sectionFrepackEx") : (!fir.box<!fir.array<?x?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?x?xf32>>
  %14 = fir.rebox %13 : (!fir.box<!fir.array<?x?x?xf32>>) -> !fir.box<!fir.array<?x?x?xf32>>
  %15:3 = fir.box_dims %14, %c0 : (!fir.box<!fir.array<?x?x?xf32>>, index) -> (index, index, index)
  %16:3 = fir.box_dims %14, %c1 : (!fir.box<!fir.array<?x?x?xf32>>, index) -> (index, index, index)
  %17 = fir.load %11 : !fir.ref<i32>
  %18 = fir.convert %17 : (i32) -> i64
  %19 = fir.undefined index
  %20 = fir.slice %c1, %15#1, %c1, %c1, %16#1, %c1, %18, %19, %19 : (index, index, index, index, index, index, i64, index, index) -> !fir.slice<3>
  %21 = fir.rebox %14 [%20] : (!fir.box<!fir.array<?x?x?xf32>>, !fir.slice<3>) -> !fir.box<!fir.array<?x?xf32>>
  %22 = fir.dummy_scope : !fir.dscope
  %23 = fir.pack_array %21 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %24 = fir.declare %23 dummy_scope %22 arg 1 uniq_name("_QMinnerFinner_repack2Ex") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %23 to %21 heap : !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %12 to %9 heap : !fir.box<!fir.array<?x?x?xf32>>
  return
}

// A partial first dimension followed by a scalar subscript.
// subroutine test_rebox_partial_scalar_section(x, n, k)
//   integer :: n, k
//   real :: x(3, n)
//   call repack(x, k)
// contains
//   subroutine repack(x, k)
//     use inner
//     integer :: k
//     real :: x(:,:)
//     call inner_repack1(x(1:2, k))
//   end subroutine repack
// end subroutine test_rebox_partial_scalar_section
//
// CHECK-LABEL:   func.func @_QPtest_rebox_partial_scalar_section(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_rebox_partial_scalar_section(%arg0: !fir.ref<!fir.array<3x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "k"}) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_rebox_partial_scalar_sectionEk") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_rebox_partial_scalar_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.shape %c3, %5 : (index, index) -> !fir.shape<2>
  %7 = fir.declare %arg0(%6) dummy_scope %0 arg 1 uniq_name("_QFtest_rebox_partial_scalar_sectionEx") : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<3x?xf32>>
  %8 = fir.embox %7(%6) : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>) -> !fir.box<!fir.array<3x?xf32>>
  %9 = fir.convert %8 : (!fir.box<!fir.array<3x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %10 = fir.dummy_scope : !fir.dscope
  %11 = fir.declare %1 dummy_scope %10 arg 2 uniq_name("_QFtest_rebox_partial_scalar_sectionFrepackEk") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %12 = fir.pack_array %9 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.declare %12 dummy_scope %10 arg 1 uniq_name("_QFtest_rebox_partial_scalar_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.rebox %13 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %15 = fir.load %11 : !fir.ref<i32>
  %16 = fir.convert %15 : (i32) -> i64
  %17 = fir.undefined index
  %18 = fir.slice %c1, %c2, %c1, %16, %17, %17 : (index, index, index, i64, index, index) -> !fir.slice<2>
  %19 = fir.rebox %14 [%18] : (!fir.box<!fir.array<?x?xf32>>, !fir.slice<2>) -> !fir.box<!fir.array<2xf32>>
  %20 = fir.convert %19 : (!fir.box<!fir.array<2xf32>>) -> !fir.box<!fir.array<?xf32>>
  %21 = fir.dummy_scope : !fir.dscope
  %22 = fir.pack_array %20 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %23 = fir.declare %22 dummy_scope %21 arg 1 uniq_name("_QMinnerFinner_repack1Ex") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %22 to %20 heap : !fir.box<!fir.array<?xf32>>
  fir.unpack_array %12 to %9 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The section is not contiguous, but its innermost dimension is.
// subroutine test_partial_inner_section_innermost(x, n)
//   integer :: n
//   real :: x(3, n)
//   call repack(x(1:2, :))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine test_partial_inner_section_innermost
//
// CHECK-LABEL:   func.func @_QPtest_partial_inner_section_innermost(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_partial_inner_section_innermost(%arg0: !fir.ref<!fir.array<3x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_partial_inner_section_innermostEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %c3, %4 : (index, index) -> !fir.shape<2>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFtest_partial_inner_section_innermostEx") : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<3x?xf32>>
  %7 = fir.slice %c1, %c2, %c1, %c1, %4, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %8 = fir.embox %6(%5) [%7] : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<2x?xf32>>
  %9 = fir.convert %8 : (!fir.box<!fir.array<2x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %10 = fir.dummy_scope : !fir.dscope
  %11 = fir.pack_array %9 heap innermost : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %12 = fir.declare %11 dummy_scope %10 arg 1 uniq_name("_QFtest_partial_inner_section_innermostFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %11 to %9 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The actual argument is not polymorphic.
// subroutine test_monomorphic_actual(x)
//   use types
//   type(t), allocatable :: x(:)
//   call repack(x)
// contains
//   subroutine repack(x)
//     type(t) :: x(:)
//   end subroutine repack
// end subroutine test_monomorphic_actual
//
// CHECK-LABEL:   func.func @_QPtest_monomorphic_actual(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_monomorphic_actual(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtest_monomorphic_actualEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>
  %3 = fir.rebox %2 : (!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %4 = fir.dummy_scope : !fir.dscope
  %5 = fir.pack_array %3 heap whole : (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %6 = fir.declare %5 dummy_scope %4 arg 1 uniq_name("_QFtest_monomorphic_actualFrepackEx") : (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, !fir.dscope) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  fir.unpack_array %5 to %3 heap : !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  return
}

// The element size of the CLASS(*) dummy argument comes from
// the box, so the conversion keeps the actual argument contiguous.
// subroutine test_unlimited_polymorphic_dummy(x)
//   use types
//   class(t), contiguous :: x(:)
//   call repack(x)
// contains
//   subroutine repack(x)
//     class(*) :: x(:)
//   end subroutine repack
// end subroutine test_unlimited_polymorphic_dummy
//
// CHECK-LABEL:   func.func @_QPtest_unlimited_polymorphic_dummy(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_unlimited_polymorphic_dummy(%arg0: !fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>> {fir.bindc_name = "x", fir.contiguous}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtest_unlimited_polymorphic_dummyEx") fortran_attrs<contiguous> : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, !fir.dscope) -> !fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %2 = fir.rebox %1 : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> !fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %3 = fir.convert %2 : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> !fir.class<!fir.array<?xnone>>
  %4 = fir.dummy_scope : !fir.dscope
  %5 = fir.pack_array %3 heap whole : (!fir.class<!fir.array<?xnone>>) -> !fir.class<!fir.array<?xnone>>
  %6 = fir.declare %5 dummy_scope %4 arg 1 uniq_name("_QFtest_unlimited_polymorphic_dummyFrepackEx") : (!fir.class<!fir.array<?xnone>>, !fir.dscope) -> !fir.class<!fir.array<?xnone>>
  fir.unpack_array %5 to %3 heap : !fir.class<!fir.array<?xnone>>
  return
}

// The element size of the CHARACTER(*) dummy argument comes from
// the box, so the conversion keeps the actual argument contiguous.
// subroutine test_assumed_length_dummy(x)
//   character(10), contiguous :: x(:)
//   call repack(x)
// contains
//   subroutine repack(x)
//     character(*) :: x(:)
//   end subroutine repack
// end subroutine test_assumed_length_dummy
//
// CHECK-LABEL:   func.func @_QPtest_assumed_length_dummy(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_assumed_length_dummy(%arg0: !fir.box<!fir.array<?x!fir.char<1,10>>> {fir.bindc_name = "x", fir.contiguous}) {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.box_addr %arg0 : (!fir.box<!fir.array<?x!fir.char<1,10>>>) -> !fir.ref<!fir.array<?x!fir.char<1,10>>>
  %2:3 = fir.box_dims %arg0, %c0 : (!fir.box<!fir.array<?x!fir.char<1,10>>>, index) -> (index, index, index)
  %3 = fir.shape_shift %c1, %2#1 : (index, index) -> !fir.shapeshift<1>
  %4 = fir.declare %1(%3) typeparams %c10 dummy_scope %0 arg 1 uniq_name("_QFtest_assumed_length_dummyEx") fortran_attrs<contiguous> : (!fir.ref<!fir.array<?x!fir.char<1,10>>>, !fir.shapeshift<1>, index, !fir.dscope) -> !fir.ref<!fir.array<?x!fir.char<1,10>>>
  %5 = fir.embox %4(%3) : (!fir.ref<!fir.array<?x!fir.char<1,10>>>, !fir.shapeshift<1>) -> !fir.box<!fir.array<?x!fir.char<1,10>>>
  %6 = fir.convert %5 : (!fir.box<!fir.array<?x!fir.char<1,10>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %7 = fir.dummy_scope : !fir.dscope
  %8 = fir.pack_array %6 heap whole : (!fir.box<!fir.array<?x!fir.char<1,?>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %9 = fir.declare %8 dummy_scope %7 arg 1 uniq_name("_QFtest_assumed_length_dummyFrepackEx") : (!fir.box<!fir.array<?x!fir.char<1,?>>>, !fir.dscope) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  fir.unpack_array %8 to %6 heap : !fir.box<!fir.array<?x!fir.char<1,?>>>
  return
}

// The same as test_assumed_length_dummy, but lowering passes
// the actual argument with fir.rebox, which computes the element size
// of the CHARACTER(*) dummy argument from the length and the kind
// of the characters of the actual argument.
// subroutine test_assumed_length_allocatable(x)
//   character(3), allocatable :: x(:)
//   call repack(x)
// contains
//   subroutine repack(x)
//     character(*) :: x(:)
//   end subroutine repack
// end subroutine test_assumed_length_allocatable
//
// CHECK-LABEL:   func.func @_QPtest_assumed_length_allocatable(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_assumed_length_allocatable(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,3>>>>> {fir.bindc_name = "x"}) {
  %c3 = arith.constant 3 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 typeparams %c3 dummy_scope %0 arg 1 uniq_name("_QFtest_assumed_length_allocatableEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,3>>>>>, index, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,3>>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,3>>>>>
  %3 = fir.rebox %2 : (!fir.box<!fir.heap<!fir.array<?x!fir.char<1,3>>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %4 = fir.dummy_scope : !fir.dscope
  %5 = fir.pack_array %3 heap whole : (!fir.box<!fir.array<?x!fir.char<1,?>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %6 = fir.declare %5 dummy_scope %4 arg 1 uniq_name("_QFtest_assumed_length_allocatableFrepackEx") : (!fir.box<!fir.array<?x!fir.char<1,?>>>, !fir.dscope) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  fir.unpack_array %5 to %3 heap : !fir.box<!fir.array<?x!fir.char<1,?>>>
  return
}

// fir.convert keeps the element size of the actual argument, so
// the CHARACTER(*) dummy argument is contiguous, although its characters
// have another kind.
// subroutine test_ignore_tkr_char_actual(x)
//   use inner_ignore_tkr
//   character(kind=4, len=3), contiguous :: x(:)
//   call repack_char(x)
// end subroutine test_ignore_tkr_char_actual
//
// CHECK-LABEL:   func.func @_QPtest_ignore_tkr_char_actual(
// CHECK-NOT: fir.{{.*}}pack_array
func.func @_QPtest_ignore_tkr_char_actual(%arg0: !fir.box<!fir.array<?x!fir.char<4,3>>> {fir.bindc_name = "x", fir.contiguous}) {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.box_addr %arg0 : (!fir.box<!fir.array<?x!fir.char<4,3>>>) -> !fir.ref<!fir.array<?x!fir.char<4,3>>>
  %2:3 = fir.box_dims %arg0, %c0 : (!fir.box<!fir.array<?x!fir.char<4,3>>>, index) -> (index, index, index)
  %3 = fir.shape_shift %c1, %2#1 : (index, index) -> !fir.shapeshift<1>
  %4 = fir.declare %1(%3) typeparams %c3 dummy_scope %0 arg 1 uniq_name("_QFtest_ignore_tkr_char_actualEx") fortran_attrs<contiguous> : (!fir.ref<!fir.array<?x!fir.char<4,3>>>, !fir.shapeshift<1>, index, !fir.dscope) -> !fir.ref<!fir.array<?x!fir.char<4,3>>>
  %5 = fir.embox %4(%3) : (!fir.ref<!fir.array<?x!fir.char<4,3>>>, !fir.shapeshift<1>) -> !fir.box<!fir.array<?x!fir.char<4,3>>>
  %6 = fir.convert %5 : (!fir.box<!fir.array<?x!fir.char<4,3>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %7 = fir.dummy_scope : !fir.dscope
  %8 = fir.pack_array %6 heap whole : (!fir.box<!fir.array<?x!fir.char<1,?>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %9 = fir.declare %8 dummy_scope %7 arg 1 uniq_name("_QMinner_ignore_tkrFrepack_charEx") : (!fir.box<!fir.array<?x!fir.char<1,?>>>, !fir.dscope) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  fir.unpack_array %8 to %6 heap : !fir.box<!fir.array<?x!fir.char<1,?>>>
  return
}

// TODO: if both fir.pack_array have the same property,
// then the second one is redundant, because the first
// repack makes 'x' contiguous.
// subroutine neg_test_assumed_shape(x)
//   real :: x(:)
//   call repack(x(1:50))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine neg_test_assumed_shape
//
// CHECK-LABEL:   func.func @_QPneg_test_assumed_shape(
// CHECK: fir.pack_array
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_assumed_shape(%arg0: !fir.box<!fir.array<?xf32>> {fir.bindc_name = "x"}) {
  %c50 = arith.constant 50 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.pack_array %arg0 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %2 = fir.declare %1 dummy_scope %0 uniq_name("_QFneg_test_assumed_shapeEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  %3 = fir.rebox %2 : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %4 = fir.slice %c1, %c50, %c1 : (index, index, index) -> !fir.slice<1>
  %5 = fir.rebox %3 [%4] : (!fir.box<!fir.array<?xf32>>, !fir.slice<1>) -> !fir.box<!fir.array<50xf32>>
  %6 = fir.convert %5 : (!fir.box<!fir.array<50xf32>>) -> !fir.box<!fir.array<?xf32>>
  %7 = fir.dummy_scope : !fir.dscope
  %8 = fir.pack_array %6 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %9 = fir.declare %8 dummy_scope %7 uniq_name("_QFneg_test_assumed_shapeFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %8 to %6 heap : !fir.box<!fir.array<?xf32>>
  fir.unpack_array %1 to %arg0 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine neg_test_non_contig_slice_cst(x)
//   real :: x(100)
//   call repack(x(1:50:2))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine neg_test_non_contig_slice_cst
//
// CHECK-LABEL:   func.func @_QPneg_test_non_contig_slice_cst(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_non_contig_slice_cst(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "x"}) {
  %c2 = arith.constant 2 : index
  %c50 = arith.constant 50 : index
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c100 : (index) -> !fir.shape<1>
  %2 = fir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFneg_test_non_contig_slice_cstEx") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<100xf32>>
  %3 = fir.slice %c1, %c50, %c2 : (index, index, index) -> !fir.slice<1>
  %4 = fir.embox %2(%1) [%3] : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.slice<1>) -> !fir.box<!fir.array<25xf32>>
  %5 = fir.convert %4 : (!fir.box<!fir.array<25xf32>>) -> !fir.box<!fir.array<?xf32>>
  %6 = fir.dummy_scope : !fir.dscope
  %7 = fir.pack_array %5 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %8 = fir.declare %7 dummy_scope %6 uniq_name("_QFneg_test_non_contig_slice_cstFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %7 to %5 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine neg_test_non_contig_slice_var(x, s)
//   integer :: s
//   real :: x(100)
//   call repack(x(1:50:s))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine neg_test_non_contig_slice_var
//
// CHECK-LABEL:   func.func @_QPneg_test_non_contig_slice_var(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_non_contig_slice_var(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "s"}) {
  %c50 = arith.constant 50 : index
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFneg_test_non_contig_slice_varEs") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.shape %c100 : (index) -> !fir.shape<1>
  %3 = fir.declare %arg0(%2) dummy_scope %0 uniq_name("_QFneg_test_non_contig_slice_varEx") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<100xf32>>
  %4 = fir.load %1 : !fir.ref<i32>
  %5 = fir.convert %4 : (i32) -> index
  %6 = fir.slice %c1, %c50, %5 : (index, index, index) -> !fir.slice<1>
  %7 = fir.embox %3(%2) [%6] : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.slice<1>) -> !fir.box<!fir.array<?xf32>>
  %8 = fir.dummy_scope : !fir.dscope
  %9 = fir.pack_array %7 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %10 = fir.declare %9 dummy_scope %8 uniq_name("_QFneg_test_non_contig_slice_varFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %9 to %7 heap : !fir.box<!fir.array<?xf32>>
  return
}

// subroutine neg_test_pointer(x)
//   real, pointer :: x(:)
//   call repack(x(1:50))
// contains
//   subroutine repack(x)
//     real :: x(:)
//   end subroutine repack
// end subroutine neg_test_pointer
//
// CHECK-LABEL:   func.func @_QPneg_test_pointer(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_pointer(%arg0: !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>> {fir.bindc_name = "x"}) {
  %c0 = arith.constant 0 : index
  %c50 = arith.constant 50 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFneg_test_pointerEx") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>
  %3:3 = fir.box_dims %2, %c0 : (!fir.box<!fir.ptr<!fir.array<?xf32>>>, index) -> (index, index, index)
  %4 = fir.shift %3#0 : (index) -> !fir.shift<1>
  %5 = fir.slice %c1, %c50, %c1 : (index, index, index) -> !fir.slice<1>
  %6 = fir.rebox %2(%4) [%5] : (!fir.box<!fir.ptr<!fir.array<?xf32>>>, !fir.shift<1>, !fir.slice<1>) -> !fir.box<!fir.array<50xf32>>
  %7 = fir.convert %6 : (!fir.box<!fir.array<50xf32>>) -> !fir.box<!fir.array<?xf32>>
  %8 = fir.dummy_scope : !fir.dscope
  %9 = fir.pack_array %7 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %10 = fir.declare %9 dummy_scope %8 uniq_name("_QFneg_test_pointerFrepackEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %9 to %7 heap : !fir.box<!fir.array<?xf32>>
  return
}

// A partial first dimension followed by a dimension with more than one element.
// subroutine neg_test_partial_inner_section(x, n)
//   integer :: n
//   real :: x(3, n)
//   call repack(x(1:2, :))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine neg_test_partial_inner_section
//
// CHECK-LABEL:   func.func @_QPneg_test_partial_inner_section(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_partial_inner_section(%arg0: !fir.ref<!fir.array<3x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFneg_test_partial_inner_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %c3, %4 : (index, index) -> !fir.shape<2>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFneg_test_partial_inner_sectionEx") : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<3x?xf32>>
  %7 = fir.slice %c1, %c2, %c1, %c1, %4, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %8 = fir.embox %6(%5) [%7] : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<2x?xf32>>
  %9 = fir.convert %8 : (!fir.box<!fir.array<2x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %10 = fir.dummy_scope : !fir.dscope
  %11 = fir.pack_array %9 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %12 = fir.declare %11 dummy_scope %10 arg 1 uniq_name("_QFneg_test_partial_inner_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %11 to %9 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The same as neg_test_partial_inner_section, for an allocatable array.
// subroutine neg_test_allocatable_partial_inner_section(x)
//   real, allocatable :: x(:,:)
//   call repack(x(1:2, :))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine neg_test_allocatable_partial_inner_section
//
// CHECK-LABEL:   func.func @_QPneg_test_allocatable_partial_inner_section(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_allocatable_partial_inner_section(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>> {fir.bindc_name = "x"}) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFneg_test_allocatable_partial_inner_sectionEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf32>>>>
  %3:3 = fir.box_dims %2, %c1 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>, index) -> (index, index, index)
  %4 = arith.addi %3#0, %3#1 : index
  %5 = arith.subi %4, %c1 : index
  %6 = fir.box_addr %2 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>) -> !fir.heap<!fir.array<?x?xf32>>
  %7:3 = fir.box_dims %2, %c0 : (!fir.box<!fir.heap<!fir.array<?x?xf32>>>, index) -> (index, index, index)
  %8 = fir.shape_shift %7#0, %7#1, %3#0, %3#1 : (index, index, index, index) -> !fir.shapeshift<2>
  %9 = fir.slice %c1, %c2, %c1, %3#0, %5, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %10 = fir.embox %6(%8) [%9] : (!fir.heap<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.slice<2>) -> !fir.box<!fir.array<2x?xf32>>
  %11 = fir.convert %10 : (!fir.box<!fir.array<2x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %12 = fir.dummy_scope : !fir.dscope
  %13 = fir.pack_array %11 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.declare %13 dummy_scope %12 arg 1 uniq_name("_QFneg_test_allocatable_partial_inner_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %13 to %11 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// A single element (i:i) of the first dimension followed by a dimension
// with more than one element.
// subroutine neg_test_single_element_inner_section(x, n, i)
//   integer :: n, i
//   real :: x(3, n)
//   call repack(x(i:i, :))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine neg_test_single_element_inner_section
//
// CHECK-LABEL:   func.func @_QPneg_test_single_element_inner_section(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_single_element_inner_section(%arg0: !fir.ref<!fir.array<3x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "i"}) {
  %c3 = arith.constant 3 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFneg_test_single_element_inner_sectionEi") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFneg_test_single_element_inner_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.shape %c3, %5 : (index, index) -> !fir.shape<2>
  %7 = fir.declare %arg0(%6) dummy_scope %0 arg 1 uniq_name("_QFneg_test_single_element_inner_sectionEx") : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<3x?xf32>>
  %8 = fir.load %1 : !fir.ref<i32>
  %9 = fir.convert %8 : (i32) -> index
  %10 = fir.slice %9, %9, %c1, %c1, %5, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %11 = fir.embox %7(%6) [%10] : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x?xf32>>
  %12 = fir.dummy_scope : !fir.dscope
  %13 = fir.pack_array %11 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.declare %13 dummy_scope %12 arg 1 uniq_name("_QFneg_test_single_element_inner_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %13 to %11 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// A scalar subscript followed by a dimension with more than one element.
// subroutine neg_test_scalar_middle_section(x, n, k)
//   integer :: n, k
//   real :: x(3, n, 2)
//   call repack(x(:, k, :))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine neg_test_scalar_middle_section
//
// CHECK-LABEL:   func.func @_QPneg_test_scalar_middle_section(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_scalar_middle_section(%arg0: !fir.ref<!fir.array<3x?x2xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "k"}) {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFneg_test_scalar_middle_sectionEk") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFneg_test_scalar_middle_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.shape %c3, %5, %c2 : (index, index, index) -> !fir.shape<3>
  %7 = fir.declare %arg0(%6) dummy_scope %0 arg 1 uniq_name("_QFneg_test_scalar_middle_sectionEx") : (!fir.ref<!fir.array<3x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<3x?x2xf32>>
  %8 = fir.load %1 : !fir.ref<i32>
  %9 = fir.convert %8 : (i32) -> i64
  %10 = fir.undefined index
  %11 = fir.slice %c1, %c3, %c1, %9, %10, %10, %c1, %c2, %c1 : (index, index, index, i64, index, index, index, index, index) -> !fir.slice<3>
  %12 = fir.embox %7(%6) [%11] : (!fir.ref<!fir.array<3x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<3x2xf32>>
  %13 = fir.convert %12 : (!fir.box<!fir.array<3x2xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.dummy_scope : !fir.dscope
  %15 = fir.pack_array %13 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %16 = fir.declare %15 dummy_scope %14 arg 1 uniq_name("_QFneg_test_scalar_middle_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %15 to %13 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// A full first dimension followed by a dimension with a non-unit stride.
// subroutine neg_test_strided_outer_section(x, n)
//   integer :: n
//   real :: x(3, n)
//   call repack(x(:, 1:n:2))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine neg_test_strided_outer_section
//
// CHECK-LABEL:   func.func @_QPneg_test_strided_outer_section(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_strided_outer_section(%arg0: !fir.ref<!fir.array<3x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFneg_test_strided_outer_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %c3, %4 : (index, index) -> !fir.shape<2>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFneg_test_strided_outer_sectionEx") : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<3x?xf32>>
  %7 = fir.slice %c1, %c3, %c1, %c1, %3, %c2 : (index, index, index, index, index, index) -> !fir.slice<2>
  %8 = fir.embox %6(%5) [%7] : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<3x?xf32>>
  %9 = fir.convert %8 : (!fir.box<!fir.array<3x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %10 = fir.dummy_scope : !fir.dscope
  %11 = fir.pack_array %9 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %12 = fir.declare %11 dummy_scope %10 arg 1 uniq_name("_QFneg_test_strided_outer_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %11 to %9 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The first triplet stops one element short of the upper bound
// of the dimension.
// subroutine neg_test_ub_minus_one(x, n, m)
//   integer :: n, m
//   real :: x(n, m)
//   call repack(x(1:n-1, 2:3))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine neg_test_ub_minus_one
//
// CHECK-LABEL:   func.func @_QPneg_test_ub_minus_one(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_ub_minus_one(%arg0: !fir.ref<!fir.array<?x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "m"}) {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c1_i32 = arith.constant 1 : i32
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFneg_test_ub_minus_oneEm") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFneg_test_ub_minus_oneEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.load %1 : !fir.ref<i32>
  %7 = fir.convert %6 : (i32) -> index
  %8 = arith.maxsi %7, %c0 : index
  %9 = fir.shape %5, %8 : (index, index) -> !fir.shape<2>
  %10 = fir.declare %arg0(%9) dummy_scope %0 arg 1 uniq_name("_QFneg_test_ub_minus_oneEx") : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<?x?xf32>>
  %11 = arith.subi %3, %c1_i32 overflow<nsw> : i32
  %12 = fir.convert %11 : (i32) -> index
  %13 = fir.slice %c1, %12, %c1, %c2, %c3, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %14 = fir.embox %10(%9) [%13] : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x2xf32>>
  %15 = fir.convert %14 : (!fir.box<!fir.array<?x2xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %16 = fir.dummy_scope : !fir.dscope
  %17 = fir.pack_array %15 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %18 = fir.declare %17 dummy_scope %16 arg 1 uniq_name("_QFneg_test_ub_minus_oneFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %17 to %15 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The first triplet starts one element past the lower bound
// of the dimension.
// subroutine neg_test_shifted_lb(x, l0, u0, n1, k)
//   integer :: l0, u0, n1, k
//   real :: x(l0:u0, n1)
//   call repack(x(l0+1:u0, 1:k))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine neg_test_shifted_lb
//
// CHECK-LABEL:   func.func @_QPneg_test_shifted_lb(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_shifted_lb(%arg0: !fir.ref<!fir.array<?x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "l0"}, %arg2: !fir.ref<i32> {fir.bindc_name = "u0"}, %arg3: !fir.ref<i32> {fir.bindc_name = "n1"}, %arg4: !fir.ref<i32> {fir.bindc_name = "k"}) {
  %c1_i32 = arith.constant 1 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg4 dummy_scope %0 arg 5 uniq_name("_QFneg_test_shifted_lbEk") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFneg_test_shifted_lbEl0") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.declare %arg3 dummy_scope %0 arg 4 uniq_name("_QFneg_test_shifted_lbEn1") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFneg_test_shifted_lbEu0") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %5 = fir.load %2 : !fir.ref<i32>
  %6 = fir.convert %5 : (i32) -> index
  %7 = fir.load %4 : !fir.ref<i32>
  %8 = fir.convert %7 : (i32) -> index
  %9 = arith.subi %8, %6 : index
  %10 = arith.addi %9, %c1 : index
  %11 = arith.maxsi %10, %c0 : index
  %12 = fir.load %3 : !fir.ref<i32>
  %13 = fir.convert %12 : (i32) -> index
  %14 = arith.maxsi %13, %c0 : index
  %15 = fir.shape_shift %6, %11, %c1, %14 : (index, index, index, index) -> !fir.shapeshift<2>
  %16 = fir.declare %arg0(%15) dummy_scope %0 arg 1 uniq_name("_QFneg_test_shifted_lbEx") : (!fir.ref<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.dscope) -> !fir.ref<!fir.array<?x?xf32>>
  %17 = arith.addi %5, %c1_i32 overflow<nsw> : i32
  %18 = fir.convert %17 : (i32) -> index
  %19 = fir.load %1 : !fir.ref<i32>
  %20 = fir.convert %19 : (i32) -> index
  %21 = fir.slice %18, %8, %c1, %c1, %20, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %22 = fir.embox %16(%15) [%21] : (!fir.ref<!fir.array<?x?xf32>>, !fir.shapeshift<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x?xf32>>
  %23 = fir.dummy_scope : !fir.dscope
  %24 = fir.pack_array %22 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %25 = fir.declare %24 dummy_scope %23 arg 1 uniq_name("_QFneg_test_shifted_lbFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %24 to %22 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The innermost dimension of the section is the second dimension of x,
// which is not contiguous.
// subroutine neg_test_scalar_inner_section_innermost(x, n)
//   integer :: n
//   real :: x(3, n, 2)
//   call repack(x(1, :, :))
// contains
//   subroutine repack(x)
//     real :: x(:,:)
//   end subroutine repack
// end subroutine neg_test_scalar_inner_section_innermost
//
// CHECK-LABEL:   func.func @_QPneg_test_scalar_inner_section_innermost(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_scalar_inner_section_innermost(%arg0: !fir.ref<!fir.array<3x?x2xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFneg_test_scalar_inner_section_innermostEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %c3, %4, %c2 : (index, index, index) -> !fir.shape<3>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFneg_test_scalar_inner_section_innermostEx") : (!fir.ref<!fir.array<3x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<3x?x2xf32>>
  %7 = fir.undefined index
  %8 = fir.slice %c1, %7, %7, %c1, %4, %c1, %c1, %c2, %c1 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %9 = fir.embox %6(%5) [%8] : (!fir.ref<!fir.array<3x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<?x2xf32>>
  %10 = fir.convert %9 : (!fir.box<!fir.array<?x2xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %11 = fir.dummy_scope : !fir.dscope
  %12 = fir.pack_array %10 heap innermost : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.declare %12 dummy_scope %11 arg 1 uniq_name("_QFneg_test_scalar_inner_section_innermostFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %12 to %10 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The same as neg_test_partial_inner_section, with fir.rebox. Only the
// first repacking, of the whole array, is removed.
// subroutine neg_test_rebox_partial_inner_section(x, n)
//   integer :: n
//   real :: x(3, n)
//   call repack(x)
// contains
//   subroutine repack(x)
//     use inner
//     real :: x(:,:)
//     call inner_repack2(x(1:2, :))
//   end subroutine repack
// end subroutine neg_test_rebox_partial_inner_section
//
// CHECK-LABEL:   func.func @_QPneg_test_rebox_partial_inner_section(
// CHECK-NOT: fir.pack_array
// CHECK: %[[SECTION:.*]] = fir.rebox %{{.*}} [%{{.*}}]
// CHECK: %[[ACTUAL:.*]] = fir.convert %[[SECTION]]
// CHECK: %[[PACK:.*]] = fir.pack_array %[[ACTUAL]]
// CHECK-NOT: fir.pack_array
// CHECK: fir.unpack_array %[[PACK]] to %[[ACTUAL]]
// CHECK-NOT: fir.unpack_array
func.func @_QPneg_test_rebox_partial_inner_section(%arg0: !fir.ref<!fir.array<3x?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFneg_test_rebox_partial_inner_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %c3, %4 : (index, index) -> !fir.shape<2>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFneg_test_rebox_partial_inner_sectionEx") : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<3x?xf32>>
  %7 = fir.embox %6(%5) : (!fir.ref<!fir.array<3x?xf32>>, !fir.shape<2>) -> !fir.box<!fir.array<3x?xf32>>
  %8 = fir.convert %7 : (!fir.box<!fir.array<3x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %9 = fir.dummy_scope : !fir.dscope
  %10 = fir.pack_array %8 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %11 = fir.declare %10 dummy_scope %9 arg 1 uniq_name("_QFneg_test_rebox_partial_inner_sectionFrepackEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  %12 = fir.rebox %11 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %13:3 = fir.box_dims %12, %c1 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
  %14 = fir.slice %c1, %c2, %c1, %c1, %13#1, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %15 = fir.rebox %12 [%14] : (!fir.box<!fir.array<?x?xf32>>, !fir.slice<2>) -> !fir.box<!fir.array<2x?xf32>>
  %16 = fir.convert %15 : (!fir.box<!fir.array<2x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %17 = fir.dummy_scope : !fir.dscope
  %18 = fir.pack_array %16 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %19 = fir.declare %18 dummy_scope %17 arg 1 uniq_name("_QMinnerFinner_repack2Ex") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %18 to %16 heap : !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %10 to %8 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The first triplet takes the lower bound 1 from the default lower bounds
// of x, and the upper bound from the lower bound and the extent in the box
// of x. It selects the whole dimension only if the lower bound in the box
// is 1.
// CHECK-LABEL:   func.func @neg_test_rebox_mixed_bounds(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @neg_test_rebox_mixed_bounds(%arg0: !fir.box<!fir.array<?x?xf32>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = fir.declare %arg0 uniq_name("x") fortran_attrs<contiguous> : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %1:3 = fir.box_dims %0, %c0 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
  %2 = arith.addi %1#0, %1#1 : index
  %3 = arith.subi %2, %c1 : index
  %4 = fir.slice %c1, %3, %c1, %c1, %c2, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %5 = fir.rebox %0 [%4] : (!fir.box<!fir.array<?x?xf32>>, !fir.slice<2>) -> !fir.box<!fir.array<?x?xf32>>
  %6 = fir.pack_array %5 heap whole : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  fir.unpack_array %6 to %5 heap : !fir.box<!fir.array<?x?xf32>>
  return
}

// The elements of the dummy argument are apart by the size of
// the dynamic type of the actual argument, which may be
// an extension of t.
// subroutine neg_test_polymorphic_actual(x)
//   use types
//   class(t), allocatable :: x(:)
//   call repack(x)
// contains
//   subroutine repack(x)
//     type(t) :: x(:)
//   end subroutine repack
// end subroutine neg_test_polymorphic_actual
//
// CHECK-LABEL:   func.func @_QPneg_test_polymorphic_actual(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_polymorphic_actual(%arg0: !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFneg_test_polymorphic_actualEx") fortran_attrs<allocatable> : (!fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>, !fir.dscope) -> !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>
  %2 = fir.load %1 : !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>
  %3 = fir.rebox %2 : (!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %4 = fir.dummy_scope : !fir.dscope
  %5 = fir.pack_array %3 heap whole : (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %6 = fir.declare %5 dummy_scope %4 arg 1 uniq_name("_QFneg_test_polymorphic_actualFrepackEx") : (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, !fir.dscope) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  fir.unpack_array %5 to %3 heap : !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  return
}

// The same as neg_test_polymorphic_actual, but lowering passes
// the actual argument with fir.convert, because of !dir$ ignore_tkr(t).
// subroutine neg_test_ignore_tkr_polymorphic_actual(x)
//   use inner_ignore_tkr
//   class(t), contiguous :: x(:)
//   call repack_t(x)
// end subroutine neg_test_ignore_tkr_polymorphic_actual
//
// CHECK-LABEL:   func.func @_QPneg_test_ignore_tkr_polymorphic_actual(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_ignore_tkr_polymorphic_actual(%arg0: !fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>> {fir.bindc_name = "x", fir.contiguous}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFneg_test_ignore_tkr_polymorphic_actualEx") fortran_attrs<contiguous> : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, !fir.dscope) -> !fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %2 = fir.rebox %1 : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> !fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %3 = fir.convert %2 : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %4 = fir.dummy_scope : !fir.dscope
  %5 = fir.pack_array %3 heap whole : (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  %6 = fir.declare %5 dummy_scope %4 arg 1 uniq_name("_QMinner_ignore_tkrFrepack_tEx") : (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, !fir.dscope) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  fir.unpack_array %5 to %3 heap : !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
  return
}

// The elements of the dummy argument are apart by the size of
// pdt(8), not pdt(4).
// subroutine neg_test_kind_mismatch_actual(x)
//   use inner_ignore_tkr
//   type(pdt(8)), allocatable :: x(:)
//   call repack_pdt(x)
// end subroutine neg_test_kind_mismatch_actual
//
// CHECK-LABEL:   func.func @_QPneg_test_kind_mismatch_actual(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_kind_mismatch_actual(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTpdtK8{a:f64}>>>>> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFneg_test_kind_mismatch_actualEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTpdtK8{a:f64}>>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTpdtK8{a:f64}>>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTpdtK8{a:f64}>>>>>
  %3 = fir.rebox %2 : (!fir.box<!fir.heap<!fir.array<?x!fir.type<_QMtypesTpdtK8{a:f64}>>>>) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTpdtK4{a:f32}>>>
  %4 = fir.dummy_scope : !fir.dscope
  %5 = fir.pack_array %3 heap whole : (!fir.box<!fir.array<?x!fir.type<_QMtypesTpdtK4{a:f32}>>>) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTpdtK4{a:f32}>>>
  %6 = fir.declare %5 dummy_scope %4 arg 1 uniq_name("_QMinner_ignore_tkrFrepack_pdtEx") : (!fir.box<!fir.array<?x!fir.type<_QMtypesTpdtK4{a:f32}>>>, !fir.dscope) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTpdtK4{a:f32}>>>
  fir.unpack_array %5 to %3 heap : !fir.box<!fir.array<?x!fir.type<_QMtypesTpdtK4{a:f32}>>>
  return
}

// The elements of the dummy argument are apart by the size of
// real(8), not real(4).
// subroutine neg_test_ignore_tkr_actual(x)
//   use inner_ignore_tkr
//   real(8), contiguous :: x(:)
//   call repack_real(x)
// end subroutine neg_test_ignore_tkr_actual
//
// CHECK-LABEL:   func.func @_QPneg_test_ignore_tkr_actual(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_ignore_tkr_actual(%arg0: !fir.box<!fir.array<?xf64>> {fir.bindc_name = "x", fir.contiguous}) {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.box_addr %arg0 : (!fir.box<!fir.array<?xf64>>) -> !fir.ref<!fir.array<?xf64>>
  %2:3 = fir.box_dims %arg0, %c0 : (!fir.box<!fir.array<?xf64>>, index) -> (index, index, index)
  %3 = fir.shape_shift %c1, %2#1 : (index, index) -> !fir.shapeshift<1>
  %4 = fir.declare %1(%3) dummy_scope %0 arg 1 uniq_name("_QFneg_test_ignore_tkr_actualEx") fortran_attrs<contiguous> : (!fir.ref<!fir.array<?xf64>>, !fir.shapeshift<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf64>>
  %5 = fir.embox %4(%3) : (!fir.ref<!fir.array<?xf64>>, !fir.shapeshift<1>) -> !fir.box<!fir.array<?xf64>>
  %6 = fir.convert %5 : (!fir.box<!fir.array<?xf64>>) -> !fir.box<!fir.array<?xf32>>
  %7 = fir.dummy_scope : !fir.dscope
  %8 = fir.pack_array %6 heap whole : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %9 = fir.declare %8 dummy_scope %7 arg 1 uniq_name("_QMinner_ignore_tkrFrepack_realEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  fir.unpack_array %8 to %6 heap : !fir.box<!fir.array<?xf32>>
  return
}

// fir.rebox computes the element size of the CHARACTER(*) dummy
// argument from the length of the characters of the actual argument
// and kind 1, so its elements are 3 bytes long and 12 bytes apart.
// subroutine neg_test_ignore_tkr_char_allocatable(x)
//   use inner_ignore_tkr
//   character(kind=4, len=3), allocatable :: x(:)
//   call repack_char(x)
// end subroutine neg_test_ignore_tkr_char_allocatable
//
// CHECK-LABEL:   func.func @_QPneg_test_ignore_tkr_char_allocatable(
// CHECK: fir.pack_array
// CHECK: fir.unpack_array
func.func @_QPneg_test_ignore_tkr_char_allocatable(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<4,3>>>>> {fir.bindc_name = "x"}) {
  %c3 = arith.constant 3 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 typeparams %c3 dummy_scope %0 arg 1 uniq_name("_QFneg_test_ignore_tkr_char_allocatableEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<4,3>>>>>, index, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<4,3>>>>>
  %2 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<4,3>>>>>
  %3 = fir.rebox %2 : (!fir.box<!fir.heap<!fir.array<?x!fir.char<4,3>>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %4 = fir.dummy_scope : !fir.dscope
  %5 = fir.pack_array %3 heap whole : (!fir.box<!fir.array<?x!fir.char<1,?>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %6 = fir.declare %5 dummy_scope %4 arg 1 uniq_name("_QMinner_ignore_tkrFrepack_charEx") : (!fir.box<!fir.array<?x!fir.char<1,?>>>, !fir.dscope) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  fir.unpack_array %5 to %3 heap : !fir.box<!fir.array<?x!fir.char<1,?>>>
  return
}

// Test a long chain of fir.pack_array operations.
// The rewriter used to use a down-top traversal that optimized
// fir.pack_array operations starting from the innermost one.
// The rewriter did not converge in 10 (default) iterations
// causing the pass to report a failure.
// A top-down traversal should fix this an allow optimizing
// all the repackings.
// CHECK-LABEL:   func.func @test_long_chain(
// CHECK-NOT: fir.pack_array
// CHECK-NOT: fir.unpack_array
func.func @test_long_chain(%pred: i1) {
  %c10 = arith.constant 10 : index
  %3 = fir.dummy_scope : !fir.dscope
  %4 = fir.address_of(@aaa) : !fir.ref<!fir.array<10x10xi32>>
  %5 = fir.shape %c10, %c10 : (index, index) -> !fir.shape<2>
  %6 = fir.declare %4(%5) uniq_name("aaa") : (!fir.ref<!fir.array<10x10xi32>>, !fir.shape<2>) -> !fir.ref<!fir.array<10x10xi32>>
  %9 = fir.embox %6(%5) : (!fir.ref<!fir.array<10x10xi32>>, !fir.shape<2>) -> !fir.box<!fir.array<10x10xi32>>
  %10 = fir.convert %9 : (!fir.box<!fir.array<10x10xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %11 = fir.dummy_scope : !fir.dscope
  %12 = fir.pack_array %10 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %13 = fir.declare %12 dummy_scope %11 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %14 = fir.rebox %13 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  cf.cond_br %pred, ^bb17, ^bb1
^bb1:  // pred: ^bb0
  %20 = fir.dummy_scope : !fir.dscope
  %21 = fir.pack_array %14 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %22 = fir.declare %21 dummy_scope %20 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %23 = fir.rebox %22 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %28 = fir.dummy_scope : !fir.dscope
  %29 = fir.pack_array %23 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %30 = fir.declare %29 dummy_scope %28 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %31 = fir.rebox %30 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  cf.cond_br %pred, ^bb16, ^bb2
^bb2:  // pred: ^bb1
  %37 = fir.dummy_scope : !fir.dscope
  %38 = fir.pack_array %31 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %39 = fir.declare %38 dummy_scope %37 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %40 = fir.rebox %39 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %45 = fir.dummy_scope : !fir.dscope
  %46 = fir.pack_array %40 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %47 = fir.declare %46 dummy_scope %45 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %48 = fir.rebox %47 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  cf.cond_br %pred, ^bb15, ^bb3
^bb3:  // pred: ^bb2
  %54 = fir.dummy_scope : !fir.dscope
  %55 = fir.pack_array %48 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %56 = fir.declare %55 dummy_scope %54 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %57 = fir.rebox %56 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %62 = fir.dummy_scope : !fir.dscope
  %63 = fir.pack_array %57 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %64 = fir.declare %63 dummy_scope %62 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %65 = fir.rebox %64 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  cf.cond_br %pred, ^bb14, ^bb4
^bb4:  // pred: ^bb3
  %71 = fir.dummy_scope : !fir.dscope
  %72 = fir.pack_array %65 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %73 = fir.declare %72 dummy_scope %71 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %74 = fir.rebox %73 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %79 = fir.dummy_scope : !fir.dscope
  %80 = fir.pack_array %74 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %81 = fir.declare %80 dummy_scope %79 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %82 = fir.rebox %81 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  cf.cond_br %pred, ^bb13, ^bb5
^bb5:  // pred: ^bb4
  %88 = fir.dummy_scope : !fir.dscope
  %89 = fir.pack_array %82 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %90 = fir.declare %89 dummy_scope %88 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %91 = fir.rebox %90 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %96 = fir.dummy_scope : !fir.dscope
  %97 = fir.pack_array %91 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %98 = fir.declare %97 dummy_scope %96 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %99 = fir.rebox %98 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  cf.cond_br %pred, ^bb12, ^bb6
^bb6:  // pred: ^bb5
  %105 = fir.dummy_scope : !fir.dscope
  %106 = fir.pack_array %99 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %107 = fir.declare %106 dummy_scope %105 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %108 = fir.rebox %107 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %113 = fir.dummy_scope : !fir.dscope
  %114 = fir.pack_array %108 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %115 = fir.declare %114 dummy_scope %113 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %116 = fir.rebox %115 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  cf.cond_br %pred, ^bb11, ^bb7
^bb7:  // pred: ^bb6
  %122 = fir.dummy_scope : !fir.dscope
  %123 = fir.pack_array %116 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %124 = fir.declare %123 dummy_scope %122 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %125 = fir.rebox %124 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %130 = fir.dummy_scope : !fir.dscope
  %131 = fir.pack_array %125 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  %132 = fir.declare %131 dummy_scope %130 uniq_name("aaa") : (!fir.box<!fir.array<?x?xi32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xi32>>
  %133 = fir.rebox %132 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  cf.cond_br %pred, ^bb9, ^bb8
^bb8:  // pred: ^bb7
  %139 = fir.dummy_scope : !fir.dscope
  %140 = fir.pack_array %133 heap innermost : (!fir.box<!fir.array<?x?xi32>>) -> !fir.box<!fir.array<?x?xi32>>
  fir.unpack_array %140 to %133 heap : !fir.box<!fir.array<?x?xi32>>
  cf.br ^bb9
^bb9:  // 2 preds: ^bb7, ^bb8
  fir.unpack_array %131 to %125 heap : !fir.box<!fir.array<?x?xi32>>
  cf.br ^bb10
^bb10:  // pred: ^bb9
  fir.unpack_array %123 to %116 heap : !fir.box<!fir.array<?x?xi32>>
  cf.br ^bb11
^bb11:  // 2 preds: ^bb6, ^bb10
  fir.unpack_array %114 to %108 heap : !fir.box<!fir.array<?x?xi32>>
  fir.unpack_array %106 to %99 heap : !fir.box<!fir.array<?x?xi32>>
  cf.br ^bb12
^bb12:  // 2 preds: ^bb5, ^bb11
  fir.unpack_array %97 to %91 heap : !fir.box<!fir.array<?x?xi32>>
  fir.unpack_array %89 to %82 heap : !fir.box<!fir.array<?x?xi32>>
  cf.br ^bb13
^bb13:  // 2 preds: ^bb4, ^bb12
  fir.unpack_array %80 to %74 heap : !fir.box<!fir.array<?x?xi32>>
  fir.unpack_array %72 to %65 heap : !fir.box<!fir.array<?x?xi32>>
  cf.br ^bb14
^bb14:  // 2 preds: ^bb3, ^bb13
  fir.unpack_array %63 to %57 heap : !fir.box<!fir.array<?x?xi32>>
  fir.unpack_array %55 to %48 heap : !fir.box<!fir.array<?x?xi32>>
  cf.br ^bb15
^bb15:  // 2 preds: ^bb2, ^bb14
  fir.unpack_array %46 to %40 heap : !fir.box<!fir.array<?x?xi32>>
  fir.unpack_array %38 to %31 heap : !fir.box<!fir.array<?x?xi32>>
  cf.br ^bb16
^bb16:  // 2 preds: ^bb1, ^bb15
  fir.unpack_array %29 to %23 heap : !fir.box<!fir.array<?x?xi32>>
  fir.unpack_array %21 to %14 heap : !fir.box<!fir.array<?x?xi32>>
  cf.br ^bb17
^bb17:  // 2 preds: ^bb0, ^bb16
  fir.unpack_array %12 to %10 heap : !fir.box<!fir.array<?x?xi32>>
  return
}
