! Test lowering of array variables initialized with a scalar constant, which is
! represented as a splat: numeric and logical globals get a dense splat,
! character and derived type globals get one fir.insert_on_range over the whole
! array.
! RUN: %flang_fc1 -emit-hlfir -o - %s | FileCheck %s
! RUN: %flang_fc1 -emit-llvm -o - %s | FileCheck %s --check-prefix=LLVM

module m
  type t
    integer :: n
    real :: x
  end type
  real(8) :: r(-2:2, 3) = 1.5d0
  complex :: c(2) = (1.0, -2.0)
  logical :: l(3) = .true.
  character(len=4) :: s(3, 2) = 'ab'
  character(len=2) :: b(0:2) = 'x'
  type(t) :: d(2, 3) = t(4, 2.5)
  ! A component whose default initializer is a scalar.
  type u
    integer :: a(3) = 7
  end type
  type(u) :: v(2)
end module

subroutine s()
  ! Saved local.
  integer :: k(3) = -1
  call sink(k)
end subroutine

! The full range is zero based whatever the lower bounds.
! CHECK-LABEL: fir.global @_QMmEb {{.*}} : !fir.array<3x!fir.char<1,2>> {
! CHECK: %[[B0:.*]] = fir.undefined !fir.array<3x!fir.char<1,2>>
! CHECK: %[[X:.*]] = fir.string_lit "x "(2) : !fir.char<1,2>
! CHECK: %[[B:.*]] = fir.insert_on_range %[[B0]], %[[X]] from (0) to (2)
! CHECK: fir.has_value %[[B]]

! CHECK: fir.global @_QMmEc(dense<(1.000000e+00,-2.000000e+00)> : tensor<2xcomplex<f32>>) {{.*}} : !fir.array<2xcomplex<f32>>

! CHECK-LABEL: fir.global @_QMmEd {{.*}} : !fir.array<2x3x!fir.type<_QMmTt{n:i32,x:f32}>> {
! CHECK: %[[D0:.*]] = fir.undefined !fir.array<2x3x!fir.type<_QMmTt{n:i32,x:f32}>>
! CHECK: %[[T:.*]] = fir.insert_value %{{.*}}, %{{.*}}, ["x", !fir.type<_QMmTt{n:i32,x:f32}>]
! CHECK: %[[D:.*]] = fir.insert_on_range %[[D0]], %[[T]] from (0, 0) to (1, 2)
! CHECK: fir.has_value %[[D]]

! LLVM: @_QMmEd = global [3 x [2 x %_QMmTt]] {{\[\[}}2 x %_QMmTt] [%_QMmTt { i32 4, float 2.500000e+00 }, %_QMmTt { i32 4, float 2.500000e+00 }], [2 x %_QMmTt] [%_QMmTt { i32 4, float 2.500000e+00 }, %_QMmTt { i32 4, float 2.500000e+00 }], [2 x %_QMmTt] [%_QMmTt { i32 4, float 2.500000e+00 }, %_QMmTt { i32 4, float 2.500000e+00 }]]

! CHECK-DAG: fir.global @_QMmEl(dense<1> : tensor<3xi32>) {{.*}} : !fir.array<3x!fir.logical<4>>
! CHECK-DAG: fir.global @_QMmEr(dense<1.500000e+00> : tensor<3x5xf64>) {{.*}} : !fir.array<5x3xf64>

! CHECK-LABEL: fir.global @_QMmEs {{.*}} : !fir.array<3x2x!fir.char<1,4>> {
! CHECK: %[[S0:.*]] = fir.undefined !fir.array<3x2x!fir.char<1,4>>
! CHECK: %[[AB:.*]] = fir.string_lit "ab  "(4) : !fir.char<1,4>
! CHECK: %[[S:.*]] = fir.insert_on_range %[[S0]], %[[AB]] from (0, 0) to (2, 1)
! CHECK: fir.has_value %[[S]]

! CHECK-LABEL: fir.global @_QMmEv {{.*}} : !fir.array<2x!fir.type<_QMmTu{a:!fir.array<3xi32>}>> {
! CHECK: %[[A0:.*]] = fir.undefined !fir.array<3xi32>
! CHECK: %[[SEVEN:.*]] = arith.constant 7 : i32
! CHECK: %[[A:.*]] = fir.insert_on_range %[[A0]], %[[SEVEN]] from (0) to (2)
! CHECK: %[[U:.*]] = fir.insert_value %{{.*}}, %[[A]], ["a", !fir.type<_QMmTu{a:!fir.array<3xi32>}>]
! CHECK: %[[V:.*]] = fir.insert_on_range %{{.*}}, %[[U]] from (0) to (1)
! CHECK: fir.has_value %[[V]]

! CHECK: fir.global internal @_QFsEk(dense<-1> : tensor<3xi32>) {{.*}} : !fir.array<3xi32>
