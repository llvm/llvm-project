! RUN: %flang_fc1 -emit-fir %s -o - | FileCheck %s
! RUN: bbc -emit-fir %s -o - | FileCheck %s --check-prefix=FIR-CHECK

subroutine trans_test(store, word)
    ! CHECK-LABEL: func @_QPtrans_test(
    ! CHECK-SAME:                      %[[VAL_0:.*]]: !fir.ref<i32>{{.*}}, %[[VAL_1:.*]]: !fir.ref<f32>{{.*}}) {
    ! CHECK-DAG:     %[[store:.*]] = fir.declare %[[VAL_0]] {{.*}}uniq_name("_QFtrans_testEstore")
    ! CHECK-DAG:     %[[word:.*]] = fir.declare %[[VAL_1]] {{.*}}uniq_name("_QFtrans_testEword")
    ! CHECK:         %[[LOADED:.*]] = fir.load %[[word]] : !fir.ref<f32>
    ! CHECK:         %[[VAL:.*]] = arith.bitcast %[[LOADED]] : f32 to i32
    ! CHECK:         fir.store %[[VAL]] to %[[store]] : !fir.ref<i32>
    ! CHECK-NOT:     fir.call @_FortranATransfer
    ! CHECK:         return
    ! CHECK:       }
    integer :: store
    real :: word
    store = transfer(word, store)
  end subroutine

  ! CHECK-LABEL: func @_QPtrans_test2(
  subroutine trans_test2(store, word)
    ! CHECK-DAG:     %[[RESULT_BOX:.*]] = fir.alloca !fir.box<!fir.heap<!fir.array<?xi32>>>
    ! CHECK-DAG:     %[[storeDecl:.*]] = fir.declare {{.*}}uniq_name("_QFtrans_test2Estore")
    ! CHECK-DAG:     %[[wordDecl:.*]] = fir.declare {{.*}}uniq_name("_QFtrans_test2Eword")
    ! CHECK:         fir.call @_FortranATransferSize({{.*}}) {{.*}}: (!fir.ref<!fir.box<none>>, !fir.box<none>, !fir.box<none>, !fir.ref<i8>, i32, i64) -> ()
    ! CHECK:         fir.call @_FortranAAssignSimple(
    ! CHECK:         fir.freemem
    ! CHECK:         return
    integer :: store(3)
    real :: word
    store = transfer(word, store, 3)
  end subroutine

  integer function trans_test3(p)
    ! CHECK-LABEL: func @_QPtrans_test3(
    ! CHECK-SAME:                       %[[VAL_0:.*]]: !fir.ref<i32>{{.*}}) -> i32 {
    ! CHECK-DAG:     %[[pDecl:.*]] = fir.declare %[[VAL_0]] {{.*}}uniq_name("_QFtrans_test3Ep")
    ! CHECK-DAG:     %[[tDecl:.*]] = fir.declare {{.*}}uniq_name("_QFtrans_test3Et")
    ! CHECK:         fir.call @_FortranATransfer({{.*}}) {{.*}}: (!fir.ref<!fir.box<none>>, !fir.box<none>, !fir.box<none>, !fir.ref<i8>, i32) -> ()
    ! CHECK:         fir.copy {{.*}} to %[[tDecl]] no_overlap
    ! CHECK:         %[[x_field:.*]] = fir.coordinate_of %[[tDecl]], x
    ! CHECK:         %[[x_val:.*]] = fir.load %[[x_field]] : !fir.ref<i32>
    ! CHECK:         return %{{.*}} : i32
    ! CHECK:       }
    type obj
      integer :: x
    end type
    type (obj) :: t
    integer :: p
    t = transfer(p, t)
    trans_test3 = t%x
  end function

  ! Scalar same-size transfer (f64 -> i64) is inlined as fir.load + arith.bitcast.
  subroutine trans_test_r8_to_i8(store, word)
    ! CHECK-LABEL: func @_QPtrans_test_r8_to_i8(
    ! CHECK-SAME:    %[[RES:.*]]: !fir.ref<i64>{{.*}}, %[[SRC:.*]]: !fir.ref<f64>{{.*}}) {
    ! CHECK-DAG:     %[[store:.*]] = fir.declare %[[RES]] {{.*}}uniq_name("_QFtrans_test_r8_to_i8Estore")
    ! CHECK-DAG:     %[[word:.*]] = fir.declare %[[SRC]] {{.*}}uniq_name("_QFtrans_test_r8_to_i8Eword")
    ! CHECK:         %[[LOADED:.*]] = fir.load %[[word]] : !fir.ref<f64>
    ! CHECK:         %[[VAL:.*]] = arith.bitcast %[[LOADED]] : f64 to i64
    ! CHECK:         fir.store %[[VAL]] to %[[store]] : !fir.ref<i64>
    ! CHECK-NOT:     fir.call @_FortranATransfer
    ! CHECK:         return
    ! CHECK:       }
    integer(8) :: store
    real(8) :: word
    store = transfer(word, store)
  end subroutine

  ! BIND(C) struct (c_ptr) to integer(8): same byte size, inlined via
  ! address-level reinterpret. Covers the c_devptr pattern on CUDA device code.
  subroutine trans_test_cptr_to_i8(store, src)
    ! CHECK-LABEL: func @_QPtrans_test_cptr_to_i8(
    ! CHECK:         %[[srcDecl:.*]] = fir.declare {{.*}}uniq_name("_QFtrans_test_cptr_to_i8Esrc")
    ! CHECK:         %[[storeDecl:.*]] = fir.declare {{.*}}uniq_name("_QFtrans_test_cptr_to_i8Estore")
    ! CHECK:         %[[CAST:.*]] = fir.convert %[[srcDecl]] : (!fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>>) -> !fir.ref<i64>
    ! CHECK:         %[[VAL:.*]] = fir.load %[[CAST]] : !fir.ref<i64>
    ! CHECK:         fir.store %[[VAL]] to %[[storeDecl]] : !fir.ref<i64>
    ! CHECK-NOT:     fir.call @_FortranATransfer
    ! CHECK:         return
    ! CHECK:       }
    use iso_c_binding
    integer(8) :: store
    type(c_ptr) :: src
    store = transfer(src, store)
  end subroutine

  ! Different-size scalar transfer (i32 -> i64) falls back to runtime.
  subroutine trans_test_diff_size(store, src)
    ! CHECK-LABEL: func @_QPtrans_test_diff_size(
    ! CHECK:         fir.call @_FortranATransfer(
    ! CHECK:         return
    ! CHECK:       }
    integer(8) :: store
    integer(4) :: src
    store = transfer(src, store)
  end subroutine

  ! Array mold without SIZE: result is rank-1 array, must use runtime.
  subroutine trans_test_array_mold(src, result)
    ! CHECK-LABEL: func @_QPtrans_test_array_mold(
    ! CHECK:         fir.call @_FortranATransfer(
    ! CHECK:         return
    ! CHECK:       }
    real :: src
    integer, allocatable :: result(:)
    integer :: mold(4)
    result = transfer(src, mold)
  end subroutine

  ! Allocatable mold: must use runtime.
  subroutine trans_test_alloc_mold(src, result)
    ! CHECK-LABEL: func @_QPtrans_test_alloc_mold(
    ! CHECK:         fir.call @_FortranATransfer(
    ! CHECK:         return
    ! CHECK:       }
    real :: src
    integer, allocatable :: mold(:)
    integer, allocatable :: result(:)
    result = transfer(src, mold)
  end subroutine

  ! POINTER source: descriptor is unpacked before reaching genTransfer,
  ! so the inline optimization applies.
  subroutine trans_test_pointer_source(store, src)
    ! CHECK-LABEL: func @_QPtrans_test_pointer_source(
    ! CHECK:         fir.load {{.*}} : !fir.ref<!fir.box<!fir.ptr<f32>>>
    ! CHECK:         fir.box_addr
    ! CHECK:         %[[VAL:.*]] = fir.load {{.*}} : !fir.ptr<f32>
    ! CHECK:         arith.bitcast %[[VAL]] : f32 to i32
    ! CHECK-NOT:     fir.call @_FortranATransfer
    ! CHECK:         return
    ! CHECK:       }
    integer :: store
    real, pointer :: src
    store = transfer(src, store)
  end subroutine

  ! ALLOCATABLE source: descriptor is unpacked before reaching genTransfer,
  ! so the inline optimization applies.
  subroutine trans_test_alloc_source(store, src)
    ! CHECK-LABEL: func @_QPtrans_test_alloc_source(
    ! CHECK:         fir.load {{.*}} : !fir.ref<!fir.box<!fir.heap<f32>>>
    ! CHECK:         fir.box_addr
    ! CHECK:         %[[VAL:.*]] = fir.load {{.*}} : !fir.heap<f32>
    ! CHECK:         arith.bitcast %[[VAL]] : f32 to i32
    ! CHECK-NOT:     fir.call @_FortranATransfer
    ! CHECK:         return
    ! CHECK:       }
    integer :: store
    real, allocatable :: src
    store = transfer(src, store)
  end subroutine

  ! TRANSFER into a SEQUENCE derived type with tail padding: the assignment back
  ! to the derived-type variable must use fir.copy (full storage size including
  ! tail padding) rather than a field-by-field copy that silently drops padding.
  subroutine trans_test_seq_tail_pad(raw, x)
    ! CHECK-LABEL: func @_QPtrans_test_seq_tail_pad(
    ! CHECK:         %[[xDecl:.*]] = fir.declare {{.*}}uniq_name("_QFtrans_test_seq_tail_padEx")
    ! CHECK:         fir.call @_FortranATransfer(
    ! CHECK:         fir.copy {{.*}} to %[[xDecl]] no_overlap : !fir.ref<!fir.type<_QFtrans_test_seq_tail_padTt,sequence{a:i32,b:i8}>>, !fir.ref<!fir.type<_QFtrans_test_seq_tail_padTt,sequence{a:i32,b:i8}>>
    ! CHECK-NOT:     fir.coordinate_of
    ! CHECK:         return
    ! CHECK:       }
    ! FIR-CHECK-LABEL: func @_QPtrans_test_seq_tail_pad(
    ! FIR-CHECK:         %[[rawDecl:.*]] = fir.declare {{.*}}uniq_name("_QFtrans_test_seq_tail_padEraw")
    ! FIR-CHECK:         %[[xDecl:.*]] = fir.declare {{.*}}uniq_name("_QFtrans_test_seq_tail_padEx")
    ! FIR-CHECK-DAG:     %[[src:.*]] = fir.convert %[[rawDecl]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
    ! FIR-CHECK-DAG:     %[[dst:.*]] = fir.convert %[[xDecl]] : (!fir.ref<!fir.type<_QFtrans_test_seq_tail_padTt,sequence{a:i32,b:i8}>>) -> !fir.ref<!fir.array<8xi8>>
    ! FIR-CHECK:         fir.copy %[[src]] to %[[dst]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
    ! FIR-CHECK-NOT:     fir.copy
    ! FIR-CHECK-NOT:     fir.coordinate_of
    ! FIR-CHECK:         return
    ! FIR-CHECK:       }
    use iso_c_binding, only: c_int, c_int8_t
    type :: t
      sequence
      integer(c_int)    :: a
      integer(c_int8_t) :: b
    end type
    character(len=8), intent(inout) :: raw
    type(t), intent(out)            :: x
    x = transfer(raw, x)
  end subroutine

  ! The inlined TRANSFER results must not be evaluated directly into a
  ! VOLATILE variable: both writes must stay volatile.
  subroutine trans_test_volatile_lhs(out, a, b)
    ! FIR-CHECK-LABEL: func @_QPtrans_test_volatile_lhs(
    ! FIR-CHECK:         %[[outDecl:.*]] = fir.declare {{.*}}uniq_name("_QFtrans_test_volatile_lhsEout")
    ! FIR-CHECK:         fir.copy
    ! FIR-CHECK:         %[[out1:.*]] = fir.convert %[[outDecl]] : (!fir.ref<!fir.char<1,8>, volatile>) -> !llvm.ptr
    ! FIR-CHECK:         "llvm.intr.memmove"(%[[out1]], %{{.*}}, %{{.*}}) <{isVolatile = true}>
    ! FIR-CHECK:         fir.copy
    ! FIR-CHECK:         %[[out2:.*]] = fir.convert %[[outDecl]] : (!fir.ref<!fir.char<1,8>, volatile>) -> !llvm.ptr
    ! FIR-CHECK:         "llvm.intr.memmove"(%[[out2]], %{{.*}}, %{{.*}}) <{isVolatile = true}>
    ! FIR-CHECK:         return
    character(8), volatile :: out
    integer(8) :: a, b
    out = transfer(a, out)
    out = transfer(b, out)
  end subroutine
