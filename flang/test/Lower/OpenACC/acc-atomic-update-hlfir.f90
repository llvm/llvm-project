! This test checks lowering of atomic and atomic update constructs with HLFIR
! RUN: bbc -fopenacc -emit-hlfir %s -o - | FileCheck %s
! RUN: %flang_fc1 -emit-hlfir -fopenacc %s -o - | FileCheck %s

!CHECK-LABEL: @_QPsb
subroutine sb
!CHECK:   %[[W_REF:.*]] = fir.alloca i32 <{bindc_name = "w", uniq_name = "_QFsbEw"}>
!CHECK:   %[[W_DECL:.*]]:2 = hlfir.declare %[[W_REF]] uniq_name("_QFsbEw") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
!CHECK:   %[[X_REF:.*]] = fir.alloca i32 <{bindc_name = "x", uniq_name = "_QFsbEx"}>
!CHECK:   %[[X_DECL:.*]]:2 = hlfir.declare %[[X_REF]] uniq_name("_QFsbEx") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
!CHECK:   %[[Y_REF:.*]] = fir.alloca i32 <{bindc_name = "y", uniq_name = "_QFsbEy"}>
!CHECK:   %[[Y_DECL:.*]]:2 = hlfir.declare %[[Y_REF]] uniq_name("_QFsbEy") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
!CHECK:   %[[Z_REF:.*]] = fir.alloca i32 <{bindc_name = "z", uniq_name = "_QFsbEz"}>
!CHECK:   %[[Z_DECL:.*]]:2 = hlfir.declare %[[Z_REF]] uniq_name("_QFsbEz") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
  integer :: w, x, y, z

!CHECK:   %[[Y_VAL:.*]] = fir.load %[[Y_DECL]]#0 : !fir.ref<i32>
!CHECK:   acc.atomic.update   %[[X_DECL]]#0 : !fir.ref<i32> {
!CHECK:   ^bb0(%[[ARG_X:.*]]: i32):
!CHECK:     %[[X_UPDATE_VAL:.*]] = arith.addi %[[ARG_X]], %[[Y_VAL]] : i32
!CHECK:     acc.yield %[[X_UPDATE_VAL]] : i32
!CHECK:   }
  !$acc atomic update
    x = x + y

!CHECK:   %[[Y_VAL:.*]] = fir.load %[[Y_DECL]]#0 : !fir.ref<i32>
!CHECK:   acc.atomic.update %[[X_DECL]]#0 : !fir.ref<i32> {
!CHECK:   ^bb0(%[[ARG_X:.*]]: i32):
!CHECK:     %[[X_UPDATE_VAL:.*]] = arith.ori %[[ARG_X]], %[[Y_VAL]] : i32
!CHECK:     acc.yield %[[X_UPDATE_VAL]] : i32
!CHECK:   }
  !$acc atomic update
    x = ior(x,y)

!CHECK:   %[[W_VAL:.*]] = fir.load %[[W_DECL]]#0 : !fir.ref<i32>
!CHECK:   %[[X_VAL:.*]] = fir.load %[[X_DECL]]#0 : !fir.ref<i32>
!CHECK:   %[[Y_VAL:.*]] = fir.load %[[Y_DECL]]#0 : !fir.ref<i32>
!CHECK:   acc.atomic.update %[[Z_DECL]]#0 : !fir.ref<i32> {
!CHECK:   ^bb0(%[[ARG_Z:.*]]: i32):
!CHECK:     %[[WX_MIN:.*]] = arith.minsi %[[W_VAL]], %[[X_VAL]] : i32
!CHECK:     %[[WXY_MIN:.*]] = arith.minsi %[[WX_MIN]], %[[Y_VAL]] : i32
!CHECK:     %[[WXYZ_MIN:.*]] = arith.minsi %[[WXY_MIN]], %[[ARG_Z]] : i32
!CHECK:     acc.yield %[[WXYZ_MIN]] : i32
!CHECK:   }
  !$acc atomic update
    z = min(w,x,y,z)

!CHECK:   return
end subroutine

! A MIN or MAX argument that may be absent is resolved before the atomic
! region, which has no control flow.

!CHECK-LABEL: @_QPatomic_max_optional
!CHECK:   %[[A:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_optionalEa")
!CHECK:   %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_optionalEx")
!CHECK:   %[[Y:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_optionalEy")
!CHECK:   %[[Y_VAL:.*]] = fir.load %[[Y]]#0 : !fir.ref<i32>
!CHECK:   %[[X_PRESENT:.*]] = fir.is_present %[[X]]#0 : (!fir.ref<i32>) -> i1
!CHECK:   %[[X_VAL:.*]] = fir.if %[[X_PRESENT]] -> (i32) {
!CHECK:     %[[X_LOAD:.*]] = fir.load %[[X]]#0 : !fir.ref<i32>
!CHECK:     fir.result %[[X_LOAD]] : i32
!CHECK:   } else {
!CHECK:     fir.result %[[Y_VAL]] : i32
!CHECK:   }
!CHECK:   acc.atomic.update %[[A]]#0 : !fir.ref<i32> {
!CHECK:   ^bb0(%[[ARG:.*]]: i32):
!CHECK:     %[[MAX1:.*]] = arith.maxsi %[[ARG]], %[[Y_VAL]] : i32
!CHECK:     %[[MAX2:.*]] = arith.maxsi %[[MAX1]], %[[X_VAL]] : i32
!CHECK:     acc.yield %[[MAX2]] : i32
!CHECK:   }
subroutine atomic_max_optional(a, y, x)
  integer, optional :: a, y, x
  !$acc atomic update
  a = max(a, y, x)
end subroutine

! The updated variable is present, even as an OPTIONAL third argument.

!CHECK-LABEL: @_QPatomic_max_optional_last
!CHECK:   acc.atomic.update %{{.*}} : !fir.ref<i32> {
!CHECK:   ^bb0(%[[ARG:.*]]: i32):
!CHECK-NOT: fir.is_present
!CHECK:     %[[MAX:.*]] = arith.maxsi %{{.*}}, %[[ARG]] : i32
!CHECK:     acc.yield %[[MAX]] : i32
!CHECK:   }
subroutine atomic_max_optional_last(a, x)
  integer, optional :: a, x
  !$acc atomic update
  a = max(x, x, a)
end subroutine

! The argument keyword, not the position, tells which argument may be absent.

!CHECK-LABEL: @_QPatomic_max_optional_keyword
!CHECK:   %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_optional_keywordEx")
!CHECK:   %[[X_PRESENT:.*]] = fir.is_present %[[X]]#0 : (!fir.ref<i32>) -> i1
!CHECK:   fir.if %[[X_PRESENT]] -> (i32) {
!CHECK:   acc.atomic.update
subroutine atomic_max_optional_keyword(a, y, x)
  integer, optional :: a, y, x
  !$acc atomic update
  a = max(a, a3=x, a2=y)
end subroutine

! An unallocated allocatable or a disassociated pointer is also absent.

!CHECK-LABEL: @_QPatomic_max_allocatable
!CHECK:   %[[A:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_allocatableEa")
!CHECK:   %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_allocatableEx")
!CHECK:   %[[Y:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_allocatableEy")
!CHECK:   %[[Y_VAL:.*]] = fir.load %[[Y]]#0 : !fir.ref<i32>
!CHECK:   %[[X_BOX:.*]] = fir.load %[[X]]#0 : !fir.ref<!fir.box<!fir.heap<i32>>>
!CHECK:   %[[X_ADDR:.*]] = fir.box_addr %[[X_BOX]] : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
!CHECK:   %[[X_INT:.*]] = fir.convert %[[X_ADDR]] : (!fir.heap<i32>) -> i64
!CHECK:   %[[X_ALLOCATED:.*]] = arith.cmpi ne, %[[X_INT]], %{{.*}} : i64
!CHECK:   %[[X_VAL:.*]] = fir.if %[[X_ALLOCATED]] -> (i32) {
!CHECK:     %[[X_LOAD:.*]] = fir.load %{{.*}} : !fir.heap<i32>
!CHECK:     fir.result %[[X_LOAD]] : i32
!CHECK:   } else {
!CHECK:     fir.result %[[Y_VAL]] : i32
!CHECK:   }
!CHECK:   acc.atomic.update %[[A]]#0 : !fir.ref<i32> {
!CHECK:   ^bb0(%[[ARG:.*]]: i32):
!CHECK:     %[[MAX1:.*]] = arith.maxsi %[[ARG]], %[[Y_VAL]] : i32
!CHECK:     %[[MAX2:.*]] = arith.maxsi %[[MAX1]], %[[X_VAL]] : i32
!CHECK:     acc.yield %[[MAX2]] : i32
!CHECK:   }
subroutine atomic_max_allocatable(a, y, x)
  integer :: a, y
  integer, allocatable :: x
  !$acc atomic update
  a = max(a, y, x)
end subroutine

!CHECK-LABEL: @_QPatomic_min_pointer
!CHECK:   %[[A:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_min_pointerEa")
!CHECK:   %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_min_pointerEx")
!CHECK:   %[[Y:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_min_pointerEy")
!CHECK:   %[[Y_VAL:.*]] = fir.load %[[Y]]#0 : !fir.ref<i32>
!CHECK:   %[[X_BOX:.*]] = fir.load %[[X]]#0 : !fir.ref<!fir.box<!fir.ptr<i32>>>
!CHECK:   %[[X_ADDR:.*]] = fir.box_addr %[[X_BOX]] : (!fir.box<!fir.ptr<i32>>) -> !fir.ptr<i32>
!CHECK:   %[[X_INT:.*]] = fir.convert %[[X_ADDR]] : (!fir.ptr<i32>) -> i64
!CHECK:   %[[X_ASSOCIATED:.*]] = arith.cmpi ne, %[[X_INT]], %{{.*}} : i64
!CHECK:   %[[X_VAL:.*]] = fir.if %[[X_ASSOCIATED]] -> (i32) {
!CHECK:     %[[X_LOAD:.*]] = fir.load %{{.*}} : !fir.ptr<i32>
!CHECK:     fir.result %[[X_LOAD]] : i32
!CHECK:   } else {
!CHECK:     fir.result %[[Y_VAL]] : i32
!CHECK:   }
!CHECK:   acc.atomic.update %[[A]]#0 : !fir.ref<i32> {
!CHECK:   ^bb0(%[[ARG:.*]]: i32):
!CHECK:     %[[MIN1:.*]] = arith.minsi %[[ARG]], %[[Y_VAL]] : i32
!CHECK:     %[[MIN2:.*]] = arith.minsi %[[MIN1]], %[[X_VAL]] : i32
!CHECK:     acc.yield %[[MIN2]] : i32
!CHECK:   }
subroutine atomic_min_pointer(a, y, x)
  integer :: a, y
  integer, pointer :: x
  !$acc atomic update
  a = min(a, y, x)
end subroutine

! An argument that may be absent falls back to the previous argument.

!CHECK-LABEL: @_QPatomic_max_two_optional
!CHECK:   %[[A:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_two_optionalEa")
!CHECK:   %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_two_optionalEx")
!CHECK:   %[[Y:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_two_optionalEy")
!CHECK:   %[[Z:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_two_optionalEz")
!CHECK:   %[[Y_VAL:.*]] = fir.load %[[Y]]#0 : !fir.ref<i32>
!CHECK:   %[[X_PRESENT:.*]] = fir.is_present %[[X]]#0 : (!fir.ref<i32>) -> i1
!CHECK:   %[[X_VAL:.*]] = fir.if %[[X_PRESENT]] -> (i32) {
!CHECK:     %[[X_LOAD:.*]] = fir.load %[[X]]#0 : !fir.ref<i32>
!CHECK:     fir.result %[[X_LOAD]] : i32
!CHECK:   } else {
!CHECK:     fir.result %[[Y_VAL]] : i32
!CHECK:   }
!CHECK:   %[[Z_PRESENT:.*]] = fir.is_present %[[Z]]#0 : (!fir.ref<i32>) -> i1
!CHECK:   %[[Z_VAL:.*]] = fir.if %[[Z_PRESENT]] -> (i32) {
!CHECK:     %[[Z_LOAD:.*]] = fir.load %[[Z]]#0 : !fir.ref<i32>
!CHECK:     fir.result %[[Z_LOAD]] : i32
!CHECK:   } else {
!CHECK:     fir.result %[[X_VAL]] : i32
!CHECK:   }
!CHECK:   acc.atomic.update %[[A]]#0 : !fir.ref<i32> {
!CHECK:   ^bb0(%[[ARG:.*]]: i32):
!CHECK:     %[[MAX1:.*]] = arith.maxsi %[[ARG]], %[[Y_VAL]] : i32
!CHECK:     %[[MAX2:.*]] = arith.maxsi %[[MAX1]], %[[X_VAL]] : i32
!CHECK:     %[[MAX3:.*]] = arith.maxsi %[[MAX2]], %[[Z_VAL]] : i32
!CHECK:     acc.yield %[[MAX3]] : i32
!CHECK:   }
subroutine atomic_max_two_optional(a, y, x, z)
  integer :: a, y
  integer, optional :: x, z
  !$acc atomic update
  a = max(a, y, x, z)
end subroutine

!CHECK-LABEL: @_QPatomic_min_optional_pointer
!CHECK:   %[[A:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_min_optional_pointerEa")
!CHECK:   %[[P:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_min_optional_pointerEp")
!CHECK:   %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_min_optional_pointerEx")
!CHECK:   %[[Y:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_min_optional_pointerEy")
!CHECK:   %[[Y_VAL:.*]] = fir.load %[[Y]]#0 : !fir.ref<i32>
!CHECK:   %[[X_PRESENT:.*]] = fir.is_present %[[X]]#0 : (!fir.ref<i32>) -> i1
!CHECK:   %[[X_VAL:.*]] = fir.if %[[X_PRESENT]] -> (i32) {
!CHECK:     %[[X_LOAD:.*]] = fir.load %[[X]]#0 : !fir.ref<i32>
!CHECK:     fir.result %[[X_LOAD]] : i32
!CHECK:   } else {
!CHECK:     fir.result %[[Y_VAL]] : i32
!CHECK:   }
!CHECK:   %[[P_BOX:.*]] = fir.load %[[P]]#0 : !fir.ref<!fir.box<!fir.ptr<i32>>>
!CHECK:   %[[P_ADDR:.*]] = fir.box_addr %[[P_BOX]] : (!fir.box<!fir.ptr<i32>>) -> !fir.ptr<i32>
!CHECK:   %[[P_INT:.*]] = fir.convert %[[P_ADDR]] : (!fir.ptr<i32>) -> i64
!CHECK:   %[[P_ASSOCIATED:.*]] = arith.cmpi ne, %[[P_INT]], %{{.*}} : i64
!CHECK:   %[[P_VAL:.*]] = fir.if %[[P_ASSOCIATED]] -> (i32) {
!CHECK:     %[[P_LOAD:.*]] = fir.load %{{.*}} : !fir.ptr<i32>
!CHECK:     fir.result %[[P_LOAD]] : i32
!CHECK:   } else {
!CHECK:     fir.result %[[X_VAL]] : i32
!CHECK:   }
!CHECK:   acc.atomic.update %[[A]]#0 : !fir.ref<i32> {
!CHECK:   ^bb0(%[[ARG:.*]]: i32):
!CHECK:     %[[MIN1:.*]] = arith.minsi %[[ARG]], %[[Y_VAL]] : i32
!CHECK:     %[[MIN2:.*]] = arith.minsi %[[MIN1]], %[[X_VAL]] : i32
!CHECK:     %[[MIN3:.*]] = arith.minsi %[[MIN2]], %[[P_VAL]] : i32
!CHECK:     acc.yield %[[MIN3]] : i32
!CHECK:   }
subroutine atomic_min_optional_pointer(a, y, x, p)
  integer :: a, y
  integer, optional :: x
  integer, pointer :: p
  !$acc atomic update
  a = min(a, y, x, p)
end subroutine

! An absent argument after a NaN does not change the result:
! max(1.0, -inf, NaN, <absent>) is NaN.

!CHECK-LABEL: @_QPatomic_max_real_optional
!CHECK:   %[[A:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_real_optionalEa")
!CHECK:   %[[X:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_real_optionalEx")
!CHECK:   %[[Y:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_real_optionalEy")
!CHECK:   %[[Z:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_max_real_optionalEz")
!CHECK:   %[[Y_VAL:.*]] = fir.load %[[Y]]#0 : !fir.ref<f32>
!CHECK:   %[[X_VAL:.*]] = fir.load %[[X]]#0 : !fir.ref<f32>
!CHECK:   %[[Z_PRESENT:.*]] = fir.is_present %[[Z]]#0 : (!fir.ref<f32>) -> i1
!CHECK:   %[[Z_VAL:.*]] = fir.if %[[Z_PRESENT]] -> (f32) {
!CHECK:     %[[Z_LOAD:.*]] = fir.load %[[Z]]#0 : !fir.ref<f32>
!CHECK:     fir.result %[[Z_LOAD]] : f32
!CHECK:   } else {
!CHECK:     fir.result %[[X_VAL]] : f32
!CHECK:   }
!CHECK:   acc.atomic.update %[[A]]#0 : !fir.ref<f32> {
!CHECK:   ^bb0(%[[ARG:.*]]: f32):
!CHECK:     %[[CMP1:.*]] = arith.cmpf ogt, %[[ARG]], %[[Y_VAL]] {{.*}}: f32
!CHECK:     %[[MAX1:.*]] = arith.select %[[CMP1]], %[[ARG]], %[[Y_VAL]] : f32
!CHECK:     %[[CMP2:.*]] = arith.cmpf ogt, %[[MAX1]], %[[X_VAL]] {{.*}}: f32
!CHECK:     %[[MAX2:.*]] = arith.select %[[CMP2]], %[[MAX1]], %[[X_VAL]] : f32
!CHECK:     %[[CMP3:.*]] = arith.cmpf ogt, %[[MAX2]], %[[Z_VAL]] {{.*}}: f32
!CHECK:     %[[MAX3:.*]] = arith.select %[[CMP3]], %[[MAX2]], %[[Z_VAL]] : f32
!CHECK:     acc.yield %[[MAX3]] : f32
!CHECK:   }
subroutine atomic_max_real_optional(a, y, x, z)
  real :: a, y, x
  real, optional :: z
  !$acc atomic update
  a = max(a, y, x, z)
end subroutine

! The J argument of IAND is required, even when given by keyword.

!CHECK-LABEL: @_QPatomic_iand_optional_keyword
!CHECK:       %[[Y:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFatomic_iand_optional_keywordEy")
!CHECK-NOT:   fir.is_present
!CHECK:       %[[Y_VAL:.*]] = fir.load %[[Y]]#0 : !fir.ref<i32>
!CHECK:       acc.atomic.update
!CHECK:         arith.andi %{{.*}}, %[[Y_VAL]] : i32
subroutine atomic_iand_optional_keyword(a, y)
  integer :: a
  integer, optional :: y
  !$acc atomic update
  a = iand(a, j=y)
end subroutine
