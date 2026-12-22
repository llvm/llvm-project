// Tests fir::forwardStoredValuesInDoConcurrent. A variable with unspecified
// locality in a `do concurrent` loop may be defined by several iterations, as
// long as each iteration only references what it has defined itself. Check
// that a value stored earlier in the iteration is used instead of reloading it
// from memory, and that it is reloaded when something in between may have
// written it.
// RUN: fir-opt --test-fir-do-concurrent-forwarding %s | FileCheck %s

!i32_array = !fir.ref<!fir.array<100xi32>>
!f64_array = !fir.ref<!fir.array<100xf64>>

fir.local {type = local} @l_private : i32

//   do concurrent (i = 1:100) local(l)
//     l = land(i)
//     scratch(l) = val(i)
//     if (flag(i) > 0) then
//       flux(i) = scratch(l)
//     else
//       flux(i) = 2 * scratch(l)
//     end if
//     scaled(i) = scratch(l)
//   end do
func.func @if_else(%land_arg: !i32_array, %val_arg: !f64_array, %flag_arg: !i32_array, %scratch_arg: !f64_array, %flux_arg: !f64_array, %scaled_arg: !f64_array) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %zero = arith.constant 0 : i32
  %two = arith.constant 2.000000e+00 : f64
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %land = fir.declare %land_arg(%shape) dummy_scope %scope uniq_name("land") : (!i32_array, !fir.shape<1>, !fir.dscope) -> !i32_array
  %val = fir.declare %val_arg(%shape) dummy_scope %scope uniq_name("val") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %flag = fir.declare %flag_arg(%shape) dummy_scope %scope uniq_name("flag") : (!i32_array, !fir.shape<1>, !fir.dscope) -> !i32_array
  %scratch = fir.declare %scratch_arg(%shape) dummy_scope %scope uniq_name("scratch") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %flux = fir.declare %flux_arg(%shape) dummy_scope %scope uniq_name("flux") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %scaled = fir.declare %scaled_arg(%shape) dummy_scope %scope uniq_name("scaled") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %l_alloca = fir.alloca i32
  %l_outer = fir.declare %l_alloca uniq_name("l") : (!fir.ref<i32>) -> !fir.ref<i32>
  fir.do_concurrent {
    %i_alloca = fir.alloca i32
    %i_addr = fir.declare %i_alloca uniq_name("i") : (!fir.ref<i32>) -> !fir.ref<i32>
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_private %l_outer -> %l_arg : !fir.ref<i32>) {
      %0 = fir.convert %iv : (index) -> i32
      fir.store %0 to %i_addr : !fir.ref<i32>
      %l = fir.declare %l_arg uniq_name("l") : (!fir.ref<i32>) -> !fir.ref<i32>
      %1 = fir.load %i_addr : !fir.ref<i32>
      %2 = fir.convert %1 : (i32) -> i64
      %3 = fir.array_coor %land(%shape) %2 : (!i32_array, !fir.shape<1>, i64) -> !fir.ref<i32>
      %4 = fir.load %3 : !fir.ref<i32>
      fir.store %4 to %l : !fir.ref<i32>
      %5 = fir.load %i_addr : !fir.ref<i32>
      %6 = fir.convert %5 : (i32) -> i64
      %7 = fir.array_coor %val(%shape) %6 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      %8 = fir.load %7 : !fir.ref<f64>
      %9 = fir.load %l : !fir.ref<i32>
      %10 = fir.convert %9 : (i32) -> i64
      %11 = fir.array_coor %scratch(%shape) %10 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %8 to %11 : !fir.ref<f64>
      %12 = fir.load %i_addr : !fir.ref<i32>
      %13 = fir.convert %12 : (i32) -> i64
      %14 = fir.array_coor %flag(%shape) %13 : (!i32_array, !fir.shape<1>, i64) -> !fir.ref<i32>
      %15 = fir.load %14 : !fir.ref<i32>
      %16 = arith.cmpi sgt, %15, %zero : i32
      fir.if %16 {
        %24 = fir.load %l : !fir.ref<i32>
        %25 = fir.convert %24 : (i32) -> i64
        %26 = fir.array_coor %scratch(%shape) %25 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
        %27 = fir.load %26 : !fir.ref<f64>
        %28 = fir.load %i_addr : !fir.ref<i32>
        %29 = fir.convert %28 : (i32) -> i64
        %30 = fir.array_coor %flux(%shape) %29 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
        fir.store %27 to %30 : !fir.ref<f64>
      } else {
        %24 = fir.load %l : !fir.ref<i32>
        %25 = fir.convert %24 : (i32) -> i64
        %26 = fir.array_coor %scratch(%shape) %25 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
        %27 = fir.load %26 : !fir.ref<f64>
        %28 = arith.mulf %27, %two : f64
        %29 = fir.load %i_addr : !fir.ref<i32>
        %30 = fir.convert %29 : (i32) -> i64
        %31 = fir.array_coor %flux(%shape) %30 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
        fir.store %28 to %31 : !fir.ref<f64>
      }
      %17 = fir.load %l : !fir.ref<i32>
      %18 = fir.convert %17 : (i32) -> i64
      %19 = fir.array_coor %scratch(%shape) %18 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      %20 = fir.load %19 : !fir.ref<f64>
      %21 = fir.load %i_addr : !fir.ref<i32>
      %22 = fir.convert %21 : (i32) -> i64
      %23 = fir.array_coor %scaled(%shape) %22 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %20 to %23 : !fir.ref<f64>
    }
  }
  return
}

// CHECK-LABEL: func.func @if_else(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[L:.*]] = fir.load %{{.*}} : !fir.ref<i32>
// CHECK:           %[[VAL:.*]] = fir.load %{{.*}} : !fir.ref<f64>
// CHECK:           %[[L64:.*]] = fir.convert %[[L]] : (i32) -> i64
// CHECK:           %[[SCRATCH:.*]] = fir.array_coor %{{.*}}(%{{.*}}) %[[L64]]
// CHECK:           fir.store %[[VAL]] to %[[SCRATCH]] : !fir.ref<f64>
// CHECK-NOT:       fir.load %[[SCRATCH]]
// CHECK:           fir.if
// CHECK-NOT:         fir.load
// CHECK:             fir.store %[[VAL]] to %{{.*}} : !fir.ref<f64>
// CHECK:           } else {
// CHECK-NOT:         fir.load
// CHECK:             %[[TWICE:.*]] = arith.mulf %[[VAL]], %{{.*}} : f64
// CHECK:             fir.store %[[TWICE]] to %{{.*}} : !fir.ref<f64>
// CHECK:           }
// CHECK-NOT:       fir.load
// CHECK:           fir.store %[[VAL]] to %{{.*}} : !fir.ref<f64>
// CHECK:         return

// The index is read from an array in each statement, with no local variable.
// The two loads of land(i) give one value, so scratch(land(i)) is one address.
//
//   do concurrent (i = 1:100)
//     scratch(land(i)) = val(i)
//     flux(i) = scratch(land(i))
//   end do
func.func @index_from_array(%land_arg: !i32_array, %val_arg: !f64_array, %scratch_arg: !f64_array, %flux_arg: !f64_array) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %land = fir.declare %land_arg(%shape) dummy_scope %scope uniq_name("land") : (!i32_array, !fir.shape<1>, !fir.dscope) -> !i32_array
  %val = fir.declare %val_arg(%shape) dummy_scope %scope uniq_name("val") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %scratch = fir.declare %scratch_arg(%shape) dummy_scope %scope uniq_name("scratch") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %flux = fir.declare %flux_arg(%shape) dummy_scope %scope uniq_name("flux") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  fir.do_concurrent {
    %i_alloca = fir.alloca i32
    %i_addr = fir.declare %i_alloca uniq_name("i") : (!fir.ref<i32>) -> !fir.ref<i32>
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) {
      %iv_i32 = fir.convert %iv : (index) -> i32
      fir.store %iv_i32 to %i_addr : !fir.ref<i32>
      %i = fir.convert %iv : (index) -> i64
      %0 = fir.array_coor %val(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      %1 = fir.load %0 : !fir.ref<f64>
      %2 = fir.array_coor %land(%shape) %i : (!i32_array, !fir.shape<1>, i64) -> !fir.ref<i32>
      %3 = fir.load %2 : !fir.ref<i32>
      %4 = fir.convert %3 : (i32) -> i64
      %5 = fir.array_coor %scratch(%shape) %4 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %1 to %5 : !fir.ref<f64>
      %6 = fir.array_coor %land(%shape) %i : (!i32_array, !fir.shape<1>, i64) -> !fir.ref<i32>
      %7 = fir.load %6 : !fir.ref<i32>
      %8 = fir.convert %7 : (i32) -> i64
      %9 = fir.array_coor %scratch(%shape) %8 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      %10 = fir.load %9 : !fir.ref<f64>
      %11 = fir.array_coor %flux(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %10 to %11 : !fir.ref<f64>
    }
  }
  return
}

// CHECK-LABEL: func.func @index_from_array(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[VAL:.*]] = fir.load %{{.*}} : !fir.ref<f64>
// CHECK:           fir.load %{{.*}} : !fir.ref<i32>
// CHECK:           fir.store %[[VAL]] to %{{.*}} : !fir.ref<f64>
// CHECK-NOT:       fir.load
// CHECK:           fir.store %[[VAL]] to %{{.*}} : !fir.ref<f64>
// CHECK:         return

// `l` is local and is read through a fir.convert of its address. The store
// through its fir.declare writes the same storage, so the second load is not
// replaced by the first one.
//
//   do concurrent (i = 1:100) local(l)
//     a(i) = l
//     l = 5
//     b(i) = l
//   end do
func.func @local_other_address(%a_arg: !i32_array, %b_arg: !i32_array) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %five = arith.constant 5 : i32
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %a = fir.declare %a_arg(%shape) dummy_scope %scope uniq_name("a") : (!i32_array, !fir.shape<1>, !fir.dscope) -> !i32_array
  %b = fir.declare %b_arg(%shape) dummy_scope %scope uniq_name("b") : (!i32_array, !fir.shape<1>, !fir.dscope) -> !i32_array
  %l_alloca = fir.alloca i32
  %l_outer = fir.declare %l_alloca uniq_name("l") : (!fir.ref<i32>) -> !fir.ref<i32>
  fir.do_concurrent {
    %i_alloca = fir.alloca i32
    %i_addr = fir.declare %i_alloca uniq_name("i") : (!fir.ref<i32>) -> !fir.ref<i32>
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_private %l_outer -> %l_arg : !fir.ref<i32>) {
      %iv_i32 = fir.convert %iv : (index) -> i32
      fir.store %iv_i32 to %i_addr : !fir.ref<i32>
      %l = fir.declare %l_arg uniq_name("l") : (!fir.ref<i32>) -> !fir.ref<i32>
      %l_conv = fir.convert %l : (!fir.ref<i32>) -> !fir.ref<i32>
      %0 = fir.load %l_conv : !fir.ref<i32>
      fir.store %five to %l : !fir.ref<i32>
      %1 = fir.load %l_conv : !fir.ref<i32>
      %i = fir.convert %iv : (index) -> i64
      %2 = fir.array_coor %a(%shape) %i : (!i32_array, !fir.shape<1>, i64) -> !fir.ref<i32>
      fir.store %0 to %2 : !fir.ref<i32>
      %3 = fir.array_coor %b(%shape) %i : (!i32_array, !fir.shape<1>, i64) -> !fir.ref<i32>
      fir.store %1 to %3 : !fir.ref<i32>
    }
  }
  return
}

// CHECK-LABEL: func.func @local_other_address(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[CONV:.*]] = fir.convert %{{.*}} : (!fir.ref<i32>) -> !fir.ref<i32>
// CHECK:           %[[OLD:.*]] = fir.load %[[CONV]] : !fir.ref<i32>
// CHECK:           fir.store %{{.*}} to %{{.*}} : !fir.ref<i32>
// CHECK:           %[[NEW:.*]] = fir.load %[[CONV]] : !fir.ref<i32>
// CHECK:           fir.store %[[OLD]] to %{{.*}} : !fir.ref<i32>
// CHECK:           fir.store %[[NEW]] to %{{.*}} : !fir.ref<i32>
// CHECK:         return

// A volatile variable is always read back from memory.
//
//   do concurrent (i = 1:100)
//     v = val(i)
//     flux(i) = v
//   end do
func.func @volatile(%val_arg: !f64_array, %flux_arg: !f64_array, %v: !fir.ref<f64, volatile>) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %val = fir.declare %val_arg(%shape) dummy_scope %scope uniq_name("val") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %flux = fir.declare %flux_arg(%shape) dummy_scope %scope uniq_name("flux") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  fir.do_concurrent {
    %i_alloca = fir.alloca i32
    %i_addr = fir.declare %i_alloca uniq_name("i") : (!fir.ref<i32>) -> !fir.ref<i32>
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) {
      %iv_i32 = fir.convert %iv : (index) -> i32
      fir.store %iv_i32 to %i_addr : !fir.ref<i32>
      %i = fir.convert %iv : (index) -> i64
      %0 = fir.array_coor %val(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      %1 = fir.load %0 : !fir.ref<f64>
      fir.store %1 to %v : !fir.ref<f64, volatile>
      %2 = fir.load %v : !fir.ref<f64, volatile>
      %3 = fir.array_coor %flux(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %2 to %3 : !fir.ref<f64>
    }
  }
  return
}

// CHECK-LABEL: func.func @volatile(
// CHECK:         fir.do_concurrent.loop
// CHECK:           fir.store %{{.*}} to %[[V:.*]] : !fir.ref<f64, volatile>
// CHECK:           %[[RELOAD:.*]] = fir.load %[[V]] : !fir.ref<f64, volatile>
// CHECK:           fir.store %[[RELOAD]] to %{{.*}} : !fir.ref<f64>
// CHECK:         return

// A value stored before an inner loop is used inside the loop, which does not
// write it. A value stored before a loop that writes it is read back.
//
//   do concurrent (i = 1:100) local(l)
//     l = land(i)
//     scratch(l) = val(i)
//     do j = 1, 10
//       flux(j) = scratch(l)
//     end do
//     do j = 1, 10
//       scratch(j) = 0
//       scaled(j) = scratch(l)
//     end do
//   end do
func.func @inner_loop(%land_arg: !i32_array, %val_arg: !f64_array, %scratch_arg: !f64_array, %flux_arg: !f64_array, %scaled_arg: !f64_array) {
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  %c100 = arith.constant 100 : index
  %zero = arith.constant 0.000000e+00 : f64
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %land = fir.declare %land_arg(%shape) dummy_scope %scope uniq_name("land") : (!i32_array, !fir.shape<1>, !fir.dscope) -> !i32_array
  %val = fir.declare %val_arg(%shape) dummy_scope %scope uniq_name("val") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %scratch = fir.declare %scratch_arg(%shape) dummy_scope %scope uniq_name("scratch") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %flux = fir.declare %flux_arg(%shape) dummy_scope %scope uniq_name("flux") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %scaled = fir.declare %scaled_arg(%shape) dummy_scope %scope uniq_name("scaled") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %l_alloca = fir.alloca i32
  %l_outer = fir.declare %l_alloca uniq_name("l") : (!fir.ref<i32>) -> !fir.ref<i32>
  fir.do_concurrent {
    %i_alloca = fir.alloca i32
    %i_addr = fir.declare %i_alloca uniq_name("i") : (!fir.ref<i32>) -> !fir.ref<i32>
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_private %l_outer -> %l_arg : !fir.ref<i32>) {
      %iv_i32 = fir.convert %iv : (index) -> i32
      fir.store %iv_i32 to %i_addr : !fir.ref<i32>
      %l = fir.declare %l_arg uniq_name("l") : (!fir.ref<i32>) -> !fir.ref<i32>
      %i = fir.convert %iv : (index) -> i64
      %0 = fir.array_coor %land(%shape) %i : (!i32_array, !fir.shape<1>, i64) -> !fir.ref<i32>
      %1 = fir.load %0 : !fir.ref<i32>
      fir.store %1 to %l : !fir.ref<i32>
      %2 = fir.array_coor %val(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      %3 = fir.load %2 : !fir.ref<f64>
      %4 = fir.load %l : !fir.ref<i32>
      %5 = fir.convert %4 : (i32) -> i64
      %6 = fir.array_coor %scratch(%shape) %5 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %3 to %6 : !fir.ref<f64>
      fir.do_loop %j = %c1 to %c10 step %c1 {
        %7 = fir.load %l : !fir.ref<i32>
        %8 = fir.convert %7 : (i32) -> i64
        %9 = fir.array_coor %scratch(%shape) %8 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
        %10 = fir.load %9 : !fir.ref<f64>
        %11 = fir.convert %j : (index) -> i64
        %12 = fir.array_coor %flux(%shape) %11 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
        fir.store %10 to %12 : !fir.ref<f64>
      }
      fir.do_loop %j = %c1 to %c10 step %c1 {
        %7 = fir.convert %j : (index) -> i64
        %8 = fir.array_coor %scratch(%shape) %7 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
        fir.store %zero to %8 : !fir.ref<f64>
        %9 = fir.load %l : !fir.ref<i32>
        %10 = fir.convert %9 : (i32) -> i64
        %11 = fir.array_coor %scratch(%shape) %10 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
        %12 = fir.load %11 : !fir.ref<f64>
        %13 = fir.array_coor %scaled(%shape) %7 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
        fir.store %12 to %13 : !fir.ref<f64>
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @inner_loop(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[VAL:.*]] = fir.load %{{.*}} : !fir.ref<f64>
// CHECK:           fir.store %[[VAL]] to %{{.*}} : !fir.ref<f64>
// CHECK:           fir.do_loop
// CHECK-NOT:         fir.load
// CHECK:             fir.store %[[VAL]] to %{{.*}} : !fir.ref<f64>
// CHECK:           }
// CHECK:           fir.do_loop
// CHECK:             fir.store %{{.*}} to %{{.*}} : !fir.ref<f64>
// CHECK:             %[[RELOAD:.*]] = fir.load %{{.*}} : !fir.ref<f64>
// CHECK:             fir.store %[[RELOAD]] to %{{.*}} : !fir.ref<f64>
// CHECK:           }
// CHECK:         return

// hlfir.region_assign writes the location its second region yields, but no
// op inside it writes memory. The value stored to scratch(l) before it is
// not used after it.
//
//   do concurrent (i = 1:100) local(l)
//     l = land(i)
//     scratch(l) = val(i)
//     scratch(l) = 0          ! as an hlfir.region_assign
//     flux(i) = scratch(l)
//   end do
func.func @region_op_effects(%land_arg: !i32_array, %val_arg: !f64_array, %scratch_arg: !f64_array, %flux_arg: !f64_array) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %zero = arith.constant 0.000000e+00 : f64
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %land = fir.declare %land_arg(%shape) dummy_scope %scope uniq_name("land") : (!i32_array, !fir.shape<1>, !fir.dscope) -> !i32_array
  %val = fir.declare %val_arg(%shape) dummy_scope %scope uniq_name("val") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %scratch = fir.declare %scratch_arg(%shape) dummy_scope %scope uniq_name("scratch") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %flux = fir.declare %flux_arg(%shape) dummy_scope %scope uniq_name("flux") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %l_alloca = fir.alloca i32
  %l_outer = fir.declare %l_alloca uniq_name("l") : (!fir.ref<i32>) -> !fir.ref<i32>
  fir.do_concurrent {
    %i_alloca = fir.alloca i32
    %i_addr = fir.declare %i_alloca uniq_name("i") : (!fir.ref<i32>) -> !fir.ref<i32>
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_private %l_outer -> %l_arg : !fir.ref<i32>) {
      %iv_i32 = fir.convert %iv : (index) -> i32
      fir.store %iv_i32 to %i_addr : !fir.ref<i32>
      %l = fir.declare %l_arg uniq_name("l") : (!fir.ref<i32>) -> !fir.ref<i32>
      %i = fir.convert %iv : (index) -> i64
      %0 = fir.array_coor %land(%shape) %i : (!i32_array, !fir.shape<1>, i64) -> !fir.ref<i32>
      %1 = fir.load %0 : !fir.ref<i32>
      fir.store %1 to %l : !fir.ref<i32>
      %2 = fir.array_coor %val(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      %3 = fir.load %2 : !fir.ref<f64>
      %4 = fir.load %l : !fir.ref<i32>
      %5 = fir.convert %4 : (i32) -> i64
      %6 = fir.array_coor %scratch(%shape) %5 : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %3 to %6 : !fir.ref<f64>
      hlfir.region_assign {
        hlfir.yield %zero : f64
      } to {
        hlfir.yield %6 : !fir.ref<f64>
      }
      %7 = fir.load %6 : !fir.ref<f64>
      %8 = fir.array_coor %flux(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %7 to %8 : !fir.ref<f64>
    }
  }
  return
}

// CHECK-LABEL: func.func @region_op_effects(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[VAL:.*]] = fir.load %{{.*}} : !fir.ref<f64>
// CHECK:           fir.store %[[VAL]] to %[[SCRATCH:.*]] : !fir.ref<f64>
// CHECK:           hlfir.region_assign
// CHECK:           %[[RELOAD:.*]] = fir.load %[[SCRATCH]] : !fir.ref<f64>
// CHECK:           fir.store %[[RELOAD]] to %{{.*}} : !fir.ref<f64>
// CHECK:         return

// The assignments are hlfir.assign, as lowering produces them. An
// hlfir.assign of a scalar value to a reference only stores the value.
//
//   do concurrent (i = 1:100) local(l)
//     l = land(i)
//     scratch(l) = val(i)
//     if (flag(i) > 0) then
//       flux(i) = scratch(l)
//     end if
//     flux(i) = flux(i) + scratch(l)
//   end do
func.func @hlfir_assign(%land_arg: !i32_array, %val_arg: !f64_array, %flag_arg: !i32_array, %scratch_arg: !f64_array, %flux_arg: !f64_array) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %zero = arith.constant 0 : i32
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %land:2 = hlfir.declare %land_arg(%shape) dummy_scope %scope arg 1 uniq_name("land") : (!i32_array, !fir.shape<1>, !fir.dscope) -> (!i32_array, !i32_array)
  %val:2 = hlfir.declare %val_arg(%shape) dummy_scope %scope arg 2 uniq_name("val") : (!f64_array, !fir.shape<1>, !fir.dscope) -> (!f64_array, !f64_array)
  %flag:2 = hlfir.declare %flag_arg(%shape) dummy_scope %scope arg 3 uniq_name("flag") : (!i32_array, !fir.shape<1>, !fir.dscope) -> (!i32_array, !i32_array)
  %scratch:2 = hlfir.declare %scratch_arg(%shape) dummy_scope %scope arg 4 uniq_name("scratch") : (!f64_array, !fir.shape<1>, !fir.dscope) -> (!f64_array, !f64_array)
  %flux:2 = hlfir.declare %flux_arg(%shape) dummy_scope %scope arg 5 uniq_name("flux") : (!f64_array, !fir.shape<1>, !fir.dscope) -> (!f64_array, !f64_array)
  %l_alloca = fir.alloca i32
  %l_outer:2 = hlfir.declare %l_alloca uniq_name("l") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
  fir.do_concurrent {
    %i_alloca = fir.alloca i32
    %i_addr:2 = hlfir.declare %i_alloca uniq_name("i") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_private %l_outer#0 -> %l_arg : !fir.ref<i32>) {
      %iv_i32 = fir.convert %iv : (index) -> i32
      fir.store %iv_i32 to %i_addr#0 : !fir.ref<i32>
      %l:2 = hlfir.declare %l_arg uniq_name("l") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
      %0 = fir.load %i_addr#0 : !fir.ref<i32>
      %1 = fir.convert %0 : (i32) -> i64
      %2 = hlfir.designate %land#0 (%1) : (!i32_array, i64) -> !fir.ref<i32>
      %3 = fir.load %2 : !fir.ref<i32>
      hlfir.assign %3 to %l#0 : i32, !fir.ref<i32>
      %4 = fir.load %i_addr#0 : !fir.ref<i32>
      %5 = fir.convert %4 : (i32) -> i64
      %6 = hlfir.designate %val#0 (%5) : (!f64_array, i64) -> !fir.ref<f64>
      %7 = fir.load %6 : !fir.ref<f64>
      %8 = fir.load %l#0 : !fir.ref<i32>
      %9 = fir.convert %8 : (i32) -> i64
      %10 = hlfir.designate %scratch#0 (%9) : (!f64_array, i64) -> !fir.ref<f64>
      hlfir.assign %7 to %10 : f64, !fir.ref<f64>
      %11 = fir.load %i_addr#0 : !fir.ref<i32>
      %12 = fir.convert %11 : (i32) -> i64
      %13 = hlfir.designate %flag#0 (%12) : (!i32_array, i64) -> !fir.ref<i32>
      %14 = fir.load %13 : !fir.ref<i32>
      %15 = arith.cmpi sgt, %14, %zero : i32
      fir.if %15 {
        %25 = fir.load %l#0 : !fir.ref<i32>
        %26 = fir.convert %25 : (i32) -> i64
        %27 = hlfir.designate %scratch#0 (%26) : (!f64_array, i64) -> !fir.ref<f64>
        %28 = fir.load %27 : !fir.ref<f64>
        %29 = fir.load %i_addr#0 : !fir.ref<i32>
        %30 = fir.convert %29 : (i32) -> i64
        %31 = hlfir.designate %flux#0 (%30) : (!f64_array, i64) -> !fir.ref<f64>
        hlfir.assign %28 to %31 : f64, !fir.ref<f64>
      }
      %16 = fir.load %i_addr#0 : !fir.ref<i32>
      %17 = fir.convert %16 : (i32) -> i64
      %18 = hlfir.designate %flux#0 (%17) : (!f64_array, i64) -> !fir.ref<f64>
      %19 = fir.load %18 : !fir.ref<f64>
      %20 = fir.load %l#0 : !fir.ref<i32>
      %21 = fir.convert %20 : (i32) -> i64
      %22 = hlfir.designate %scratch#0 (%21) : (!f64_array, i64) -> !fir.ref<f64>
      %23 = fir.load %22 : !fir.ref<f64>
      %24 = arith.addf %19, %23 : f64
      hlfir.assign %24 to %18 : f64, !fir.ref<f64>
    }
  }
  return
}

// CHECK-LABEL: func.func @hlfir_assign(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[L:.*]] = fir.load %{{.*}} : !fir.ref<i32>
// CHECK:           hlfir.assign %[[L]] to %{{.*}} : i32, !fir.ref<i32>
// CHECK:           %[[VAL:.*]] = fir.load %{{.*}} : !fir.ref<f64>
// CHECK:           %[[L64:.*]] = fir.convert %[[L]] : (i32) -> i64
// CHECK:           %[[SCRATCH:.*]] = hlfir.designate %{{.*}} (%[[L64]])
// CHECK:           hlfir.assign %[[VAL]] to %[[SCRATCH]] : f64, !fir.ref<f64>
// CHECK:           fir.load %{{.*}} : !fir.ref<i32>
// CHECK:           fir.if
// CHECK-NOT:         fir.load
// CHECK:             hlfir.assign %[[VAL]] to %{{.*}} : f64, !fir.ref<f64>
// CHECK:           }
// CHECK:           %[[FLUX:.*]] = fir.load %{{.*}} : !fir.ref<f64>
// CHECK-NOT:       fir.load
// CHECK:           %[[SUM:.*]] = arith.addf %[[FLUX]], %[[VAL]] : f64
// CHECK:           hlfir.assign %[[SUM]] to %{{.*}} : f64, !fir.ref<f64>
// CHECK:         return

// An hlfir.assign that initializes a compiler generated temporary is not
// recorded as a store.
func.func @hlfir_assign_temporary_lhs(%val_arg: !f64_array, %flux_arg: !f64_array, %tmp: !fir.ref<f64>) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %val:2 = hlfir.declare %val_arg(%shape) dummy_scope %scope arg 1 uniq_name("val") : (!f64_array, !fir.shape<1>, !fir.dscope) -> (!f64_array, !f64_array)
  %flux:2 = hlfir.declare %flux_arg(%shape) dummy_scope %scope arg 2 uniq_name("flux") : (!f64_array, !fir.shape<1>, !fir.dscope) -> (!f64_array, !f64_array)
  fir.do_concurrent {
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) {
      %i = fir.convert %iv : (index) -> i64
      %0 = hlfir.designate %val#0 (%i) : (!f64_array, i64) -> !fir.ref<f64>
      %1 = fir.load %0 : !fir.ref<f64>
      hlfir.assign %1 to %tmp temporary_lhs : f64, !fir.ref<f64>
      %2 = fir.load %tmp : !fir.ref<f64>
      %3 = hlfir.designate %flux#0 (%i) : (!f64_array, i64) -> !fir.ref<f64>
      hlfir.assign %2 to %3 : f64, !fir.ref<f64>
    }
  }
  return
}

// CHECK-LABEL: func.func @hlfir_assign_temporary_lhs(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[VAL:.*]] = fir.load %{{.*}} : !fir.ref<f64>
// CHECK:           hlfir.assign %[[VAL]] to %[[TMP:.*]] temporary_lhs : f64, !fir.ref<f64>
// CHECK:           %[[RELOAD:.*]] = fir.load %[[TMP]] : !fir.ref<f64>
// CHECK:           hlfir.assign %[[RELOAD]] to %{{.*}} : f64, !fir.ref<f64>
// CHECK:         return

// A call to a Fortran procedure may write a module variable, so a value stored
// to one before the call is read back after it.
//
//   module data
//     real(8) :: scratch(100)
//   end module
//   ...
//   do concurrent (i = 1:100)
//     scratch(i) = val(i)
//     call update()
//     flux(i) = scratch(i)
//   end do
fir.global @_QMdataEscratch : !fir.array<100xf64>
func.func private @_QPupdate()
func.func @call_in_between(%val_arg: !f64_array, %flux_arg: !f64_array) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %val = fir.declare %val_arg(%shape) dummy_scope %scope arg 1 uniq_name("_QFcall_in_betweenEval") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %flux = fir.declare %flux_arg(%shape) dummy_scope %scope arg 2 uniq_name("_QFcall_in_betweenEflux") : (!f64_array, !fir.shape<1>, !fir.dscope) -> !f64_array
  %scratch_addr = fir.address_of(@_QMdataEscratch) : !f64_array
  %scratch = fir.declare %scratch_addr(%shape) uniq_name("_QMdataEscratch") : (!f64_array, !fir.shape<1>) -> !f64_array
  fir.do_concurrent {
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) {
      %i = fir.convert %iv : (index) -> i64
      %0 = fir.array_coor %val(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      %1 = fir.load %0 : !fir.ref<f64>
      %2 = fir.array_coor %scratch(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %1 to %2 : !fir.ref<f64>
      fir.call @_QPupdate() : () -> ()
      %3 = fir.load %2 : !fir.ref<f64>
      %4 = fir.array_coor %flux(%shape) %i : (!f64_array, !fir.shape<1>, i64) -> !fir.ref<f64>
      fir.store %3 to %4 : !fir.ref<f64>
    }
  }
  return
}

// CHECK-LABEL: func.func @call_in_between(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[VAL:.*]] = fir.load %{{.*}} : !fir.ref<f64>
// CHECK:           fir.store %[[VAL]] to %[[SCRATCH:.*]] : !fir.ref<f64>
// CHECK:           fir.call @_QPupdate()
// CHECK:           %[[RELOAD:.*]] = fir.load %[[SCRATCH]] : !fir.ref<f64>
// CHECK:           fir.store %[[RELOAD]] to %{{.*}} : !fir.ref<f64>
// CHECK:         return

// What is stored inside a branch of a fir.if is not known after the fir.if,
// even when every branch stores to the same variable, so `l` is read back.
//
//   do concurrent (i = 1:100) local(l)
//     if (flag(i) > 0) then
//       l = 1
//     else
//       l = 2
//     end if
//     flux(i) = l
//   end do
func.func @stored_in_both_branches(%flag_arg: !i32_array, %flux_arg: !i32_array) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %flag:2 = hlfir.declare %flag_arg(%shape) dummy_scope %scope arg 1 uniq_name("flag") : (!i32_array, !fir.shape<1>, !fir.dscope) -> (!i32_array, !i32_array)
  %flux:2 = hlfir.declare %flux_arg(%shape) dummy_scope %scope arg 2 uniq_name("flux") : (!i32_array, !fir.shape<1>, !fir.dscope) -> (!i32_array, !i32_array)
  %l_alloca = fir.alloca i32
  %l_outer:2 = hlfir.declare %l_alloca uniq_name("l") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
  fir.do_concurrent {
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_private %l_outer#0 -> %l_arg : !fir.ref<i32>) {
      %l:2 = hlfir.declare %l_arg uniq_name("l") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
      %i = fir.convert %iv : (index) -> i64
      %0 = hlfir.designate %flag#0 (%i) : (!i32_array, i64) -> !fir.ref<i32>
      %1 = fir.load %0 : !fir.ref<i32>
      %2 = arith.cmpi sgt, %1, %zero : i32
      fir.if %2 {
        hlfir.assign %one to %l#0 : i32, !fir.ref<i32>
      } else {
        hlfir.assign %two to %l#0 : i32, !fir.ref<i32>
      }
      %3 = fir.load %l#0 : !fir.ref<i32>
      %4 = hlfir.designate %flux#0 (%i) : (!i32_array, i64) -> !fir.ref<i32>
      hlfir.assign %3 to %4 : i32, !fir.ref<i32>
    }
  }
  return
}

// CHECK-LABEL: func.func @stored_in_both_branches(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[L:.*]]:2 = hlfir.declare
// CHECK:           fir.if
// CHECK:           } else {
// CHECK:           }
// CHECK:           %[[RELOAD:.*]] = fir.load %[[L]]#0 : !fir.ref<i32>
// CHECK:           hlfir.assign %[[RELOAD]] to %{{.*}} : i32, !fir.ref<i32>
// CHECK:         return

// fir.do_concurrent declares no memory effects, so it is treated as writing
// any location, and `l` is read back inside the nested loop. Within an
// iteration of the nested loop, `m` is forwarded.
//
//   do concurrent (i = 1:100) local(l)
//     l = land(i)
//     do concurrent (j = 1:100)
//       m = l
//       flux(j, i) = m
//     end do
//   end do
func.func @nested_do_concurrent(%land_arg: !i32_array, %flux_arg: !fir.ref<!fir.array<100x100xi32>>) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %shape2 = fir.shape %c100, %c100 : (index, index) -> !fir.shape<2>
  %land:2 = hlfir.declare %land_arg(%shape) dummy_scope %scope arg 1 uniq_name("land") : (!i32_array, !fir.shape<1>, !fir.dscope) -> (!i32_array, !i32_array)
  %flux:2 = hlfir.declare %flux_arg(%shape2) dummy_scope %scope arg 2 uniq_name("flux") : (!fir.ref<!fir.array<100x100xi32>>, !fir.shape<2>, !fir.dscope) -> (!fir.ref<!fir.array<100x100xi32>>, !fir.ref<!fir.array<100x100xi32>>)
  %l_alloca = fir.alloca i32
  %l_outer:2 = hlfir.declare %l_alloca uniq_name("l") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
  %m_alloca = fir.alloca i32
  %m:2 = hlfir.declare %m_alloca uniq_name("m") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
  fir.do_concurrent {
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_private %l_outer#0 -> %l_arg : !fir.ref<i32>) {
      %l:2 = hlfir.declare %l_arg uniq_name("l") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
      %i = fir.convert %iv : (index) -> i64
      %0 = hlfir.designate %land#0 (%i) : (!i32_array, i64) -> !fir.ref<i32>
      %1 = fir.load %0 : !fir.ref<i32>
      hlfir.assign %1 to %l#0 : i32, !fir.ref<i32>
      fir.do_concurrent {
        fir.do_concurrent.loop (%jv) = (%c1) to (%c100) step (%c1) {
          %j = fir.convert %jv : (index) -> i64
          %2 = fir.load %l#0 : !fir.ref<i32>
          hlfir.assign %2 to %m#0 : i32, !fir.ref<i32>
          %3 = fir.load %m#0 : !fir.ref<i32>
          %4 = hlfir.designate %flux#0 (%j, %i) : (!fir.ref<!fir.array<100x100xi32>>, i64, i64) -> !fir.ref<i32>
          hlfir.assign %3 to %4 : i32, !fir.ref<i32>
        }
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @nested_do_concurrent(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[LAND:.*]] = fir.load %{{.*}} : !fir.ref<i32>
// CHECK:           hlfir.assign %[[LAND]] to %{{.*}} : i32, !fir.ref<i32>
// CHECK:           fir.do_concurrent {
// CHECK:             fir.do_concurrent.loop
// CHECK:               %[[RELOAD:.*]] = fir.load %{{.*}} : !fir.ref<i32>
// CHECK-NEXT:          hlfir.assign %[[RELOAD]] to %{{.*}} : i32, !fir.ref<i32>
// CHECK-NEXT:          %[[FLUX:.*]] = hlfir.designate
// CHECK-NEXT:          hlfir.assign %[[RELOAD]] to %[[FLUX]] : i32, !fir.ref<i32>
// CHECK:         return

// In a region with several blocks, only the entry block starts from what is
// known before the op. Another block starts with nothing known, and loads in
// it are only forwarded from earlier in that block. Its ops without memory
// effects are merged with those of the entry block, which dominates it.
func.func @several_blocks(%val_arg: !i32_array, %flux_arg: !i32_array) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %val:2 = hlfir.declare %val_arg(%shape) dummy_scope %scope arg 1 uniq_name("val") : (!i32_array, !fir.shape<1>, !fir.dscope) -> (!i32_array, !i32_array)
  %flux:2 = hlfir.declare %flux_arg(%shape) dummy_scope %scope arg 2 uniq_name("flux") : (!i32_array, !fir.shape<1>, !fir.dscope) -> (!i32_array, !i32_array)
  %l_alloca = fir.alloca i32
  %l_outer:2 = hlfir.declare %l_alloca uniq_name("l") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
  fir.do_concurrent {
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_private %l_outer#0 -> %l_arg : !fir.ref<i32>) {
      %l:2 = hlfir.declare %l_arg uniq_name("l") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
      %i = fir.convert %iv : (index) -> i64
      %0 = hlfir.designate %val#0 (%i) : (!i32_array, i64) -> !fir.ref<i32>
      %1 = fir.load %0 : !fir.ref<i32>
      fir.store %1 to %l#0 : !fir.ref<i32>
      scf.execute_region {
        %2 = fir.load %l#0 : !fir.ref<i32>
        %3 = fir.convert %iv : (index) -> i64
        %4 = hlfir.designate %flux#0 (%3) : (!i32_array, i64) -> !fir.ref<i32>
        fir.store %2 to %4 : !fir.ref<i32>
        cf.br ^bb1
      ^bb1:
        %5 = fir.load %l#0 : !fir.ref<i32>
        %6 = fir.convert %iv : (index) -> i64
        %7 = hlfir.designate %flux#0 (%6) : (!i32_array, i64) -> !fir.ref<i32>
        %8 = fir.load %l#0 : !fir.ref<i32>
        %9 = arith.addi %5, %8 : i32
        fir.store %9 to %7 : !fir.ref<i32>
        scf.yield
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @several_blocks(
// CHECK:         fir.do_concurrent.loop
// CHECK:           %[[L:.*]]:2 = hlfir.declare
// CHECK:           %[[I:.*]] = fir.convert
// CHECK:           %[[VAL:.*]] = fir.load %{{.*}} : !fir.ref<i32>
// CHECK:           fir.store %[[VAL]] to %[[L]]#0 : !fir.ref<i32>
// CHECK:           scf.execute_region {
// CHECK-NEXT:        %[[FLUX:.*]] = hlfir.designate %{{.*}} (%[[I]])
// CHECK:             fir.store %[[VAL]] to %[[FLUX]] : !fir.ref<i32>
// CHECK:             cf.br ^[[BB1:.*]]
// CHECK:           ^[[BB1]]:
// CHECK-NEXT:        %[[RELOAD:.*]] = fir.load %[[L]]#0 : !fir.ref<i32>
// CHECK-NEXT:        %[[SUM:.*]] = arith.addi %[[RELOAD]], %[[RELOAD]] : i32
// CHECK-NEXT:        fir.store %[[SUM]] to %[[FLUX]] : !fir.ref<i32>
// CHECK-NEXT:        scf.yield
// CHECK:         return
