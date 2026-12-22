// In the OpenMP loop, a variable with unspecified locality is shared by the
// iterations of a `do concurrent` loop. Check that the conversion forwards a
// value stored earlier in the iteration instead of reloading it from memory,
// which another iteration running in parallel may have overwritten. The cases
// are in flang/test/Transforms/do-concurrent-forwarding.fir.
// RUN: fir-opt --omp-do-concurrent-conversion="map-to=host" %s | FileCheck %s

!i32_array = !fir.ref<!fir.array<100xi32>>
!f64_array = !fir.ref<!fir.array<100xf64>>

fir.local {type = local} @l_private : i32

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
// CHECK:         omp.loop_nest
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
// CHECK:           omp.yield

// Only the loops converted from `do concurrent` are forwarded. The loads in the
// OpenMP loop and in the `do` loop, which the conversion leaves alone, are
// kept.
//
//   !$omp parallel do
//   do i = 1, 100
//     x = i
//     a(i) = x
//   end do
//   do i = 1, 100
//     x = i
//     a(i) = x
//   end do
//   do concurrent (i = 1:100)
//     x = i
//     a(i) = x
//   end do
func.func @not_converted(%a_arg: !i32_array, %x_arg: !fir.ref<i32>) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %a:2 = hlfir.declare %a_arg(%shape) dummy_scope %scope arg 1 uniq_name("a") : (!i32_array, !fir.shape<1>, !fir.dscope) -> (!i32_array, !i32_array)
  %x:2 = hlfir.declare %x_arg dummy_scope %scope arg 2 uniq_name("x") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  omp.parallel {
    omp.wsloop {
      omp.loop_nest (%iv) : index = (%c1) to (%c100) inclusive step (%c1) {
        %0 = fir.convert %iv : (index) -> i32
        fir.store %0 to %x#0 : !fir.ref<i32>
        %1 = fir.load %x#0 : !fir.ref<i32>
        %2 = hlfir.designate %a#0 (%iv) : (!i32_array, index) -> !fir.ref<i32>
        fir.store %1 to %2 : !fir.ref<i32>
        omp.yield
      }
    }
    omp.terminator
  }
  fir.do_loop %iv = %c1 to %c100 step %c1 {
    %0 = fir.convert %iv : (index) -> i32
    fir.store %0 to %x#0 : !fir.ref<i32>
    %1 = fir.load %x#0 : !fir.ref<i32>
    %2 = hlfir.designate %a#0 (%iv) : (!i32_array, index) -> !fir.ref<i32>
    fir.store %1 to %2 : !fir.ref<i32>
  }
  fir.do_concurrent {
    %i_alloca = fir.alloca i32
    %i_addr:2 = hlfir.declare %i_alloca uniq_name("i") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) {
      %iv_i32 = fir.convert %iv : (index) -> i32
      fir.store %iv_i32 to %i_addr#0 : !fir.ref<i32>
      %0 = fir.load %i_addr#0 : !fir.ref<i32>
      fir.store %0 to %x#0 : !fir.ref<i32>
      %1 = fir.load %x#0 : !fir.ref<i32>
      %2 = hlfir.designate %a#0 (%iv) : (!i32_array, index) -> !fir.ref<i32>
      fir.store %1 to %2 : !fir.ref<i32>
    }
  }
  return
}

// CHECK-LABEL: func.func @not_converted(
// CHECK:         omp.loop_nest
// CHECK:           fir.store %{{.*}} to %[[X:.*]] : !fir.ref<i32>
// CHECK:           %[[OMP_X:.*]] = fir.load %[[X]] : !fir.ref<i32>
// CHECK:           fir.store %[[OMP_X]] to %{{.*}} : !fir.ref<i32>
// CHECK:         fir.do_loop
// CHECK:           fir.store %{{.*}} to %[[X]] : !fir.ref<i32>
// CHECK:           %[[DO_X:.*]] = fir.load %[[X]] : !fir.ref<i32>
// CHECK:           fir.store %[[DO_X]] to %{{.*}} : !fir.ref<i32>
// CHECK:         omp.loop_nest
// CHECK:           %[[DC_X:.*]] = fir.convert %{{.*}} : (index) -> i32
// CHECK:           fir.store %[[DC_X]] to %{{.*}} : !fir.ref<i32>
// CHECK-NOT:       fir.load
// CHECK:           fir.store %[[DC_X]] to %[[X]] : !fir.ref<i32>
// CHECK-NOT:       fir.load
// CHECK:           fir.store %[[DC_X]] to %{{.*}} : !fir.ref<i32>
// CHECK:           omp.yield
