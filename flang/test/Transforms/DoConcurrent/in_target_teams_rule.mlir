// Tests the rule that decides, for a `do concurrent` loop that is already
// directly inside a user-written omp.target region, whether a
// `teams distribute parallel do` nest may be emitted there (canEmitTeamsInTarget)
// or the pass must fall back to a `parallel do` nest.
//
// Besides the loop, the target body may only contain ops that serve the loop
// (its bounds or values used in its body) or declare variables, plus
// constants. Anything else, even a side-effect-free read, makes the pass fall
// back: code outside the teams region is executed by every thread of every
// team in the SPMD kernel the pass emits, and OpenMP does not allow code
// between `target` and a nested `teams`.
//
// The inputs are derived from the IR that flang produces for
//
//   !$omp target map(tofrom: a) map(to: m)
//   do concurrent (i = 1:100)
//     a(i) = 1
//   end do
//   !$omp end target
//
// with extra ops inserted before the loop; such ops cannot be written in
// Fortran without a statement (which the rule would reject anyway).
//
// When the teams nest is emitted, the user's target becomes an SPMD kernel
// (`kernel_type(spmd)`), and the code left before omp.teams is only
// constants, shapes and declarations. The inputs are host modules: there the
// loop's bound computations are cloned before the target and passed in as
// `host_eval` operands, which omp.loop_nest uses, and the originals are
// erased. (For the device module, where the bounds are re-evaluated inside
// omp.parallel instead, see in_target_teams.f90.) Reads remain before
// omp.teams only if they feed declarations. Every read the loop depends on,
// for its bounds or for the shape of a declaration it uses, must read a
// by-copy snapshot or memory the loop provably does not modify. When the
// pass falls back to `parallel do`, the user's target keeps its kernel type
// (`generic`) and gets no `host_eval` operands.

// RUN: fir-opt --omp-do-concurrent-conversion="map-to=device" %s | FileCheck %s

module attributes {omp.is_target_device = false} {
fir.declare_reduction @add_reduction_f32 : f32 init {
^bb0(%arg0: f32):
  %c0 = arith.constant 0.000000e+00 : f32
  fir.yield(%c0 : f32)
} combiner {
^bb0(%arg0: f32, %arg1: f32):
  %0 = arith.addf %arg0, %arg1 : f32
  fir.yield(%0 : f32)
}


  func.func @only_loop(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "m"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %1 = fir.shape %c100 : (index) -> !fir.shape<1>
    %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFunrelated_readEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %6 = arith.subi %c100, %c1 : index
    %7 = omp.map.bounds lower_bound(%c0 : index) upper_bound(%6 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %8 = omp.map.info var_ptr(%2#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%7) name("a") -> !fir.ref<!fir.array<100xf32>>
    %9 = omp.map.info var_ptr(%5#1 : !fir.ref<f32>, f32) map_clauses(to) capture(ByRef) name("m") -> !fir.ref<f32>
    omp.target kernel_type(generic) map_entries(%8 -> %arg2, %9 -> %arg3 : !fir.ref<!fir.array<100xf32>>, !fir.ref<f32>) {
      %c100_0 = arith.constant 100 : index
      %10 = fir.shape %c100_0 : (index) -> !fir.shape<1>
      %11:2 = hlfir.declare %arg2(%10) uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %12:2 = hlfir.declare %arg3 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
      %c1_i32 = arith.constant 1 : i32
      %13 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %14 = fir.convert %c100_i32 : (i32) -> index
      %c1_1 = arith.constant 1 : index
      fir.do_concurrent {
        %15 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %16:2 = hlfir.declare %15 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%13) to (%14) step (%c1_1) {
          %17 = fir.convert %arg4 : (index) -> i32
          fir.store %17 to %16#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %18 = fir.load %16#0 : !fir.ref<i32>
          %19 = fir.convert %18 : (i32) -> i64
          %20 = hlfir.designate %11#0 (%19)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %20 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @only_loop
// CHECK:         %[[C1:.*]] = arith.constant 1 : i32
// CHECK-NEXT:    %[[H_LB:.*]] = fir.convert %[[C1]] : (i32) -> index
// CHECK-NEXT:    %[[C100:.*]] = arith.constant 100 : i32
// CHECK-NEXT:    %[[H_UB:.*]] = fir.convert %[[C100]] : (i32) -> index
// CHECK-NEXT:    %[[H_ST:.*]] = arith.constant 1 : index
// CHECK-NEXT:    omp.target kernel_type(spmd) host_eval(%[[H_LB]] -> %[[LB:.*]], %[[H_UB]] -> %[[UB:.*]], %[[H_ST]] -> %[[ST:.*]] : index, index, index) map_entries(
// CHECK-NOT:       fir.load
// CHECK-NOT:       fir.alloca
// CHECK-NOT:       fir.convert
// CHECK:           omp.teams {
// CHECK-NEXT:        omp.parallel {
// CHECK-NOT:           fir.convert
// CHECK:               omp.distribute {
// CHECK-NEXT:            omp.wsloop {
// CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%[[LB]]) to (%[[UB]]) inclusive step (%[[ST]]) {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    } {omp.combined}

  func.func @unused_read(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "m"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %1 = fir.shape %c100 : (index) -> !fir.shape<1>
    %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFunrelated_readEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %6 = arith.subi %c100, %c1 : index
    %7 = omp.map.bounds lower_bound(%c0 : index) upper_bound(%6 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %8 = omp.map.info var_ptr(%2#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%7) name("a") -> !fir.ref<!fir.array<100xf32>>
    %9 = omp.map.info var_ptr(%5#1 : !fir.ref<f32>, f32) map_clauses(to) capture(ByRef) name("m") -> !fir.ref<f32>
    omp.target kernel_type(generic) map_entries(%8 -> %arg2, %9 -> %arg3 : !fir.ref<!fir.array<100xf32>>, !fir.ref<f32>) {
      %c100_0 = arith.constant 100 : index
      %10 = fir.shape %c100_0 : (index) -> !fir.shape<1>
      %11:2 = hlfir.declare %arg2(%10) uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %12:2 = hlfir.declare %arg3 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
      %m = fir.load %12#0 : !fir.ref<f32>
      %c1_i32 = arith.constant 1 : i32
      %13 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %14 = fir.convert %c100_i32 : (i32) -> index
      %c1_1 = arith.constant 1 : index
      fir.do_concurrent {
        %15 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %16:2 = hlfir.declare %15 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%13) to (%14) step (%c1_1) {
          %17 = fir.convert %arg4 : (index) -> i32
          fir.store %17 to %16#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %18 = fir.load %16#0 : !fir.ref<i32>
          %19 = fir.convert %18 : (i32) -> i64
          %20 = hlfir.designate %11#0 (%19)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %20 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @unused_read
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:     host_eval
// CHECK-SAME:    map_entries(
// CHECK-NOT:       omp.teams
// CHECK-NOT:       omp.distribute
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

  func.func @read_feeding_unused_op(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "m"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %1 = fir.shape %c100 : (index) -> !fir.shape<1>
    %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFunrelated_readEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %6 = arith.subi %c100, %c1 : index
    %7 = omp.map.bounds lower_bound(%c0 : index) upper_bound(%6 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %8 = omp.map.info var_ptr(%2#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%7) name("a") -> !fir.ref<!fir.array<100xf32>>
    %9 = omp.map.info var_ptr(%5#1 : !fir.ref<f32>, f32) map_clauses(to) capture(ByRef) name("m") -> !fir.ref<f32>
    omp.target kernel_type(generic) map_entries(%8 -> %arg2, %9 -> %arg3 : !fir.ref<!fir.array<100xf32>>, !fir.ref<f32>) {
      %c100_0 = arith.constant 100 : index
      %10 = fir.shape %c100_0 : (index) -> !fir.shape<1>
      %11:2 = hlfir.declare %arg2(%10) uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %12:2 = hlfir.declare %arg3 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
      %m = fir.load %12#0 : !fir.ref<f32>
      %m2 = arith.addf %m, %m : f32
      %c1_i32 = arith.constant 1 : i32
      %13 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %14 = fir.convert %c100_i32 : (i32) -> index
      %c1_1 = arith.constant 1 : index
      fir.do_concurrent {
        %15 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %16:2 = hlfir.declare %15 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%13) to (%14) step (%c1_1) {
          %17 = fir.convert %arg4 : (index) -> i32
          fir.store %17 to %16#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %18 = fir.load %16#0 : !fir.ref<i32>
          %19 = fir.convert %18 : (i32) -> i64
          %20 = hlfir.designate %11#0 (%19)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %20 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @read_feeding_unused_op
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:     host_eval
// CHECK-SAME:    map_entries(
// CHECK-NOT:       omp.teams
// CHECK-NOT:       omp.distribute
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

  func.func @store(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "m"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %1 = fir.shape %c100 : (index) -> !fir.shape<1>
    %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFunrelated_readEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %6 = arith.subi %c100, %c1 : index
    %7 = omp.map.bounds lower_bound(%c0 : index) upper_bound(%6 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %8 = omp.map.info var_ptr(%2#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%7) name("a") -> !fir.ref<!fir.array<100xf32>>
    %9 = omp.map.info var_ptr(%5#1 : !fir.ref<f32>, f32) map_clauses(to) capture(ByRef) name("m") -> !fir.ref<f32>
    omp.target kernel_type(generic) map_entries(%8 -> %arg2, %9 -> %arg3 : !fir.ref<!fir.array<100xf32>>, !fir.ref<f32>) {
      %c100_0 = arith.constant 100 : index
      %10 = fir.shape %c100_0 : (index) -> !fir.shape<1>
      %11:2 = hlfir.declare %arg2(%10) uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %12:2 = hlfir.declare %arg3 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
      %two = arith.constant 2.0 : f32
      fir.store %two to %12#0 : !fir.ref<f32>
      %c1_i32 = arith.constant 1 : i32
      %13 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %14 = fir.convert %c100_i32 : (i32) -> index
      %c1_1 = arith.constant 1 : index
      fir.do_concurrent {
        %15 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %16:2 = hlfir.declare %15 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%13) to (%14) step (%c1_1) {
          %17 = fir.convert %arg4 : (index) -> i32
          fir.store %17 to %16#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %18 = fir.load %16#0 : !fir.ref<i32>
          %19 = fir.convert %18 : (i32) -> i64
          %20 = hlfir.designate %11#0 (%19)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %20 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @store
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:     host_eval
// CHECK-SAME:    map_entries(
// CHECK-NOT:       omp.teams
// CHECK-NOT:       omp.distribute
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// A loop bound read from memory (a mapped variable `m`) that the loop body
// never writes: the alias analysis proves the body's stores (to elements of
// `a`) cannot modify `m`, so every thread may re-read it and the teams nest
// is emitted. On the host the bound is computed before the target from the
// host's own declaration of `m` (the op defining the map's `var_ptr`).
  func.func @bound_reads_memory(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "m"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %1 = fir.shape %c100 : (index) -> !fir.shape<1>
    %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFunrelated_readEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %6 = arith.subi %c100, %c1 : index
    %7 = omp.map.bounds lower_bound(%c0 : index) upper_bound(%6 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %8 = omp.map.info var_ptr(%2#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%7) name("a") -> !fir.ref<!fir.array<100xf32>>
    %9 = omp.map.info var_ptr(%5#1 : !fir.ref<f32>, f32) map_clauses(to) capture(ByRef) name("m") -> !fir.ref<f32>
    omp.target kernel_type(generic) map_entries(%8 -> %arg2, %9 -> %arg3 : !fir.ref<!fir.array<100xf32>>, !fir.ref<f32>) {
      %c100_0 = arith.constant 100 : index
      %10 = fir.shape %c100_0 : (index) -> !fir.shape<1>
      %11:2 = hlfir.declare %arg2(%10) uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %12:2 = hlfir.declare %arg3 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
      %c1_i32 = arith.constant 1 : i32
      %13 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %mval = fir.load %12#0 : !fir.ref<f32>
      %14 = fir.convert %mval : (f32) -> index
      %c1_1 = arith.constant 1 : index
      fir.do_concurrent {
        %15 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %16:2 = hlfir.declare %15 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%13) to (%14) step (%c1_1) {
          %17 = fir.convert %arg4 : (index) -> i32
          fir.store %17 to %16#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %18 = fir.load %16#0 : !fir.ref<i32>
          %19 = fir.convert %18 : (i32) -> i64
          %20 = hlfir.designate %11#0 (%19)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %20 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @bound_reads_memory
// CHECK:         %[[M:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFunrelated_readEm")
// CHECK:         %[[H_M:.*]] = fir.load %[[M]]#0 : !fir.ref<f32>
// CHECK-NEXT:    %[[H_UB:.*]] = fir.convert %[[H_M]] : (f32) -> index
// CHECK:         omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[LB:.*]], %[[H_UB]] -> %[[UB:.*]], %{{.*}} -> %[[ST:.*]] : index, index, index)
// CHECK:           omp.teams {
// CHECK-NEXT:        omp.parallel {
// CHECK:               omp.distribute {
// CHECK-NEXT:            omp.wsloop {
// CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%[[LB]]) to (%[[UB]]) inclusive step (%[[ST]]) {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    } {omp.combined}

// Same, but the body also writes `m`: a thread that re-reads the bound late
// could see an iteration's write, so the pass falls back to `parallel do`,
// which reads the bound once before omp.parallel.
  func.func @bound_reads_memory_written(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "m"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %1 = fir.shape %c100 : (index) -> !fir.shape<1>
    %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFunrelated_readEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %6 = arith.subi %c100, %c1 : index
    %7 = omp.map.bounds lower_bound(%c0 : index) upper_bound(%6 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %8 = omp.map.info var_ptr(%2#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%7) name("a") -> !fir.ref<!fir.array<100xf32>>
    %9 = omp.map.info var_ptr(%5#1 : !fir.ref<f32>, f32) map_clauses(to) capture(ByRef) name("m") -> !fir.ref<f32>
    omp.target kernel_type(generic) map_entries(%8 -> %arg2, %9 -> %arg3 : !fir.ref<!fir.array<100xf32>>, !fir.ref<f32>) {
      %c100_0 = arith.constant 100 : index
      %10 = fir.shape %c100_0 : (index) -> !fir.shape<1>
      %11:2 = hlfir.declare %arg2(%10) uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %12:2 = hlfir.declare %arg3 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
      %c1_i32 = arith.constant 1 : i32
      %13 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %mval = fir.load %12#0 : !fir.ref<f32>
      %14 = fir.convert %mval : (f32) -> index
      %c1_1 = arith.constant 1 : index
      fir.do_concurrent {
        %15 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %16:2 = hlfir.declare %15 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%13) to (%14) step (%c1_1) {
          %17 = fir.convert %arg4 : (index) -> i32
          fir.store %17 to %16#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %18 = fir.load %16#0 : !fir.ref<i32>
          %19 = fir.convert %18 : (i32) -> i64
          %20 = hlfir.designate %11#0 (%19)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %20 : f32, !fir.ref<f32>
          fir.store %cst to %12#0 : !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @bound_reads_memory_written
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:     host_eval
// CHECK-SAME:    map_entries(
// CHECK-NOT:       omp.teams
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// The bound reads `m`, which is also the loop's REDUCE variable. The body
// does not touch it, but the reduction writes the original `m` when it
// completes, and whether a late-starting thread could read it after that
// depends on the device runtime. The pass falls back to `parallel do`.
  func.func @bound_reads_reduce_original(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "m"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %1 = fir.shape %c100 : (index) -> !fir.shape<1>
    %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFunrelated_readEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %6 = arith.subi %c100, %c1 : index
    %7 = omp.map.bounds lower_bound(%c0 : index) upper_bound(%6 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %8 = omp.map.info var_ptr(%2#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%7) name("a") -> !fir.ref<!fir.array<100xf32>>
    %9 = omp.map.info var_ptr(%5#1 : !fir.ref<f32>, f32) map_clauses(to) capture(ByRef) name("m") -> !fir.ref<f32>
    omp.target kernel_type(generic) map_entries(%8 -> %arg2, %9 -> %arg3 : !fir.ref<!fir.array<100xf32>>, !fir.ref<f32>) {
      %c100_0 = arith.constant 100 : index
      %10 = fir.shape %c100_0 : (index) -> !fir.shape<1>
      %11:2 = hlfir.declare %arg2(%10) uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %12:2 = hlfir.declare %arg3 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
      %c1_i32 = arith.constant 1 : i32
      %13 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %mval = fir.load %12#0 : !fir.ref<f32>
      %14 = fir.convert %mval : (f32) -> index
      %c1_1 = arith.constant 1 : index
      fir.do_concurrent {
        %15 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %16:2 = hlfir.declare %15 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%13) to (%14) step (%c1_1) reduce(@add_reduction_f32 #fir.reduce_attr<add> %12#0 -> %red : !fir.ref<f32>) {
          %17 = fir.convert %arg4 : (index) -> i32
          fir.store %17 to %16#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %18 = fir.load %16#0 : !fir.ref<i32>
          %19 = fir.convert %18 : (i32) -> i64
          %20 = hlfir.designate %11#0 (%19)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %20 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @bound_reads_reduce_original
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:     host_eval
// CHECK-SAME:    map_entries(
// CHECK-NOT:       omp.teams
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// An op in the `fir.do_concurrent` wrapper (outside the inner loop op) other
// than the loop variable's storage, used by the loop body. The converted body
// still uses it, so it must not be erased with the wrapper: being free of
// memory effects, it is moved into omp.parallel and the teams nest is kept.
  func.func @wrapper_constant_used_by_body(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "m"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %1 = fir.shape %c100 : (index) -> !fir.shape<1>
    %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFunrelated_readEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %6 = arith.subi %c100, %c1 : index
    %7 = omp.map.bounds lower_bound(%c0 : index) upper_bound(%6 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %8 = omp.map.info var_ptr(%2#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%7) name("a") -> !fir.ref<!fir.array<100xf32>>
    %9 = omp.map.info var_ptr(%5#1 : !fir.ref<f32>, f32) map_clauses(to) capture(ByRef) name("m") -> !fir.ref<f32>
    omp.target kernel_type(generic) map_entries(%8 -> %arg2, %9 -> %arg3 : !fir.ref<!fir.array<100xf32>>, !fir.ref<f32>) {
      %c100_0 = arith.constant 100 : index
      %10 = fir.shape %c100_0 : (index) -> !fir.shape<1>
      %11:2 = hlfir.declare %arg2(%10) uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %12:2 = hlfir.declare %arg3 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
      %c1_i32 = arith.constant 1 : i32
      %13 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %14 = fir.convert %c100_i32 : (i32) -> index
      %c1_1 = arith.constant 1 : index
      fir.do_concurrent {
        %15 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %16:2 = hlfir.declare %15 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        %w = arith.constant 7.000000e+00 : f32
        fir.do_concurrent.loop (%arg4) = (%13) to (%14) step (%c1_1) {
          %17 = fir.convert %arg4 : (index) -> i32
          fir.store %17 to %16#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %18 = fir.load %16#0 : !fir.ref<i32>
          %19 = fir.convert %18 : (i32) -> i64
          %20 = hlfir.designate %11#0 (%19)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %w to %20 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @wrapper_constant_used_by_body
// CHECK:         omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[LB:.*]], %{{.*}} -> %[[UB:.*]], %{{.*}} -> %[[ST:.*]] : index, index, index) map_entries(
// CHECK:           omp.teams {
// CHECK-NEXT:        omp.parallel {
// CHECK-NEXT:          %[[W:.*]] = arith.constant 7.000000e+00 : f32
// CHECK:               omp.distribute {
// CHECK-NEXT:            omp.wsloop {
// CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%[[LB]]) to (%[[UB]]) inclusive step (%[[ST]]) {
// CHECK:                 hlfir.assign %[[W]] to
// CHECK:           } {omp.combined}

// Same, but the wrapper op reads memory: it cannot be moved into
// omp.parallel (it would be re-executed per thread), so the pass falls back.
  func.func @wrapper_load_used_by_body(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "m"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %1 = fir.shape %c100 : (index) -> !fir.shape<1>
    %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFunrelated_readEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %6 = arith.subi %c100, %c1 : index
    %7 = omp.map.bounds lower_bound(%c0 : index) upper_bound(%6 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %8 = omp.map.info var_ptr(%2#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%7) name("a") -> !fir.ref<!fir.array<100xf32>>
    %9 = omp.map.info var_ptr(%5#1 : !fir.ref<f32>, f32) map_clauses(to) capture(ByRef) name("m") -> !fir.ref<f32>
    omp.target kernel_type(generic) map_entries(%8 -> %arg2, %9 -> %arg3 : !fir.ref<!fir.array<100xf32>>, !fir.ref<f32>) {
      %c100_0 = arith.constant 100 : index
      %10 = fir.shape %c100_0 : (index) -> !fir.shape<1>
      %11:2 = hlfir.declare %arg2(%10) uniq_name("_QFunrelated_readEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %12:2 = hlfir.declare %arg3 uniq_name("_QFunrelated_readEm") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
      %c1_i32 = arith.constant 1 : i32
      %13 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %14 = fir.convert %c100_i32 : (i32) -> index
      %c1_1 = arith.constant 1 : index
      fir.do_concurrent {
        %15 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %16:2 = hlfir.declare %15 uniq_name("_QFunrelated_readEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        %w = fir.load %12#0 : !fir.ref<f32>
        fir.do_concurrent.loop (%arg4) = (%13) to (%14) step (%c1_1) {
          %17 = fir.convert %arg4 : (index) -> i32
          fir.store %17 to %16#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %18 = fir.load %16#0 : !fir.ref<i32>
          %19 = fir.convert %18 : (i32) -> i64
          %20 = hlfir.designate %11#0 (%19)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %w to %20 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @wrapper_load_used_by_body
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:     host_eval
// CHECK-SAME:    map_entries(
// CHECK-NOT:       omp.teams
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// The loop's bounds are constants, and the loop uses an explicit-shape array
// whose extent is loaded in the target body (`a(n)`). The load reads the
// implicit by-copy map that carries the value of `n` taken on entry to the
// procedure (a snapshot nothing can write), so every thread may run it
// before omp.teams: the teams nest is emitted, and the load, the shape and
// the declaration stay before omp.teams.
  func.func @declare_shape_reads_snapshot(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
    %0 = fir.alloca i32
    %1 = fir.dummy_scope : !fir.dscope
    %2:2 = hlfir.declare %arg1 dummy_scope %1 arg 2 uniq_name("_QFdeclare_shape_reads_snapshotEn") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFdeclare_shape_reads_snapshotEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFdeclare_shape_reads_snapshotEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5 = fir.load %2#0 : !fir.ref<i32>
    fir.store %5 to %0 : !fir.ref<i32>
    %6 = fir.convert %5 : (i32) -> i64
    %7 = fir.convert %6 : (i64) -> index
    %c0 = arith.constant 0 : index
    %8 = arith.cmpi sgt, %7, %c0 : index
    %9 = arith.select %8, %7, %c0 : index
    %10 = fir.shape %9 : (index) -> !fir.shape<1>
    %11:2 = hlfir.declare %arg0(%10) dummy_scope %1 arg 1 uniq_name("_QFdeclare_shape_reads_snapshotEa") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
    %c1 = arith.constant 1 : index
    %c0_0 = arith.constant 0 : index
    %12:3 = fir.box_dims %11#0, %c0_0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
    %c0_1 = arith.constant 0 : index
    %13 = arith.subi %12#1, %c1 : index
    %14 = omp.map.bounds lower_bound(%c0_1 : index) upper_bound(%13 : index) extent(%12#1 : index) stride(%12#2 : index) start_idx(%c1 : index) stride_in_bytes(true)
    %15 = omp.map.info var_ptr(%11#1 : !fir.ref<!fir.array<?xf32>>, f32) map_clauses(tofrom) capture(ByRef) bounds(%14) name("a") -> !fir.ref<!fir.array<?xf32>>
    %16 = omp.map.info var_ptr(%0 : !fir.ref<i32>, i32) map_clauses(implicit) capture(ByCopy) name("") -> !fir.ref<i32>
    omp.target kernel_type(generic) map_entries(%15 -> %arg2, %16 -> %arg3 : !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>) {
      %17 = fir.load %arg3 : !fir.ref<i32>
      %18 = fir.convert %17 : (i32) -> i64
      %c0_2 = arith.constant 0 : index
      %19 = fir.convert %18 : (i64) -> index
      %20 = arith.cmpi sgt, %19, %c0_2 : index
      %21 = arith.select %20, %19, %c0_2 : index
      %22 = fir.shape %21 : (index) -> !fir.shape<1>
      %23:2 = hlfir.declare %arg2(%22) uniq_name("_QFdeclare_shape_reads_snapshotEa") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
      %c1_i32 = arith.constant 1 : i32
      %24 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %25 = fir.convert %c100_i32 : (i32) -> index
      %c1_3 = arith.constant 1 : index
      fir.do_concurrent {
        %26 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %27:2 = hlfir.declare %26 uniq_name("_QFdeclare_shape_reads_snapshotEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%24) to (%25) step (%c1_3) {
          %28 = fir.convert %arg4 : (index) -> i32
          fir.store %28 to %27#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %29 = fir.load %27#0 : !fir.ref<i32>
          %30 = fir.convert %29 : (i32) -> i64
          %31 = hlfir.designate %23#0 (%30)  : (!fir.box<!fir.array<?xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %31 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @declare_shape_reads_snapshot(
// CHECK:         omp.target kernel_type(spmd) host_eval(
// CHECK-SAME:      map_entries(%{{.*}} -> %[[A_ARG:.*]], %{{.*}} -> %[[SNAP_ARG:.*]] : !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>)
// CHECK-NEXT:      fir.load %[[SNAP_ARG]] : !fir.ref<i32>
// CHECK:           fir.shape
// CHECK:           hlfir.declare %[[A_ARG]]({{.*}}uniq_name("_QFdeclare_shape_reads_snapshotEa")
// CHECK-NEXT:      omp.teams {
// CHECK-NEXT:        omp.parallel {
// CHECK:               omp.distribute {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    } {omp.combined}

// Same, but the extent is read from a by-reference map, directly from the
// map's block argument (`fir.load %arg3`, with no declaration in between).
// Every thread runs the load before omp.teams, so it must not read memory
// the loop may write. Neither check applies: it is not a by-copy snapshot,
// and the alias analysis cannot tell what a raw block argument points to, so
// it answers "may modify" for every write in the body. The pass falls back
// to `parallel do`.
  func.func @declare_shape_reads_byref(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
    %0 = fir.alloca i32
    %1 = fir.dummy_scope : !fir.dscope
    %2:2 = hlfir.declare %arg1 dummy_scope %1 arg 2 uniq_name("_QFdeclare_shape_reads_byrefEn") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFdeclare_shape_reads_byrefEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFdeclare_shape_reads_byrefEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5 = fir.load %2#0 : !fir.ref<i32>
    fir.store %5 to %0 : !fir.ref<i32>
    %6 = fir.convert %5 : (i32) -> i64
    %7 = fir.convert %6 : (i64) -> index
    %c0 = arith.constant 0 : index
    %8 = arith.cmpi sgt, %7, %c0 : index
    %9 = arith.select %8, %7, %c0 : index
    %10 = fir.shape %9 : (index) -> !fir.shape<1>
    %11:2 = hlfir.declare %arg0(%10) dummy_scope %1 arg 1 uniq_name("_QFdeclare_shape_reads_byrefEa") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
    %c1 = arith.constant 1 : index
    %c0_0 = arith.constant 0 : index
    %12:3 = fir.box_dims %11#0, %c0_0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
    %c0_1 = arith.constant 0 : index
    %13 = arith.subi %12#1, %c1 : index
    %14 = omp.map.bounds lower_bound(%c0_1 : index) upper_bound(%13 : index) extent(%12#1 : index) stride(%12#2 : index) start_idx(%c1 : index) stride_in_bytes(true)
    %15 = omp.map.info var_ptr(%11#1 : !fir.ref<!fir.array<?xf32>>, f32) map_clauses(tofrom) capture(ByRef) bounds(%14) name("a") -> !fir.ref<!fir.array<?xf32>>
    %16 = omp.map.info var_ptr(%0 : !fir.ref<i32>, i32) map_clauses(to) capture(ByRef) name("n") -> !fir.ref<i32>
    omp.target kernel_type(generic) map_entries(%15 -> %arg2, %16 -> %arg3 : !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>) {
      %17 = fir.load %arg3 : !fir.ref<i32>
      %18 = fir.convert %17 : (i32) -> i64
      %c0_2 = arith.constant 0 : index
      %19 = fir.convert %18 : (i64) -> index
      %20 = arith.cmpi sgt, %19, %c0_2 : index
      %21 = arith.select %20, %19, %c0_2 : index
      %22 = fir.shape %21 : (index) -> !fir.shape<1>
      %23:2 = hlfir.declare %arg2(%22) uniq_name("_QFdeclare_shape_reads_byrefEa") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
      %c1_i32 = arith.constant 1 : i32
      %24 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %25 = fir.convert %c100_i32 : (i32) -> index
      %c1_3 = arith.constant 1 : index
      fir.do_concurrent {
        %26 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %27:2 = hlfir.declare %26 uniq_name("_QFdeclare_shape_reads_byrefEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%24) to (%25) step (%c1_3) {
          %28 = fir.convert %arg4 : (index) -> i32
          fir.store %28 to %27#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %29 = fir.load %27#0 : !fir.ref<i32>
          %30 = fir.convert %29 : (i32) -> i64
          %31 = hlfir.designate %23#0 (%30)  : (!fir.box<!fir.array<?xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %31 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @declare_shape_reads_byref(
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:     host_eval
// CHECK-SAME:    map_entries(
// CHECK:           fir.load
// CHECK:           fir.shape
// CHECK:           hlfir.declare {{.*}}uniq_name("_QFdeclare_shape_reads_byrefEa")
// CHECK-NOT:       omp.teams
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// Same as declare_shape_reads_snapshot, but the loop body also writes the
// by-copy block argument. Lowering does not emit such a write (the snapshot
// is a compiler temporary); the check that every use of the snapshot is a
// load keeps the conversion correct for IR that contains one, and the pass
// falls back.
  func.func @declare_shape_snapshot_written(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
    %0 = fir.alloca i32
    %1 = fir.dummy_scope : !fir.dscope
    %2:2 = hlfir.declare %arg1 dummy_scope %1 arg 2 uniq_name("_QFdeclare_shape_snapshot_writtenEn") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFdeclare_shape_snapshot_writtenEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFdeclare_shape_snapshot_writtenEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5 = fir.load %2#0 : !fir.ref<i32>
    fir.store %5 to %0 : !fir.ref<i32>
    %6 = fir.convert %5 : (i32) -> i64
    %7 = fir.convert %6 : (i64) -> index
    %c0 = arith.constant 0 : index
    %8 = arith.cmpi sgt, %7, %c0 : index
    %9 = arith.select %8, %7, %c0 : index
    %10 = fir.shape %9 : (index) -> !fir.shape<1>
    %11:2 = hlfir.declare %arg0(%10) dummy_scope %1 arg 1 uniq_name("_QFdeclare_shape_snapshot_writtenEa") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
    %c1 = arith.constant 1 : index
    %c0_0 = arith.constant 0 : index
    %12:3 = fir.box_dims %11#0, %c0_0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
    %c0_1 = arith.constant 0 : index
    %13 = arith.subi %12#1, %c1 : index
    %14 = omp.map.bounds lower_bound(%c0_1 : index) upper_bound(%13 : index) extent(%12#1 : index) stride(%12#2 : index) start_idx(%c1 : index) stride_in_bytes(true)
    %15 = omp.map.info var_ptr(%11#1 : !fir.ref<!fir.array<?xf32>>, f32) map_clauses(tofrom) capture(ByRef) bounds(%14) name("a") -> !fir.ref<!fir.array<?xf32>>
    %16 = omp.map.info var_ptr(%0 : !fir.ref<i32>, i32) map_clauses(implicit) capture(ByCopy) name("") -> !fir.ref<i32>
    omp.target kernel_type(generic) map_entries(%15 -> %arg2, %16 -> %arg3 : !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>) {
      %17 = fir.load %arg3 : !fir.ref<i32>
      %18 = fir.convert %17 : (i32) -> i64
      %c0_2 = arith.constant 0 : index
      %19 = fir.convert %18 : (i64) -> index
      %20 = arith.cmpi sgt, %19, %c0_2 : index
      %21 = arith.select %20, %19, %c0_2 : index
      %22 = fir.shape %21 : (index) -> !fir.shape<1>
      %23:2 = hlfir.declare %arg2(%22) uniq_name("_QFdeclare_shape_snapshot_writtenEa") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
      %c1_i32 = arith.constant 1 : i32
      %24 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %25 = fir.convert %c100_i32 : (i32) -> index
      %c1_3 = arith.constant 1 : index
      fir.do_concurrent {
        %26 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %27:2 = hlfir.declare %26 uniq_name("_QFdeclare_shape_snapshot_writtenEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg4) = (%24) to (%25) step (%c1_3) {
          %28 = fir.convert %arg4 : (index) -> i32
          fir.store %28 to %27#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %29 = fir.load %27#0 : !fir.ref<i32>
          %30 = fir.convert %29 : (i32) -> i64
          %31 = hlfir.designate %23#0 (%30)  : (!fir.box<!fir.array<?xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %31 : f32, !fir.ref<f32>
          fir.store %28 to %arg3 : !fir.ref<i32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @declare_shape_snapshot_written(
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:     host_eval
// CHECK-SAME:    map_entries(
// CHECK-NOT:       omp.teams
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// An extent load feeding the declaration of `b(n)`, which the loop does not
// use: nothing computed from it reaches the loop, so the teams nest is kept
// and the load stays before omp.teams.
  func.func @declare_shape_reads_memory_unused(%arg0: !fir.ref<!fir.array<100xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "b"}, %arg2: !fir.ref<i32> {fir.bindc_name = "n"}) {
    %0 = fir.alloca i32
    %1 = fir.dummy_scope : !fir.dscope
    %c100 = arith.constant 100 : index
    %2 = fir.shape %c100 : (index) -> !fir.shape<1>
    %3:2 = hlfir.declare %arg0(%2) dummy_scope %1 arg 1 uniq_name("_QFdeclare_shape_reads_memory_unusedEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
    %4:2 = hlfir.declare %arg2 dummy_scope %1 arg 3 uniq_name("_QFdeclare_shape_reads_memory_unusedEn") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFdeclare_shape_reads_memory_unusedEi"}>
    %6:2 = hlfir.declare %5 uniq_name("_QFdeclare_shape_reads_memory_unusedEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %7 = fir.load %4#0 : !fir.ref<i32>
    fir.store %7 to %0 : !fir.ref<i32>
    %8 = fir.convert %7 : (i32) -> i64
    %9 = fir.convert %8 : (i64) -> index
    %c0 = arith.constant 0 : index
    %10 = arith.cmpi sgt, %9, %c0 : index
    %11 = arith.select %10, %9, %c0 : index
    %12 = fir.shape %11 : (index) -> !fir.shape<1>
    %13:2 = hlfir.declare %arg1(%12) dummy_scope %1 arg 2 uniq_name("_QFdeclare_shape_reads_memory_unusedEb") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
    %c1 = arith.constant 1 : index
    %c0_0 = arith.constant 0 : index
    %14 = arith.subi %c100, %c1 : index
    %15 = omp.map.bounds lower_bound(%c0_0 : index) upper_bound(%14 : index) extent(%c100 : index) stride(%c1 : index) start_idx(%c1 : index)
    %16 = omp.map.info var_ptr(%3#1 : !fir.ref<!fir.array<100xf32>>, !fir.array<100xf32>) map_clauses(tofrom) capture(ByRef) bounds(%15) name("a") -> !fir.ref<!fir.array<100xf32>>
    %c1_1 = arith.constant 1 : index
    %c0_2 = arith.constant 0 : index
    %17:3 = fir.box_dims %13#0, %c0_2 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
    %c0_3 = arith.constant 0 : index
    %18 = arith.subi %17#1, %c1_1 : index
    %19 = omp.map.bounds lower_bound(%c0_3 : index) upper_bound(%18 : index) extent(%17#1 : index) stride(%17#2 : index) start_idx(%c1_1 : index) stride_in_bytes(true)
    %20 = omp.map.info var_ptr(%13#1 : !fir.ref<!fir.array<?xf32>>, f32) map_clauses(tofrom) capture(ByRef) bounds(%19) name("b") -> !fir.ref<!fir.array<?xf32>>
    %21 = omp.map.info var_ptr(%0 : !fir.ref<i32>, i32) map_clauses(implicit) capture(ByCopy) name("") -> !fir.ref<i32>
    omp.target kernel_type(generic) map_entries(%16 -> %arg3, %20 -> %arg4, %21 -> %arg5 : !fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>) {
      %22 = fir.load %arg5 : !fir.ref<i32>
      %23 = fir.convert %22 : (i32) -> i64
      %c0_4 = arith.constant 0 : index
      %24 = fir.convert %23 : (i64) -> index
      %25 = arith.cmpi sgt, %24, %c0_4 : index
      %26 = arith.select %25, %24, %c0_4 : index
      %c100_5 = arith.constant 100 : index
      %27 = fir.shape %c100_5 : (index) -> !fir.shape<1>
      %28:2 = hlfir.declare %arg3(%27) uniq_name("_QFdeclare_shape_reads_memory_unusedEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %29 = fir.shape %26 : (index) -> !fir.shape<1>
      %30:2 = hlfir.declare %arg4(%29) uniq_name("_QFdeclare_shape_reads_memory_unusedEb") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
      %c1_i32 = arith.constant 1 : i32
      %31 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %32 = fir.convert %c100_i32 : (i32) -> index
      %c1_6 = arith.constant 1 : index
      fir.do_concurrent {
        %33 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %34:2 = hlfir.declare %33 uniq_name("_QFdeclare_shape_reads_memory_unusedEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg6) = (%31) to (%32) step (%c1_6) {
          %35 = fir.convert %arg6 : (index) -> i32
          fir.store %35 to %34#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %36 = fir.load %34#0 : !fir.ref<i32>
          %37 = fir.convert %36 : (i32) -> i64
          %38 = hlfir.designate %28#0 (%37)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %38 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @declare_shape_reads_memory_unused(
// CHECK:         omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[LB:.*]], %{{.*}} -> %[[UB:.*]], %{{.*}} -> %[[ST:.*]] : index, index, index) map_entries(
// CHECK:           fir.load
// CHECK:           hlfir.declare {{.*}}uniq_name("_QFdeclare_shape_reads_memory_unusedEb")
// CHECK:           omp.teams {
// CHECK-NEXT:        omp.parallel {
// CHECK:               omp.distribute {
// CHECK-NEXT:            omp.wsloop {
// CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%[[LB]]) to (%[[UB]]) inclusive step (%[[ST]]) {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    } {omp.combined}
}
