// Tests the rule that decides, for a `do concurrent` loop that is already
// directly inside a user-written omp.target region, whether a
// `teams distribute parallel do` nest may be emitted there (canEmitTeamsInTarget)
// or the pass must fall back to a `parallel do` nest.
//
// Besides the loop, the target body may only contain ops that serve the loop
// (its bounds or values used in its body) or declare variables, plus
// constants. Anything else, even a side-effect-free read, makes the pass fall
// back: code outside the teams region is executed once per team on the GPU,
// and OpenMP does not allow code between `target` and a nested `teams`.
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
// When the teams nest is emitted, the code left before omp.teams is only
// constants, shapes and declarations (the loop's bound computations are
// re-evaluated inside omp.parallel and the originals erased). Reads remain
// there only if they feed declarations that the loop does not use.

// RUN: fir-opt --omp-do-concurrent-conversion="map-to=device" %s | FileCheck %s

module attributes {omp.is_target_device = false} {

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
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:       fir.load
// CHECK-NOT:       fir.alloca
// CHECK-NOT:       fir.convert
// CHECK:           omp.teams {
// CHECK-NEXT:        omp.parallel {
// CHECK:               omp.distribute {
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
// CHECK-NOT:       omp.teams
// CHECK-NOT:       omp.distribute
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// A loop bound read from memory (a mapped variable): re-reading it per
// thread inside omp.parallel could observe writes made by iterations, so the
// pass falls back to `parallel do`, which reads it once before omp.parallel.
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
// CHECK:         omp.target kernel_type(generic)
// CHECK-NOT:       omp.teams
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// An op in the `fir.do_concurrent` wrapper (outside the inner loop op) other
// than the loop variable's storage, used by the loop body. The converted body
// still uses it, so it must not be erased with the wrapper: being free of
// memory effects, it is moved into omp.parallel and the teams nest is kept.
// (Previously this crashed with "expected that op has no uses".)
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
// CHECK:         omp.target kernel_type(generic)
// CHECK:           omp.teams {
// CHECK-NEXT:        omp.parallel {
// CHECK-NEXT:          %[[W:.*]] = arith.constant 7.000000e+00 : f32
// CHECK:               omp.distribute {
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
// CHECK-NOT:       omp.teams
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// The loop's bounds are constants, but the loop uses an explicit-shape array
// whose extent is loaded in the target body (`a(n)`). The declaration stays
// before omp.teams, and values computed there and used in omp.parallel are
// miscompiled by the device link when the device code is not optimized
// beforehand (flang without -O: OpenMPOpt's SPMD conversion leaves the
// allocations that carry them to the parallel region unguarded). So the pass
// falls back to `parallel do`.
  func.func @declare_shape_reads_memory(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
    %0 = fir.alloca i32
    %1 = fir.dummy_scope : !fir.dscope
    %2:2 = hlfir.declare %arg1 dummy_scope %1 arg 2 uniq_name("_QFdeclare_shape_reads_memoryEn") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
    %3 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFdeclare_shape_reads_memoryEi"}>
    %4:2 = hlfir.declare %3 uniq_name("_QFdeclare_shape_reads_memoryEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
    %5 = fir.load %2#0 : !fir.ref<i32>
    fir.store %5 to %0 : !fir.ref<i32>
    %6 = fir.convert %5 : (i32) -> i64
    %7 = fir.convert %6 : (i64) -> index
    %c0 = arith.constant 0 : index
    %8 = arith.cmpi sgt, %7, %c0 : index
    %9 = arith.select %8, %7, %c0 : index
    %10 = fir.shape %9 : (index) -> !fir.shape<1>
    %11:2 = hlfir.declare %arg0(%10) dummy_scope %1 arg 1 uniq_name("_QFdeclare_shape_reads_memoryEa") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
    %c1 = arith.constant 1 : index
    %c0_0 = arith.constant 0 : index
    %12:3 = fir.box_dims %11#0, %c0_0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
    %c0_1 = arith.constant 0 : index
    %13 = arith.subi %12#1, %c1 : index
    %14 = omp.map.bounds lower_bound(%c0_1 : index) upper_bound(%13 : index) extent(%12#1 : index) stride(%12#2 : index) start_idx(%c1 : index) stride_in_bytes(true)
    %15 = omp.map.info var_ptr(%11#1 : !fir.ref<!fir.array<?xf32>>, f32) map_clauses(tofrom) capture(ByRef) bounds(%14) name("a") -> !fir.ref<!fir.array<?xf32>>
    %16 = omp.map.info var_ptr(%2#1 : !fir.ref<i32>, i32) map_clauses(to) capture(ByRef) name("n") -> !fir.ref<i32>
    %17 = omp.map.info var_ptr(%0 : !fir.ref<i32>, i32) map_clauses(implicit) capture(ByCopy) name("") -> !fir.ref<i32>
    omp.target kernel_type(generic) map_entries(%15 -> %arg2, %16 -> %arg3, %17 -> %arg4 : !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>, !fir.ref<i32>) {
      %18 = fir.load %arg4 : !fir.ref<i32>
      %19 = fir.convert %18 : (i32) -> i64
      %c0_2 = arith.constant 0 : index
      %20 = fir.convert %19 : (i64) -> index
      %21 = arith.cmpi sgt, %20, %c0_2 : index
      %22 = arith.select %21, %20, %c0_2 : index
      %23 = fir.shape %22 : (index) -> !fir.shape<1>
      %24:2 = hlfir.declare %arg2(%23) uniq_name("_QFdeclare_shape_reads_memoryEa") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
      %25:2 = hlfir.declare %arg3 uniq_name("_QFdeclare_shape_reads_memoryEn") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
      %c1_i32 = arith.constant 1 : i32
      %26 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %27 = fir.convert %c100_i32 : (i32) -> index
      %c1_3 = arith.constant 1 : index
      fir.do_concurrent {
        %28 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %29:2 = hlfir.declare %28 uniq_name("_QFdeclare_shape_reads_memoryEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg5) = (%26) to (%27) step (%c1_3) {
          %30 = fir.convert %arg5 : (index) -> i32
          fir.store %30 to %29#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %31 = fir.load %29#0 : !fir.ref<i32>
          %32 = fir.convert %31 : (i32) -> i64
          %33 = hlfir.designate %24#0 (%32)  : (!fir.box<!fir.array<?xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %33 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @declare_shape_reads_memory(
// CHECK:         omp.target kernel_type(generic)
// CHECK:           fir.load
// CHECK:           fir.shape
// CHECK:           hlfir.declare {{.*}}uniq_name("_QFdeclare_shape_reads_memoryEa")
// CHECK-NOT:       omp.teams
// CHECK:           omp.parallel {
// CHECK:             omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    {{^ *}}}{{$}}

// The same load feeds the declaration of `b(n)`, which the loop does not use:
// nothing computed from it reaches omp.parallel, so the teams nest is kept and
// the load stays before omp.teams.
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
    %21 = omp.map.info var_ptr(%4#1 : !fir.ref<i32>, i32) map_clauses(to) capture(ByRef) name("n") -> !fir.ref<i32>
    %22 = omp.map.info var_ptr(%0 : !fir.ref<i32>, i32) map_clauses(implicit) capture(ByCopy) name("") -> !fir.ref<i32>
    omp.target kernel_type(generic) map_entries(%16 -> %arg3, %20 -> %arg4, %21 -> %arg5, %22 -> %arg6 : !fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>, !fir.ref<i32>) {
      %23 = fir.load %arg6 : !fir.ref<i32>
      %24 = fir.convert %23 : (i32) -> i64
      %c0_4 = arith.constant 0 : index
      %25 = fir.convert %24 : (i64) -> index
      %26 = arith.cmpi sgt, %25, %c0_4 : index
      %27 = arith.select %26, %25, %c0_4 : index
      %c100_5 = arith.constant 100 : index
      %28 = fir.shape %c100_5 : (index) -> !fir.shape<1>
      %29:2 = hlfir.declare %arg3(%28) uniq_name("_QFdeclare_shape_reads_memory_unusedEa") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
      %30 = fir.shape %27 : (index) -> !fir.shape<1>
      %31:2 = hlfir.declare %arg4(%30) uniq_name("_QFdeclare_shape_reads_memory_unusedEb") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
      %32:2 = hlfir.declare %arg5 uniq_name("_QFdeclare_shape_reads_memory_unusedEn") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
      %c1_i32 = arith.constant 1 : i32
      %33 = fir.convert %c1_i32 : (i32) -> index
      %c100_i32 = arith.constant 100 : i32
      %34 = fir.convert %c100_i32 : (i32) -> index
      %c1_6 = arith.constant 1 : index
      fir.do_concurrent {
        %35 = fir.alloca i32 <{bindc_name = "i", pinned}>
        %36:2 = hlfir.declare %35 uniq_name("_QFdeclare_shape_reads_memory_unusedEi") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
        fir.do_concurrent.loop (%arg7) = (%33) to (%34) step (%c1_6) {
          %37 = fir.convert %arg7 : (index) -> i32
          fir.store %37 to %36#0 : !fir.ref<i32>
          %cst = arith.constant 1.000000e+00 : f32
          %38 = fir.load %36#0 : !fir.ref<i32>
          %39 = fir.convert %38 : (i32) -> i64
          %40 = hlfir.designate %29#0 (%39)  : (!fir.ref<!fir.array<100xf32>>, i64) -> !fir.ref<f32>
          hlfir.assign %cst to %40 : f32, !fir.ref<f32>
        }
      }
      omp.terminator
    }
    return
  }

// CHECK-LABEL: func.func @declare_shape_reads_memory_unused(
// CHECK:         omp.target kernel_type(generic)
// CHECK:           fir.load
// CHECK:           hlfir.declare {{.*}}uniq_name("_QFdeclare_shape_reads_memory_unusedEb")
// CHECK:           omp.teams {
// CHECK-NEXT:        omp.parallel {
// CHECK:               omp.distribute {
// CHECK-NEXT:            omp.wsloop {
// CHECK:           } {omp.combined}
// CHECK:           omp.terminator
// CHECK-NEXT:    } {omp.combined}
}
