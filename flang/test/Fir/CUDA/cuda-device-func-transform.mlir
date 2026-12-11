// RUN: fir-opt --split-input-file --cuf-transform-device-func %s | FileCheck %s
// RUN: fir-opt --split-input-file --cuf-transform-device-func --mlir-print-debuginfo \
// RUN:   --mlir-print-local-scope %s | FileCheck %s --check-prefix=LOC

func.func @_QPsub_device1() attributes {cuf.proc_attr = #cuf.cuda_proc<device>} {
  return
}

func.func @_QPsub_device2(%arg0: !fir.ref<f32> {fir.bindc_name = "i", cuf.proc_attr = #cuf.cuda_proc<device>}) attributes {cuf.proc_attr = #cuf.cuda_proc<device>} {
  %0 = fir.declare %arg0 uniq_name("_QFsub1Ei") : (!fir.ref<f32>) -> !fir.ref<f32>
  %cst = arith.constant 2.000000e+00 : f32
  fir.store %cst to %0 : !fir.ref<f32>
  return
}

func.func @_QPsub_global1() attributes {cuf.proc_attr = #cuf.cuda_proc<global>} {
  %cst = arith.constant 2.000000e+00 : f32
  return
}

func.func @_QPsub_host_device1() attributes {cuf.proc_attr = #cuf.cuda_proc<host_device>} {
  return
}

func.func private @_QMmod1Psub1(!fir.ref<!fir.array<10xi32>> {cuf.data_attr = #cuf.cuda<device>}) attributes {cuf.proc_attr = #cuf.cuda_proc<global>}

// CHECK-LABEL:  module attributes {gpu.container_module}

// CHECK-NOT: func.func @_QPsub_device1()

// CHECK-NOT: func.func @_QPsub_device2(%arg0: !fir.ref<f32> {fir.bindc_name = "i", cuf.data_attr = #cuf.cuda<device>}) attributes {cuf.proc_attr = #cuf.cuda_proc<device>}

// CHECK: func.func @_QPsub_host_device1()

// CHECK-LABEL: gpu.module @cuda_device_mod

// CHECK: gpu.func @_QPsub_device1()

// CHECK: gpu.func @_QPsub_device2(%[[ARG0:.*]]: !fir.ref<f32>
// CHECK:   %[[DECL:.*]] = fir.declare %[[ARG0]] uniq_name("_QFsub1Ei") : (!fir.ref<f32>) -> !fir.ref<f32>
// CHECK:   %[[CST:.*]] = arith.constant 2.000000e+00 : f32
// CHECK:   fir.store %[[CST]] to %[[DECL]] : !fir.ref<f32>
// CHECK:   gpu.return
// CHECK: }

// CHECK: gpu.func @_QPsub_global1() kernel

// CHECK: gpu.func @_QPsub_host_device1()

// CHECK: func.func nested @_QMmod1Psub1(!fir.ref<!fir.array<10xi32>> {cuf.data_attr = #cuf.cuda<device>}) attributes {gpu.kernel}

// CHECK: func.func @_QPsub_global1() attributes {cuf.proc_attr = #cuf.cuda_proc<global>}
// CHECK-NEXT: return

// -----

func.func @_QPdevsub() -> i32 attributes {cuf.proc_attr = #cuf.cuda_proc<device>} {
  %c1_i32 = arith.constant 1 : i32
  return %c1_i32 : i32
}

// CHECK-LABEL: gpu.module @cuda_device_mod

// CHECK: gpu.func @_QPdevsub() -> i32

// CHECK: gpu.return %{{.*}} : i32

// -----

func.func @hostFuncUsedInDevice() {
  return
}

func.func @_QPsub_device4() attributes {cuf.proc_attr = #cuf.cuda_proc<device>} {
  fir.call @hostFuncUsedInDevice() : () -> ()
  return
}

// CHECK-LABEL: module attributes {gpu.container_module}
// CHECK: func.func @hostFuncUsedInDevice()
// CHECK: gpu.module @cuda_device_mod
// CHECK: func.func @hostFuncUsedInDevice()
// CHECK: gpu.func @_QPsub_device4()
// CHECK: fir.call @hostFuncUsedInDevice() : () -> ()

// -----

func.func @_QPsub_grid_global1() attributes {cuf.proc_attr = #cuf.cuda_proc<grid_global>} {
  %cst = arith.constant 2.000000e+00 : f32
  return
}

// CHEC-LABEL: gpu.module @cuda_device_mod {
// CHECK: gpu.func @_QPsub_grid_global1() kernel

// CHECK-LABEL: func.func @_QPsub_grid_global1()

// -----

func.func @hostFuncUsedInDevice() {
  return
}

func.func @_QPsub_host() {
  %c1 = arith.constant 1 : index
  %c1_i32 = arith.constant 1 : i32
  cuf.kernel<<<%c1_i32, %c1_i32>>> (%arg0 : index) = (%c1 : index) to (%c1 : index)  step (%c1 : index) {
    fir.call @hostFuncUsedInDevice() : () -> ()
    "fir.end"() : () -> ()
  }
  return
}

// CHECK-LABEL: func.func @hostFuncUsedInDevice()
// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK: func.func @hostFuncUsedInDevice()

// -----

func.func @_QPpartialsumshflshflr8(%arg0: !fir.ref<!fir.array<?xf64>> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "a"}, %arg1: i32 {fir.bindc_name = "n"}) attributes {cuf.proc_attr = #cuf.cuda_proc<global>} {
  %c2_i32 = arith.constant 2 : i32
  %c10_i32 = arith.constant 10 : i32
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca i32
  fir.store %arg1 to %1 : !fir.ref<i32>
  %2 = fir.declare %1 dummy_scope %0 uniq_name("_QFpartialsumshflshflr8En") fortran_attrs<intent_in, value> : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %9 = fir.alloca i32 {bindc_name = "i", uniq_name = "_QFpartialsumshflshflr8Ei"}
  %10 = fir.declare %9 uniq_name("_QFpartialsumshflshflr8Ei") : (!fir.ref<i32>) -> !fir.ref<i32>
  %13 = fir.alloca i32 {bindc_name = "__builtin_warpsize", uniq_name = "_QM__fortran_builtinsEC__builtin_warpsize"}
  %14 = fir.declare %13 uniq_name("_QM__fortran_builtinsEC__builtin_warpsize") : (!fir.ref<i32>) -> !fir.ref<i32>
  %15 = fir.load %2 : !fir.ref<i32>
  %16 = fir.convert %15 : (i32) -> index
  %17 = arith.cmpi sgt, %16, %c0 : index
  %18 = arith.select %17, %16, %c0 : index
  %19 = fir.shape %18 : (index) -> !fir.shape<1>
  %20 = fir.declare %arg0(%19) dummy_scope %0 uniq_name("_QFpartialsumshflshflr8Ea") data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.array<?xf64>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf64>>
  cf.br ^bb1
^bb1:  // 2 preds: ^bb0, ^bb2
  %21 = fir.load %10 : !fir.ref<i32>
  %22 = arith.cmpi slt, %21, %c10_i32 : i32
  cf.cond_br %22, ^bb2, ^bb3
^bb2:  // pred: ^bb1
  %23 = fir.load %10 : !fir.ref<i32>
  %24 = arith.muli %23, %c2_i32 : i32
  %25 = fir.convert %24 : (i32) -> f64
  %26 = fir.convert %23 : (i32) -> i64
  %27 = fir.array_coor %20(%19) %26 : (!fir.ref<!fir.array<?xf64>>, !fir.shape<1>, i64) -> !fir.ref<f64>
  fir.store %25 to %27 : !fir.ref<f64>
  cf.br ^bb1
^bb3:  // pred: ^bb1
  return
}

// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK: gpu.func @_QPpartialsumshflshflr8(%{{.*}}) kernel
      
// CHECK: func.func @_QPpartialsumshflshflr8

// -----

func.func @_QPldg_attrs(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "a", fir.fortran_attrs = #fir.var_attrs<intent_out>}, %arg1: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "b", fir.fortran_attrs = #fir.var_attrs<intent_in>}) attributes {cuf.proc_attr = #cuf.cuda_proc<global>} {
  %c10 = arith.constant 10 : index
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c10 : (index) -> !fir.shape<1>
  %0 = fir.declare %arg0(%shape) dummy_scope %scope arg 1 uniq_name("_QFldg_attrsEa") fortran_attrs<intent_out> : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  %1 = fir.declare %arg1(%shape) dummy_scope %scope arg 2 uniq_name("_QFldg_attrsEb") fortran_attrs<intent_in> : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  return
}

// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK: gpu.func @_QPldg_attrs(%{{[^:]*}}: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "a", fir.fortran_attrs = #fir.var_attrs<intent_out>}, %{{[^:]*}}: !fir.ref<!fir.array<?xf32>> {{{.*}}llvm.noalias, llvm.readonly}) kernel

// -----

func.func @_QPvalue_in(%arg0: i32 {fir.bindc_name = "n", fir.fortran_attrs = #fir.var_attrs<intent_in>}) attributes {cuf.proc_attr = #cuf.cuda_proc<global>} {
  %scope = fir.dummy_scope : !fir.dscope
  %0 = fir.alloca i32
  fir.store %arg0 to %0 : !fir.ref<i32>
  %1 = fir.declare %0 dummy_scope %scope uniq_name("_QPvalue_inEn") fortran_attrs<intent_in, value> : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  return
}

// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK: gpu.func @_QPvalue_in(%{{.*}}: i32 {fir.bindc_name = "n", fir.fortran_attrs = #fir.var_attrs<intent_in>}) kernel

// -----

// A VALUE dummy of derived type is passed by reference and stays unmarked.

func.func @_QPvalue_ref_in(%arg0: !fir.ref<!fir.type<_QFvalue_ref_inTt{a:f32}>> {fir.bindc_name = "d", fir.fortran_attrs = #fir.var_attrs<intent_in>}) attributes {cuf.proc_attr = #cuf.cuda_proc<global>} {
  %scope = fir.dummy_scope : !fir.dscope
  %0 = fir.declare %arg0 dummy_scope %scope arg 1 uniq_name("_QFvalue_ref_inEd") fortran_attrs<intent_in, value> : (!fir.ref<!fir.type<_QFvalue_ref_inTt{a:f32}>>, !fir.dscope) -> !fir.ref<!fir.type<_QFvalue_ref_inTt{a:f32}>>
  return
}

// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK: gpu.func @_QPvalue_ref_in(%{{[^:]*}}: !fir.ref<!fir.type<_QFvalue_ref_inTt{a:f32}>> {fir.bindc_name = "d", fir.fortran_attrs = #fir.var_attrs<intent_in>}) kernel

// -----

// A VALUE C pointer is passed in the argument itself, and its declare is on a
// local copy. The pointer may be written through.

func.func @_QPvalue_cptr_in(%arg0: !fir.ref<i64> {fir.bindc_name = "p", fir.fortran_attrs = #fir.var_attrs<intent_in>}) attributes {cuf.proc_attr = #cuf.cuda_proc<global>} {
  %scope = fir.dummy_scope : !fir.dscope
  %0 = fir.alloca !fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>
  %1 = fir.coordinate_of %0, __address : (!fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>>) -> !fir.ref<i64>
  %2 = fir.convert %arg0 : (!fir.ref<i64>) -> i64
  fir.store %2 to %1 : !fir.ref<i64>
  %3 = fir.declare %0 dummy_scope %scope arg 1 uniq_name("_QFvalue_cptr_inEp") fortran_attrs<intent_in, value> : (!fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>>, !fir.dscope) -> !fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>>
  return
}

// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK: gpu.func @_QPvalue_cptr_in(%{{[^:]*}}: !fir.ref<i64> {fir.bindc_name = "p", fir.fortran_attrs = #fir.var_attrs<intent_in>}) kernel

// -----

// A declare inlined from a callee keeps the callee's dummy scope and argument
// position. It says nothing about the arguments of the enclosing kernel.

func.func @_QPinlined_in(%arg0: !fir.ref<f32> {fir.bindc_name = "r", fir.fortran_attrs = #fir.var_attrs<intent_out>}) attributes {cuf.proc_attr = #cuf.cuda_proc<global>} {
  %cst = arith.constant 1.000000e+01 : f32
  %scope = fir.dummy_scope : !fir.dscope
  %0 = fir.declare %arg0 dummy_scope %scope arg 1 uniq_name("_QFinlined_inEr") fortran_attrs<intent_out> : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  %1 = fir.alloca f32 {bindc_name = "x", uniq_name = "_QFinlined_inEx"}
  %2 = fir.declare %1 uniq_name("_QFinlined_inEx") : (!fir.ref<f32>) -> !fir.ref<f32>
  %callee_scope = fir.dummy_scope : !fir.dscope
  %3 = fir.declare %2 dummy_scope %callee_scope arg 1 uniq_name("_QFcalleeEx") fortran_attrs<intent_in> : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  %4 = fir.declare %0 dummy_scope %callee_scope arg 2 uniq_name("_QFcalleeEy") fortran_attrs<intent_out> : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  fir.store %cst to %4 : !fir.ref<f32>
  return
}

// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK: gpu.func @_QPinlined_in(%{{[^:]*}}: !fir.ref<f32> {fir.bindc_name = "r", fir.fortran_attrs = #fir.var_attrs<intent_out>}) kernel

// -----

// The argument position of a declare is its position in the source. The result
// of a character function comes first in the signature, so position 1 is not
// the first argument.

func.func @_QPchar_result(%arg0: !fir.ref<!fir.char<1,4>>, %arg1: index, %arg2: !fir.ref<i32> {fir.bindc_name = "n", fir.fortran_attrs = #fir.var_attrs<intent_in>}) -> !fir.boxchar<1> attributes {cuf.proc_attr = #cuf.cuda_proc<device>} {
  %c4 = arith.constant 4 : index
  %scope = fir.dummy_scope : !fir.dscope
  %0 = fir.declare %arg0 typeparams %c4 uniq_name("_QFchar_resultEc") : (!fir.ref<!fir.char<1,4>>, index) -> !fir.ref<!fir.char<1,4>>
  %1 = fir.declare %arg2 dummy_scope %scope arg 1 uniq_name("_QFchar_resultEn") fortran_attrs<intent_in> : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.emboxchar %0, %c4 : (!fir.ref<!fir.char<1,4>>, index) -> !fir.boxchar<1>
  return %2 : !fir.boxchar<1>
}

// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK: gpu.func @_QPchar_result(%{{[^:]*}}: !fir.ref<!fir.char<1,4>>, %{{[^:]*}}: index, %{{[^:]*}}: !fir.ref<i32> {fir.bindc_name = "n", fir.fortran_attrs = #fir.var_attrs<intent_in>, llvm.noalias, llvm.readonly}) -> !fir.boxchar<1>

// -----

// The declare of a CONTIGUOUS dummy is not applied to the argument itself.

func.func @_QPcontiguous_in(%arg0: !fir.box<!fir.array<?xf32>> {fir.bindc_name = "b", fir.contiguous, fir.fortran_attrs = #fir.var_attrs<intent_in>}) attributes {cuf.proc_attr = #cuf.cuda_proc<device>} {
  %c0 = arith.constant 0 : index
  %scope = fir.dummy_scope : !fir.dscope
  %0 = fir.box_addr %arg0 : (!fir.box<!fir.array<?xf32>>) -> !fir.ref<!fir.array<?xf32>>
  %1:3 = fir.box_dims %arg0, %c0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
  %2 = fir.shape %1#1 : (index) -> !fir.shape<1>
  %3 = fir.declare %0(%2) dummy_scope %scope arg 1 uniq_name("_QFcontiguous_inEb") fortran_attrs<contiguous, intent_in> : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  return
}

// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK: gpu.func @_QPcontiguous_in(%{{[^:]*}}: !fir.box<!fir.array<?xf32>> {fir.bindc_name = "b", fir.contiguous, fir.fortran_attrs = #fir.var_attrs<intent_in>, llvm.noalias, llvm.readonly})

// -----

func.func @_QPsub_maxtnid() attributes {cuf.launch_bounds = #cuf.launch_bounds<maxTPB = 256 : i64, minBPM = 2 : i64, upperBoundClusterSize = 3 : i64>, cuf.proc_attr = #cuf.cuda_proc<global>} {
  %cst = arith.constant 2.000000e+00 : f32
  return
}

// CHECK: gpu.func @_QPsub_maxtnid() kernel attributes {nvvm.maxntid = array<i32: 256, 1, 1>, nvvm.minctasm = 2 : i64}

// -----

// The minimum-blocks-per-multiprocessor operand is optional: only maxntid is set.
func.func @_QPsub_maxtnid_only() attributes {cuf.launch_bounds = #cuf.launch_bounds<maxTPB = 256 : i64>, cuf.proc_attr = #cuf.cuda_proc<global>} {
  %cst = arith.constant 2.000000e+00 : f32
  return
}

// CHECK: gpu.func @_QPsub_maxtnid_only() kernel attributes {nvvm.maxntid = array<i32: 256, 1, 1>}
// CHECK-NOT: nvvm.minctasm

// -----

// ACC routines are materialized and moved to the GPU module later by the
// OpenACC pipeline. Do not clone them while collecting CUDA device callees.
func.func @acc_routine() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_info]>} {
  return
}

func.func @cuda_global() attributes {cuf.proc_attr = #cuf.cuda_proc<global>} {
  fir.call @acc_routine() : () -> ()
  return
}

// CHECK-LABEL: func.func @acc_routine()
// CHECK-LABEL: gpu.module @cuda_device_mod
// CHECK-NOT: func.func @acc_routine()
// CHECK-NOT: gpu.func @acc_routine()
// CHECK: gpu.func @cuda_global() kernel
// CHECK: fir.call @acc_routine() : () -> ()

// -----

func.func @_QPsub_global_endline() attributes {cuf.proc_attr = #cuf.cuda_proc<global>} {
  %cst = arith.constant 2.000000e+00 : f32 loc(#loc_body)
  return loc(#loc_end)
} loc(#loc_decl)
#loc_decl = loc("test.cuf":4:3)
#loc_body = loc("test.cuf":10:5)
#loc_end = loc("test.cuf":15:3)

// LOC-LABEL: func.func @_QPsub_global_endline()
// LOC: return loc("test.cuf":15:3)
// LOC-NEXT: } loc("test.cuf":4:3)
