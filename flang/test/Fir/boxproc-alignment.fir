// The boxed-procedure pass rebuilds the allocation of an object whose type
// has a procedure pointer component. The new operation keeps the alignment.
// RUN: fir-opt --boxed-procedure %s | FileCheck %s

func.func @aligned_alloca() {
  %0 = fir.alloca !fir.type<_QMmTt{p:!fir.boxproc<() -> ()>,v:!fir.array<4xf32>}> <{alignment = 256 : i64, bindc_name = "x", uniq_name = "_QFsEx"}>
  fir.call @use_t(%0) : (!fir.ref<!fir.type<_QMmTt{p:!fir.boxproc<() -> ()>,v:!fir.array<4xf32>}>>) -> ()
  return
}
// CHECK-LABEL: func.func @aligned_alloca(
// CHECK: fir.alloca !fir.type<_QMmTtUnboxProc{p:() -> (),v:!fir.array<4xf32>}> <{alignment = 256 : i64, bindc_name = "x", uniq_name = "_QFsEx"}>

func.func @aligned_allocmem(%n : index) {
  %0 = fir.allocmem !fir.array<?x!fir.type<_QMmTt{p:!fir.boxproc<() -> ()>,v:!fir.array<4xf32>}>>, %n <{alignment = 256 : i64, bindc_name = ".tmp.copy_in", uniq_name = ""}>
  fir.freemem %0 : !fir.heap<!fir.array<?x!fir.type<_QMmTt{p:!fir.boxproc<() -> ()>,v:!fir.array<4xf32>}>>>
  return
}
// CHECK-LABEL: func.func @aligned_allocmem(
// CHECK: fir.allocmem !fir.array<?x!fir.type<_QMmTtUnboxProc{p:() -> (),v:!fir.array<4xf32>}>>, %{{.*}} <{alignment = 256 : i64, bindc_name = ".tmp.copy_in", uniq_name = ""}>

// An allocation without the attribute gets none.
func.func @plain_alloca() {
  %0 = fir.alloca !fir.type<_QMmTt{p:!fir.boxproc<() -> ()>,v:!fir.array<4xf32>}> {bindc_name = "y", uniq_name = "_QFsEy"}
  fir.call @use_t(%0) : (!fir.ref<!fir.type<_QMmTt{p:!fir.boxproc<() -> ()>,v:!fir.array<4xf32>}>>) -> ()
  return
}
// CHECK-LABEL: func.func @plain_alloca(
// CHECK: fir.alloca !fir.type<_QMmTtUnboxProc{p:() -> (),v:!fir.array<4xf32>}> <{bindc_name = "y", uniq_name = "_QFsEy"}>

func.func private @use_t(!fir.ref<!fir.type<_QMmTt{p:!fir.boxproc<() -> ()>,v:!fir.array<4xf32>}>>)
