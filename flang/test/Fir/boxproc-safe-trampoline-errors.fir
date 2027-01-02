// RUN: fir-opt --split-input-file --boxed-procedure="use-safe-trampoline=true" --verify-diagnostics %s
// RUN: not fir-opt --split-input-file --boxed-procedure="use-safe-trampoline=true" %s 2>&1 | FileCheck %s

// CHECK: error: fir.emboxproc with host link requires an enclosing func.func for safe trampolines

// fir.emboxproc with a host link outside any func.func (e.g. in a fir.global)
// must emit a diagnostic and exit status is not 0
module {
  fir.global @tup : tuple<!fir.ref<i32>> {
    %0 = fir.undefined tuple<!fir.ref<i32>>
    fir.has_value %0 : tuple<!fir.ref<i32>>
  }
  fir.global @p : !fir.boxproc<() -> ()> {
    %h = fir.address_of(@tup) : !fir.ref<tuple<!fir.ref<i32>>>
    %f = fir.address_of(@inner) : (!fir.ref<tuple<!fir.ref<i32>>>) -> ()
    // expected-error @below {{fir.emboxproc with host link requires an enclosing func.func for safe trampolines}}
    %p = fir.emboxproc %f, %h : ((!fir.ref<tuple<!fir.ref<i32>>>) -> (), !fir.ref<tuple<!fir.ref<i32>>>) -> !fir.boxproc<() -> ()>
    fir.has_value %p : !fir.boxproc<() -> ()>
  }
  func.func private @inner(!fir.ref<tuple<!fir.ref<i32>>>)
}

// -----

// A func.func nested inside a gpu.module must only be visited once by
// processFunction, not a second time by processModuleLevelOps (which would
// emit the error twice).
module attributes {gpu.container_module} {
  gpu.module @device {
    func.func @host() {
      cf.br ^late
    ^late:
      %t = fir.alloca tuple<!fir.ref<i32>>
      %f = fir.address_of(@inner) : (!fir.ref<tuple<!fir.ref<i32>>>) -> ()
      // expected-error @below {{host link value is not defined in the entry block of the host function; cannot hoist TrampolineInit safely}}
      %p = fir.emboxproc %f, %t : ((!fir.ref<tuple<!fir.ref<i32>>>) -> (), !fir.ref<tuple<!fir.ref<i32>>>) -> !fir.boxproc<() -> ()>
      return
    }
    func.func private @inner(!fir.ref<tuple<!fir.ref<i32>>>)
  }
}
