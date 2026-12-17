// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions \
// RUN:   -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions \
// RUN:   -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions \
// RUN:   -fexceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

void mayThrow();

// A computed goto inside a try block with no active cleanup is allowed.
int gotoInTry(int x) {
  try {
    void *p = &&done;
    if (x)
      goto *p;
    mayThrow();
  done:
    return 0;
  } catch (...) {
  }
  return 1;
}

// CIR-LABEL: cir.func {{.*}} @_Z9gotoInTryi
// CIR:         cir.try {
// CIR:           cir.block_address <@_Z9gotoInTryi, "done"> : !cir.ptr<!void>
// CIR:           cir.if %{{.*}} {
// CIR:             %[[T:.*]] = cir.load align(8)
// CIR:             cir.store %[[T]], %{{.*}} : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
// CIR:           }
// CIR:           cir.call @_Z8mayThrowv()
// CIR:           cir.label "done"
// CIR:           cir.indirect_br %{{.*}} : !cir.ptr<!void>, [
// CIR:         } catch all

// LLVM-LABEL: define dso_local noundef i32 @_Z9gotoInTryi
// LLVM:         store ptr blockaddress(@_Z9gotoInTryi, %[[DONE:.*]]), ptr
// LLVM:         invoke void @_Z8mayThrowv()
// The indirect branch sits in the try region with its label in CIR, but at the
// end of the function in classic codegen.
// LLVM-DAG:     landingpad { ptr, i32 }
// LLVM-DAG:     catch ptr null
// LLVM-DAG:     indirectbr ptr %{{.*}}, [label %[[DONE]]]

// Same inside a noexcept function, where both a terminate scope and a catch
// scope are on the EH stack without any active cleanup.
int gotoInTryNoexcept(int x) noexcept {
  try {
    void *p = &&done;
    if (x)
      goto *p;
    mayThrow();
  done:
    return 0;
  } catch (...) {
  }
  return 1;
}

// CIR-LABEL: cir.func {{.*}} @_Z17gotoInTryNoexcepti
// CIR:         cir.try {
// CIR:           cir.try {
// CIR:             cir.block_address <@_Z17gotoInTryNoexcepti, "done">
// CIR:             cir.if %{{.*}} {
// CIR:               %[[T:.*]] = cir.load align(8)
// CIR:               cir.store %[[T]], %{{.*}} : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
// CIR:             }
// CIR:             cir.call @_Z8mayThrowv()
// CIR:             cir.label "done"
// CIR:             cir.indirect_br %{{.*}} : !cir.ptr<!void>, [
// CIR:           } catch all
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         }

// LLVM-LABEL: define dso_local noundef i32 @_Z17gotoInTryNoexcepti
// LLVM:         store ptr blockaddress(@_Z17gotoInTryNoexcepti, %[[DONE:.*]]),
// LLVM:         invoke void @_Z8mayThrowv()
// LLVM-DAG:     landingpad { ptr, i32 }
// LLVM-DAG:     catch ptr null
// LLVM-DAG:     indirectbr ptr %{{.*}}, [label %[[DONE]]]
