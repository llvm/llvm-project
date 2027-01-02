// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: cir-opt -cir-hoist-allocas -cir-flatten-cfg %t.cir -o %t.flat.cir
// RUN: FileCheck --input-file=%t.flat.cir %s -check-prefix=CIR-FLAT
// RUN: cir-opt -cir-hoist-allocas -cir-flatten-cfg -cir-eh-abi-lowering %t.cir -o %t.eh.cir
// RUN: FileCheck --input-file=%t.eh.cir %s -check-prefix=CIR-AFTER-EHABI --implicit-check-not=@__clang_cir_catch_copy_
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM --implicit-check-not=@__clang_cir_catch_copy_
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

void mayThrow();
bool cond();
int f1();
int f2();

//===----------------------------------------------------------------------===//
// Case 1: Copy constructor with a default-argument temporary that has a
// non-trivial destructor (produces a cleanup scope inside the thunk).
//===----------------------------------------------------------------------===//

struct Tmp {
  Tmp();
  ~Tmp();
};

struct E {
  E();
  E(const E &, const Tmp & = Tmp());
  ~E();
};

void test_cleanup_thunk() {
  try {
    mayThrow();
  } catch (E e) {
  }
}

// CIR-LABEL: cir.func {{.*}} @_Z18test_cleanup_thunkv()
// CIR:         %[[E:.*]] = cir.alloca "e" align(1) : !cir.ptr<!rec_E>
// CIR:         cir.try {
// CIR:           cir.call @_Z8mayThrowv() : () -> ()
// CIR:         } catch [type #cir.global_view<@_ZTI1E> : !cir.ptr<!u8i>] (%[[EH_TOK:.*]]: !cir.eh_token {{.*}}) {
// CIR:           cir.construct_catch_param non_trivial_copy %[[EH_TOK]] to %[[E]] using @__clang_cir_catch_copy__ZTS1E : !cir.ptr<!rec_E>
// CIR:           %[[CATCH_TOK:.*]], %[[EXN_PTR:.*]] = cir.begin_catch %[[EH_TOK]] : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!void>)
// CIR:           cir.cleanup.scope {
// CIR:             cir.init_catch_param non_trivial_copy %[[EXN_PTR]] to %[[E]] : !cir.ptr<!void>, !cir.ptr<!rec_E>
// CIR:             cir.cleanup.scope {
// CIR:               cir.yield
// CIR:             } cleanup all {
// CIR:               cir.call @_ZN1ED1Ev(%[[E]]) nothrow
// CIR:               cir.yield
// CIR:             }
// CIR:             cir.yield
// CIR:           } cleanup all {
// CIR:             cir.end_catch %[[CATCH_TOK]] : !cir.catch_token
// CIR:             cir.yield
// CIR:           }
// CIR:         } unwind (%[[UNW_TOK:.*]]: !cir.eh_token {{.*}}) {
// CIR:           cir.resume %[[UNW_TOK]] : !cir.eh_token
// CIR:         }
// CIR:         cir.return

// CIR-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS1E(
// CIR-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR:         %[[TMP:.*]] = cir.alloca "ref.tmp0" align(1) : !cir.ptr<!rec_Tmp>
// CIR:         cir.call @_ZN3TmpC1Ev(%[[TMP]])
// CIR:         cir.cleanup.scope {
// CIR:           cir.call @_ZN1EC1ERKS_RK3Tmp({{.*}}, {{.*}}, %[[TMP]])
// CIR:           cir.yield
// CIR:         } cleanup normal {
// CIR:           cir.call @_ZN3TmpD1Ev(%[[TMP]]) nothrow
// CIR:           cir.yield
// CIR:         }
// CIR:         cir.return

// CIR-FLAT-LABEL: cir.func {{.*}} @_Z18test_cleanup_thunkv()
// CIR-FLAT:         %[[E:.*]] = cir.alloca "e" align(1) : !cir.ptr<!rec_E>
// CIR-FLAT:         cir.try_call @_Z8mayThrowv()
// CIR-FLAT:         cir.eh.initiate : !cir.eh_token
// CIR-FLAT:         cir.eh.dispatch %{{.*}} : !cir.eh_token [
// CIR-FLAT:           catch(#cir.global_view<@_ZTI1E> : !cir.ptr<!u8i>) : ^[[CATCH:bb[0-9]+]],
// CIR-FLAT:           unwind : ^[[RESUME:bb[0-9]+]]
// CIR-FLAT:         ]
// CIR-FLAT:       ^[[CATCH]](%[[EH_TOK:.*]]: !cir.eh_token):
// CIR-FLAT:         cir.construct_catch_param non_trivial_copy %[[EH_TOK]] to %[[E]] using @__clang_cir_catch_copy__ZTS1E : !cir.ptr<!rec_E>
// CIR-FLAT:         %[[CATCH_TOK:.*]], %[[EXN_PTR:.*]] = cir.begin_catch %[[EH_TOK]] : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!void>)
// CIR-FLAT:         cir.init_catch_param non_trivial_copy %[[EXN_PTR]] to %[[E]] : !cir.ptr<!void>, !cir.ptr<!rec_E>
// CIR-FLAT:         cir.call @_ZN1ED1Ev(%[[E]]) nothrow
// CIR-FLAT:         cir.end_catch %[[CATCH_TOK]] : !cir.catch_token
// CIR-FLAT:       ^[[RESUME]](%[[UNW_TOK:.*]]: !cir.eh_token):
// CIR-FLAT:         cir.resume %[[UNW_TOK]] : !cir.eh_token

// CIR-FLAT-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS1E(
// CIR-FLAT-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR-FLAT:         %[[TMP:.*]] = cir.alloca "ref.tmp0" align(1) : !cir.ptr<!rec_Tmp>
// CIR-FLAT:         cir.call @_ZN3TmpC1Ev(%[[TMP]])
// CIR-FLAT:         cir.call @_ZN1EC1ERKS_RK3Tmp(%{{.*}}, %{{.*}}, %[[TMP]])
// CIR-FLAT:         cir.call @_ZN3TmpD1Ev(%[[TMP]]) nothrow
// CIR-FLAT-NOT:     cir.eh.initiate
// CIR-FLAT:         cir.return

// CIR-AFTER-EHABI-LABEL: cir.func {{.*}} @_Z18test_cleanup_thunkv()
// CIR-AFTER-EHABI-NEXT:    %[[E:.*]] = cir.alloca "e" align(1) : !cir.ptr<!rec_E>
// CIR-AFTER-EHABI-NEXT:    %[[TMP:.*]] = cir.alloca "ref.tmp0" align(1) : !cir.ptr<!rec_Tmp>
// CIR-AFTER-EHABI:         cir.call @__cxa_get_exception_ptr
// CIR-AFTER-EHABI:         cir.try_call @_ZN3TmpC1Ev(%[[TMP]]) ^{{bb[0-9]+}}, ^[[TERM:bb[0-9]+]]
// CIR-AFTER-EHABI:         cir.try_call @_ZN1EC1ERKS_RK3Tmp(%[[E]], %{{.*}}, %[[TMP]]) ^{{bb[0-9]+}}, ^[[TERM]]
// CIR-AFTER-EHABI:         cir.call @_ZN3TmpD1Ev(%[[TMP]]) nothrow
// CIR-AFTER-EHABI:         cir.call @__cxa_begin_catch
// CIR-AFTER-EHABI:         cir.call @_ZN1ED1Ev(%[[E]]) nothrow
// CIR-AFTER-EHABI:         cir.call @__cxa_end_catch()
// CIR-AFTER-EHABI:       ^[[TERM]]:
// CIR-AFTER-EHABI:         cir.eh.inflight_exception catch_all
// CIR-AFTER-EHABI:         cir.call @__clang_call_terminate(%{{.*}}) nothrow {noreturn}
// CIR-AFTER-EHABI:         cir.unreachable

// LLVM-LABEL:    define dso_local void @_Z18test_cleanup_thunkv() #{{[0-9]+}} personality ptr @__gxx_personality_v0
// LLVM:            %[[E:.*]] = alloca %struct.E, align 1
// LLVM:            %[[TMP:.*]] = alloca %struct.Tmp, align 1
// LLVM:            call ptr @__cxa_get_exception_ptr(
// LLVM:            invoke void @_ZN3TmpC1Ev(ptr {{.*}} %[[TMP]])
// LLVM:                    to label %{{.*}} unwind label %[[TERM:.*]]
// LLVM:            invoke void @_ZN1EC1ERKS_RK3Tmp(ptr {{.*}} %[[E]], ptr {{.*}}, ptr {{.*}} %[[TMP]])
// LLVM:                    to label %{{.*}} unwind label %[[TERM]]
// LLVM:            call void @_ZN3TmpD1Ev(ptr {{.*}} %[[TMP]])
// LLVM:            call ptr @__cxa_begin_catch(
// LLVM:            call void @_ZN1ED1Ev(ptr {{.*}} %[[E]])
// LLVM:            call void @__cxa_end_catch()
// LLVM:          [[TERM]]:
// LLVM:            landingpad { ptr, i32 }
// LLVM:                    catch ptr null
// LLVM:            call void @__clang_call_terminate(
// LLVM:            unreachable

// Second caller reusing the same multi-block thunk (the thunk precedes this
// function in the module).
void test_cleanup_thunk_reuse() {
  try {
    mayThrow();
  } catch (E e) {
  }
}

// CIR-LABEL: cir.func {{.*}} @_Z24test_cleanup_thunk_reusev()
// CIR:         cir.construct_catch_param non_trivial_copy %{{.*}} to %{{.*}} using @__clang_cir_catch_copy__ZTS1E : !cir.ptr<!rec_E>
// CIR:         cir.begin_catch
// CIR:         cir.init_catch_param non_trivial_copy
// CIR:         cir.call @_ZN1ED1Ev
// CIR:         cir.end_catch

// CIR-FLAT-LABEL: cir.func {{.*}} @_Z24test_cleanup_thunk_reusev()
// CIR-FLAT:         cir.construct_catch_param non_trivial_copy %{{.*}} to %{{.*}} using @__clang_cir_catch_copy__ZTS1E : !cir.ptr<!rec_E>
// CIR-FLAT:         cir.begin_catch
// CIR-FLAT:         cir.init_catch_param non_trivial_copy
// CIR-FLAT:         cir.call @_ZN1ED1Ev
// CIR-FLAT:         cir.end_catch

// CIR-AFTER-EHABI-LABEL: cir.func {{.*}} @_Z24test_cleanup_thunk_reusev()
// CIR-AFTER-EHABI-NEXT:    %[[E:.*]] = cir.alloca "e" align(1) : !cir.ptr<!rec_E>
// CIR-AFTER-EHABI-NEXT:    %[[TMP:.*]] = cir.alloca "ref.tmp0" align(1) : !cir.ptr<!rec_Tmp>
// CIR-AFTER-EHABI:         cir.call @__cxa_get_exception_ptr
// CIR-AFTER-EHABI:         cir.try_call @_ZN3TmpC1Ev(%[[TMP]]) ^{{bb[0-9]+}}, ^[[TERM:bb[0-9]+]]
// CIR-AFTER-EHABI:         cir.try_call @_ZN1EC1ERKS_RK3Tmp(%[[E]], %{{.*}}, %[[TMP]]) ^{{bb[0-9]+}}, ^[[TERM]]
// CIR-AFTER-EHABI:         cir.call @__cxa_begin_catch
// CIR-AFTER-EHABI:         cir.call @_ZN1ED1Ev(%[[E]]) nothrow
// CIR-AFTER-EHABI:         cir.call @__cxa_end_catch()
// CIR-AFTER-EHABI:       ^[[TERM]]:
// CIR-AFTER-EHABI:         cir.eh.inflight_exception catch_all
// CIR-AFTER-EHABI:         cir.call @__clang_call_terminate(

// LLVM-LABEL: define dso_local void @_Z24test_cleanup_thunk_reusev()
// LLVM:         %[[E:.*]] = alloca %struct.E, align 1
// LLVM:         %[[TMP:.*]] = alloca %struct.Tmp, align 1
// LLVM:         call ptr @__cxa_get_exception_ptr(
// LLVM:         invoke void @_ZN3TmpC1Ev(ptr {{.*}} %[[TMP]])
// LLVM:         invoke void @_ZN1EC1ERKS_RK3Tmp(ptr {{.*}} %[[E]], ptr {{.*}}, ptr {{.*}} %[[TMP]])
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         call void @_ZN1ED1Ev(ptr {{.*}} %[[E]])
// LLVM:         call void @__cxa_end_catch()

//===----------------------------------------------------------------------===//
// Case 2: Copy constructor with a ternary default argument (branching + block
// arguments inside the thunk).
//===----------------------------------------------------------------------===//

struct BranchE {
  BranchE();
  BranchE(const BranchE &, int = cond() ? f1() : f2());
  ~BranchE();
};

void test_branch_thunk() {
  try {
    mayThrow();
  } catch (BranchE e) {
  }
}

// CIR-LABEL: cir.func {{.*}} @_Z17test_branch_thunkv()
// CIR:         cir.construct_catch_param non_trivial_copy %{{.*}} to %{{.*}} using @__clang_cir_catch_copy__ZTS7BranchE : !cir.ptr<!rec_BranchE>
// CIR:         cir.begin_catch
// CIR:         cir.init_catch_param non_trivial_copy
// CIR:         cir.call @_ZN7BranchED1Ev
// CIR:         cir.end_catch

// CIR-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS7BranchE(
// CIR-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR:         %[[COND:.*]] = cir.call @_Z4condv()
// CIR:         %[[VAL:.*]] = cir.ternary(%[[COND]], true {
// CIR:           %[[F1:.*]] = cir.call @_Z2f1v()
// CIR:           cir.yield %[[F1]] : !s32i
// CIR:         }, false {
// CIR:           %[[F2:.*]] = cir.call @_Z2f2v()
// CIR:           cir.yield %[[F2]] : !s32i
// CIR:         }) : (!cir.bool) -> !s32i
// CIR:         cir.call @_ZN7BranchEC1ERKS_i(%{{.*}}, %{{.*}}, %[[VAL]])
// CIR:         cir.return

// CIR-FLAT-LABEL: cir.func {{.*}} @_Z17test_branch_thunkv()
// CIR-FLAT:         cir.construct_catch_param non_trivial_copy %{{.*}} to %{{.*}} using @__clang_cir_catch_copy__ZTS7BranchE : !cir.ptr<!rec_BranchE>
// CIR-FLAT:         cir.begin_catch
// CIR-FLAT:         cir.init_catch_param non_trivial_copy
// CIR-FLAT:         cir.call @_ZN7BranchED1Ev
// CIR-FLAT:         cir.end_catch

// CIR-FLAT-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS7BranchE(
// CIR-FLAT-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR-FLAT:         %[[COND:.*]] = cir.call @_Z4condv()
// CIR-FLAT:         cir.brcond %[[COND]] ^[[TRUE:bb[0-9]+]], ^[[FALSE:bb[0-9]+]]
// CIR-FLAT:       ^[[TRUE]]:
// CIR-FLAT:         %[[F1:.*]] = cir.call @_Z2f1v()
// CIR-FLAT:         cir.br ^[[MERGE:bb[0-9]+]](%[[F1]] : !s32i)
// CIR-FLAT:       ^[[FALSE]]:
// CIR-FLAT:         %[[F2:.*]] = cir.call @_Z2f2v()
// CIR-FLAT:         cir.br ^[[MERGE]](%[[F2]] : !s32i)
// CIR-FLAT:       ^[[MERGE]](%[[VAL:.*]]: !s32i):
// CIR-FLAT:         cir.call @_ZN7BranchEC1ERKS_i(%{{.*}}, %{{.*}}, %[[VAL]])
// CIR-FLAT:         cir.return

// CIR-AFTER-EHABI-LABEL: cir.func {{.*}} @_Z17test_branch_thunkv()
// CIR-AFTER-EHABI:         cir.call @__cxa_get_exception_ptr
// CIR-AFTER-EHABI:         %[[COND:.*]] = cir.try_call @_Z4condv() ^{{bb[0-9]+}}, ^[[TERM:bb[0-9]+]]
// CIR-AFTER-EHABI:         cir.brcond %[[COND]] ^[[TRUE:bb[0-9]+]], ^[[FALSE:bb[0-9]+]]
// CIR-AFTER-EHABI:       ^[[TRUE]]:
// CIR-AFTER-EHABI:         %[[F1:.*]] = cir.try_call @_Z2f1v() ^{{bb[0-9]+}}, ^[[TERM]]
// CIR-AFTER-EHABI:         cir.br ^[[MERGE:bb[0-9]+]](%[[F1]] : !s32i)
// CIR-AFTER-EHABI:       ^[[FALSE]]:
// CIR-AFTER-EHABI:         %[[F2:.*]] = cir.try_call @_Z2f2v() ^{{bb[0-9]+}}, ^[[TERM]]
// CIR-AFTER-EHABI:         cir.br ^[[MERGE]](%[[F2]] : !s32i)
// CIR-AFTER-EHABI:       ^[[MERGE]](%[[VAL:.*]]: !s32i):
// CIR-AFTER-EHABI:         cir.try_call @_ZN7BranchEC1ERKS_i(%{{.*}}, %{{.*}}, %[[VAL]]) ^{{bb[0-9]+}}, ^[[TERM]]
// CIR-AFTER-EHABI:         cir.call @__cxa_begin_catch
// CIR-AFTER-EHABI:         cir.call @_ZN7BranchED1Ev
// CIR-AFTER-EHABI:         cir.call @__cxa_end_catch()
// CIR-AFTER-EHABI:       ^[[TERM]]:
// CIR-AFTER-EHABI:         cir.eh.inflight_exception catch_all
// CIR-AFTER-EHABI:         cir.call @__clang_call_terminate(
// CIR-AFTER-EHABI:         cir.unreachable

// LLVM-LABEL: define dso_local void @_Z17test_branch_thunkv()
// LLVM:         call ptr @__cxa_get_exception_ptr(
// LLVM:         %[[COND:.*]] = invoke noundef zeroext i1 @_Z4condv()
// LLVM:                 to label %{{.*}} unwind label %[[TERM:.*]]
// LLVM:         br i1 %[[COND]], label %{{.*}}, label %{{.*}}
// LLVM:         invoke noundef i32 @_Z2f1v()
// LLVM:                 to label %{{.*}} unwind label %[[TERM]]
// LLVM:         invoke noundef i32 @_Z2f2v()
// LLVM:                 to label %{{.*}} unwind label %[[TERM]]
// LLVM:         %[[VAL:.*]] = phi i32
// LLVM:         invoke void @_ZN7BranchEC1ERKS_i(ptr {{.*}}, ptr {{.*}}, i32 noundef %[[VAL]])
// LLVM:                 to label %{{.*}} unwind label %[[TERM]]
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         call void @_ZN7BranchED1Ev(
// LLVM:         call void @__cxa_end_catch()
// LLVM:       [[TERM]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr null
// LLVM:         call void @__clang_call_terminate(
// LLVM:         unreachable

//===----------------------------------------------------------------------===//
// Case 3: Copy constructor whose default argument throws directly.
//===----------------------------------------------------------------------===//

struct ThrowE {
  ThrowE();
  ThrowE(const ThrowE &, int = (throw 1, 0));
  ~ThrowE();
};

void test_throw_thunk() {
  try {
    mayThrow();
  } catch (ThrowE e) {
  }
}

// CIR-LABEL: cir.func {{.*}} @_Z16test_throw_thunkv()
// CIR:         cir.construct_catch_param non_trivial_copy %{{.*}} to %{{.*}} using @__clang_cir_catch_copy__ZTS6ThrowE : !cir.ptr<!rec_ThrowE>
// CIR:         cir.begin_catch
// CIR:         cir.init_catch_param non_trivial_copy
// CIR:         cir.call @_ZN6ThrowED1Ev
// CIR:         cir.end_catch

// CIR-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS6ThrowE(
// CIR-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR:         %[[EXN:.*]] = cir.alloc.exception 4 -> !cir.ptr<!s32i>
// CIR:         cir.throw %[[EXN]] : !cir.ptr<!s32i>, @_ZTIi
// CIR:         cir.unreachable
// CIR:       ^bb1:
// CIR:         cir.call @_ZN6ThrowEC1ERKS_i
// CIR:         cir.return

// CIR-FLAT-LABEL: cir.func {{.*}} @_Z16test_throw_thunkv()
// CIR-FLAT:         cir.construct_catch_param non_trivial_copy %{{.*}} to %{{.*}} using @__clang_cir_catch_copy__ZTS6ThrowE : !cir.ptr<!rec_ThrowE>
// CIR-FLAT:         cir.begin_catch
// CIR-FLAT:         cir.init_catch_param non_trivial_copy
// CIR-FLAT:         cir.call @_ZN6ThrowED1Ev
// CIR-FLAT:         cir.end_catch

// CIR-FLAT-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS6ThrowE(
// CIR-FLAT-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR-FLAT:         %[[EXN:.*]] = cir.alloc.exception 4 -> !cir.ptr<!s32i>
// CIR-FLAT:         cir.throw %[[EXN]] : !cir.ptr<!s32i>, @_ZTIi
// CIR-FLAT:         cir.unreachable
// CIR-FLAT:       ^bb1:
// CIR-FLAT:         cir.call @_ZN6ThrowEC1ERKS_i
// CIR-FLAT:         cir.return

// CIR-AFTER-EHABI-LABEL: cir.func {{.*}} @_Z16test_throw_thunkv()
// CIR-AFTER-EHABI:         cir.call @__cxa_get_exception_ptr
// CIR-AFTER-EHABI:         cir.alloc.exception 4
// CIR-AFTER-EHABI:         cir.try_call @__cxa_throw(%{{.*}}, %{{.*}}, %{{.*}}) ^{{bb[0-9]+}}, ^[[TERM:bb[0-9]+]]
// CIR-AFTER-EHABI:       ^[[TERM]]:
// CIR-AFTER-EHABI:         cir.eh.inflight_exception catch_all
// CIR-AFTER-EHABI:         cir.call @__clang_call_terminate(
// CIR-AFTER-EHABI:         cir.unreachable

// LLVM-LABEL: define dso_local void @_Z16test_throw_thunkv()
// LLVM:         call ptr @__cxa_get_exception_ptr(
// LLVM:         call ptr @__cxa_allocate_exception(i64 4)
// LLVM:         invoke void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)
// LLVM:                 to label %{{.*}} unwind label %[[TERM:.*]]
// LLVM:       [[TERM]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr null
// LLVM:         call void @__clang_call_terminate(
// LLVM:         unreachable

//===----------------------------------------------------------------------===//
// Case 4: Copy constructor whose default argument is an array new of a type
// with a non-trivial destructor. The array constructor loop runs in the
// terminate scope, so it has no partial-destruction cleanup.
//===----------------------------------------------------------------------===//

struct ArrayNewE {
  ArrayNewE();
  ArrayNewE(const ArrayNewE &, Tmp * = new Tmp[2]);
  ~ArrayNewE();
};

void test_array_new_thunk() {
  try {
    mayThrow();
  } catch (ArrayNewE e) {
  }
}

// CIR-LABEL: cir.func {{.*}} @_Z20test_array_new_thunkv()
// CIR:         cir.construct_catch_param non_trivial_copy %{{.*}} to %{{.*}} using @__clang_cir_catch_copy__ZTS9ArrayNewE : !cir.ptr<!rec_ArrayNewE>
// CIR:         cir.begin_catch
// CIR:         cir.init_catch_param non_trivial_copy
// CIR:         cir.call @_ZN9ArrayNewED1Ev
// CIR:         cir.end_catch

// CIR-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS9ArrayNewE(
// CIR-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR:         cir.call @_Znam(
// CIR-NOT:     cir.cleanup.scope
// CIR:         cir.do {
// CIR:           cir.call @_ZN3TmpC1Ev(
// CIR:         } while {
// CIR-NOT:     cir.cleanup.scope
// CIR:         cir.call @_ZN9ArrayNewEC1ERKS_P3Tmp(
// CIR:         cir.return

// CIR-FLAT-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS9ArrayNewE(
// CIR-FLAT-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR-FLAT:         cir.call @_Znam(
// CIR-FLAT:         cir.call @_ZN3TmpC1Ev(
// CIR-FLAT:         cir.call @_ZN9ArrayNewEC1ERKS_P3Tmp(
// CIR-FLAT-NOT:     cir.eh.initiate
// CIR-FLAT:         cir.return

// CIR-AFTER-EHABI-LABEL: cir.func {{.*}} @_Z20test_array_new_thunkv()
// CIR-AFTER-EHABI:         cir.call @__cxa_get_exception_ptr
// CIR-AFTER-EHABI:         cir.try_call @_Znam(%{{.*}}) ^{{bb[0-9]+}}, ^[[TERM:bb[0-9]+]]
// CIR-AFTER-EHABI:         cir.try_call @_ZN3TmpC1Ev(%{{.*}}) ^{{bb[0-9]+}}, ^[[TERM]]
// CIR-AFTER-EHABI:         cir.try_call @_ZN9ArrayNewEC1ERKS_P3Tmp(%{{.*}}, %{{.*}}, %{{.*}}) ^{{bb[0-9]+}}, ^[[TERM]]
// CIR-AFTER-EHABI:         cir.call @__cxa_begin_catch
// CIR-AFTER-EHABI:         cir.call @_ZN9ArrayNewED1Ev
// CIR-AFTER-EHABI:         cir.call @__cxa_end_catch()
// CIR-AFTER-EHABI:       ^[[TERM]]:
// CIR-AFTER-EHABI:         cir.eh.inflight_exception catch_all
// CIR-AFTER-EHABI:         cir.call @__clang_call_terminate(
// CIR-AFTER-EHABI:         cir.unreachable

// LLVM-LABEL: define dso_local void @_Z20test_array_new_thunkv()
// LLVM:         call ptr @__cxa_get_exception_ptr(
// LLVM:         invoke noalias noundef nonnull ptr @_Znam(i64 noundef 10)
// LLVM:                 to label %{{.*}} unwind label %[[TERM:.*]]
// LLVM:         invoke void @_ZN3TmpC1Ev(
// LLVM:                 to label %{{.*}} unwind label %[[TERM]]
// LLVM:         invoke void @_ZN9ArrayNewEC1ERKS_P3Tmp(
// LLVM:                 to label %{{.*}} unwind label %[[TERM]]
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         call void @_ZN9ArrayNewED1Ev(
// LLVM:         call void @__cxa_end_catch()
// LLVM:       [[TERM]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr null
// LLVM:         call void @__clang_call_terminate(
// LLVM:         unreachable

//===----------------------------------------------------------------------===//
// Case 5: Copy constructor whose default argument deletes an array of a type
// with a potentially-throwing destructor. The delete runs in the terminate
// scope, so operator delete[] is called only on the normal path and the
// destructor loop has no partial-destruction cleanup.
//===----------------------------------------------------------------------===//

struct ThrowingDtor {
  ThrowingDtor();
  ~ThrowingDtor() noexcept(false);
};
extern ThrowingDtor *gArr;

struct DeleteArrayE {
  DeleteArrayE();
  DeleteArrayE(const DeleteArrayE &, int = (delete[] gArr, 0));
  ~DeleteArrayE();
};

void test_delete_array_thunk() {
  try {
    mayThrow();
  } catch (DeleteArrayE e) {
  }
}

// CIR-LABEL: cir.func {{.*}} @_Z23test_delete_array_thunkv()
// CIR:         cir.construct_catch_param non_trivial_copy %{{.*}} to %{{.*}} using @__clang_cir_catch_copy__ZTS12DeleteArrayE : !cir.ptr<!rec_DeleteArrayE>
// CIR:         cir.begin_catch
// CIR:         cir.init_catch_param non_trivial_copy
// CIR:         cir.call @_ZN12DeleteArrayED1Ev
// CIR:         cir.end_catch

// CIR-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS12DeleteArrayE(
// CIR-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR:         cir.cleanup.scope {
// CIR:           cir.do {
// CIR:             cir.call @_ZN12ThrowingDtorD1Ev(%{{.*}}) : (!cir.ptr<!rec_ThrowingDtor>) -> ()
// CIR:           } while {
// CIR:         } cleanup normal {
// CIR:           cir.call @_ZdaPvm(
// CIR:         cir.call @_ZN12DeleteArrayEC1ERKS_i(
// CIR:         cir.return

// CIR-FLAT-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS12DeleteArrayE(
// CIR-FLAT-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR-FLAT:         cir.call @_ZN12ThrowingDtorD1Ev(
// CIR-FLAT:         cir.call @_ZdaPvm(
// CIR-FLAT:         cir.call @_ZN12DeleteArrayEC1ERKS_i(
// CIR-FLAT-NOT:     cir.eh.initiate
// CIR-FLAT:         cir.return

// CIR-AFTER-EHABI-LABEL: cir.func {{.*}} @_Z23test_delete_array_thunkv()
// CIR-AFTER-EHABI:         cir.call @__cxa_get_exception_ptr
// CIR-AFTER-EHABI:         cir.try_call @_ZN12ThrowingDtorD1Ev(%{{.*}}) ^{{bb[0-9]+}}, ^[[TERM:bb[0-9]+]]
// CIR-AFTER-EHABI:         cir.call @_ZdaPvm(%{{.*}}, %{{.*}}) nothrow
// CIR-AFTER-EHABI:         cir.try_call @_ZN12DeleteArrayEC1ERKS_i(%{{.*}}, %{{.*}}, %{{.*}}) ^{{bb[0-9]+}}, ^[[TERM]]
// CIR-AFTER-EHABI:         cir.call @__cxa_begin_catch
// CIR-AFTER-EHABI:         cir.call @_ZN12DeleteArrayED1Ev
// CIR-AFTER-EHABI:         cir.call @__cxa_end_catch()
// CIR-AFTER-EHABI:       ^[[TERM]]:
// CIR-AFTER-EHABI:         cir.eh.inflight_exception catch_all
// CIR-AFTER-EHABI:         cir.call @__clang_call_terminate(
// CIR-AFTER-EHABI:         cir.unreachable

// LLVM-LABEL: define dso_local void @_Z23test_delete_array_thunkv()
// LLVM:         call ptr @__cxa_get_exception_ptr(
// LLVM:         invoke void @_ZN12ThrowingDtorD1Ev(
// LLVM:                 to label %{{.*}} unwind label %[[TERM:.*]]
// LLVM:         call void @_ZdaPvm(
// LLVM:         invoke void @_ZN12DeleteArrayEC1ERKS_i(
// LLVM:                 to label %{{.*}} unwind label %[[TERM]]
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         call void @_ZN12DeleteArrayED1Ev(
// LLVM:         call void @__cxa_end_catch()
// LLVM:       [[TERM]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr null
// LLVM:         call void @__clang_call_terminate(
// LLVM:         unreachable
