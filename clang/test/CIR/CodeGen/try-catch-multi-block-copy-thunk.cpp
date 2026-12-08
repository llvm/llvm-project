// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: cir-opt -cir-hoist-allocas -cir-flatten-cfg %t.cir -o %t.flat.cir
// RUN: FileCheck --input-file=%t.flat.cir %s -check-prefix=CIR-FLAT
// RUN: cir-opt -cir-hoist-allocas -cir-flatten-cfg -cir-eh-abi-lowering %t.cir -o %t.eh.cir
// RUN: FileCheck --input-file=%t.eh.cir %s -check-prefix=CIR-AFTER-EHABI
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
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

// All catch-copy thunks are inlined and removed by EHABI lowering.
// CIR-AFTER-EHABI-NOT: @__clang_cir_catch_copy_
// LLVM-NOT: @__clang_cir_catch_copy_
