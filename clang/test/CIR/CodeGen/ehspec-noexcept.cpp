// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu \
// RUN:   -fcxx-exceptions -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu \
// RUN:   -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVMCIR --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu \
// RUN:   -fcxx-exceptions -fexceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM,OGCG --input-file=%t.ll %s

void external();
void inner();
void harmless() noexcept;

void target() noexcept {
  external();
}

// A function that cannot throw is wrapped in a try whose only handler
// terminates the program. The handler catches everything, so there is no
// permitted type list to check.
// CIR-LABEL: cir.func{{.*}} @_Z6targetv()
// CIR:         cir.try {
// CIR:           cir.call @_Z8externalv() : () -> ()
// CIR:           cir.yield
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         }
// CIR:         cir.return

// LLVM-LABEL: define{{.*}} void @_Z6targetv()
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         invoke void @_Z8externalv()
// LLVM-NEXT:            to label %[[CONT:[^ ,]+]] unwind label %[[LPAD:[^ ,]+]]
// LLVM:       {{^}}[[CONT]]:
// LLVM:       {{^}}[[LPAD]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
//      The catch-all clause accepts every exception, so there is no selector
//      comparison and no resume path.
// LLVM-NEXT:            catch ptr null
// LLVM-NOT:     icmp
// LLVM-NOT:     resume
// LLVM:         call void @__clang_call_terminate(ptr %{{.*}})
// LLVM-NEXT:    unreachable
// LLVM-NOT:     resume

// In C++17, 'throw()' is a terminate scope rather than an empty dynamic
// exception specification.
void target2() throw() {
  external();
}

// CIR-LABEL: cir.func{{.*}} @_Z7target2v()
// CIR:         cir.try {
// CIR:           cir.call @_Z8externalv() : () -> ()
// CIR:           cir.yield
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR-NOT:     cir.eh.unexpected

// LLVM-LABEL: define{{.*}} void @_Z7target2v()
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         invoke void @_Z8externalv()
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[LPAD:[^ ,]+]]
// LLVM:       {{^}}[[LPAD]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVM-NOT:     __cxa_call_unexpected
// LLVM:         call void @__clang_call_terminate(ptr %{{.*}})
// LLVM-NEXT:    unreachable

void permissive() noexcept {
  harmless();
}

// The wrapper try is emitted for every function that cannot throw, but when
// nothing in the body can throw there is no unwind edge for it to catch.
// CIR-LABEL: cir.func{{.*}} @_Z10permissivev()
// CIR-SAME: personality(@__gxx_personality_v0)
// CIR:         cir.try {
// CIR:           cir.call @_Z8harmlessv() nothrow : () -> ()
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token

// LLVM-LABEL: define{{.*}} void @_Z10permissivev()
// LLVM-NOT:     personality
// LLVM:         call void @_Z8harmlessv()
// LLVM-NOT:     landingpad
// LLVM-NOT:     __clang_call_terminate
// LLVM:         ret void

void tailToNothrow() noexcept {
  [[clang::musttail]] return harmless();
}

// A musttail call replaces this function's frame, and with it the terminate
// handler, which is why the callee has to be non-throwing. A throwing callee
// is diagnosed, in attr-musttail-noexcept-mismatch.cpp.
// CIR-LABEL: cir.func{{.*}} @_Z13tailToNothrowv()
// CIR:         cir.try {
// CIR:           cir.call @_Z8harmlessv() musttail nothrow : () -> ()
// CIR-NEXT:      cir.return

// LLVM-LABEL: define{{.*}} void @_Z13tailToNothrowv()
// LLVM:         musttail call void @_Z8harmlessv()
// LLVM-NEXT:    ret void
// LLVM-NOT:     landingpad
// LLVM-NOT:     __clang_call_terminate

void outer() noexcept {
  try {
    inner();
  } catch (int) {
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z5outerv()
// CIR:         cir.try {
// CIR:           cir.scope {
// CIR:             cir.try {
// CIR:               cir.call @_Z5innerv() : () -> ()
// CIR:               cir.yield
// CIR:             } catch [type #cir.global_view<@_ZTIi> : !cir.ptr<!u8i>]
// CIR:             } unwind
// CIR:           }
// CIR:           cir.yield
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token

// LLVM-LABEL: define{{.*}} void @_Z5outerv()
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         invoke void @_Z5innerv()
// LLVM-NEXT:            to label %[[CONT:[^ ,]+]] unwind label %[[LPAD:[^ ,]+]]

// The normal path continues to the join that follows the try statement.
// LLVM:       {{^}}[[CONT]]:
// LLVM-NEXT:    br label %[[TRY_CONT:[^ ,]+]]

// The inner catch and the enclosing terminate scope share a single landing
// pad, whose clauses are the catch clause followed by the catch-all.
// LLVM:       {{^}}[[LPAD]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr @_ZTIi
// LLVM-NEXT:            catch ptr null

// The catch clause is tested first; an exception of any other type terminates.
// LLVM:         %[[TID:.*]] = call i32 @llvm.eh.typeid.for.p0(ptr @_ZTIi)
// LLVM:         %[[MATCHES:.*]] = icmp eq i32 %{{.*}}, %[[TID]]
// LLVM-NEXT:    br i1 %[[MATCHES]], label %[[CATCH:[^ ,]+]], label %[[NOMATCH:[^ ,]+]]

// LLVM:       {{^}}[[CATCH]]:
// LLVM:         call ptr @__cxa_begin_catch(ptr %{{.*}})
// LLVM:         call void @__cxa_end_catch()

//      A caught int leaves the function normally, through the same join the
//      normal path uses. It is neither rethrown, which `outer` has no resume
//      path for, nor routed to the terminate handler.
// LLVM-NOT:     resume
// LLVM-NOT:     __clang_call_terminate
// LLVM:         br label %[[TRY_CONT]]

// The pipelines lay the join and the terminate handler out in opposite orders,
// and the CIR pipeline reaches the terminate handler through a chain of
// forwarding blocks, so these checks follow the branches.

// An exception of any other type is on its way to the terminate handler.
// LLVMCIR:    {{^}}[[NOMATCH]]:
// LLVMCIR:      br label %[[TERM_CHAIN:[^ ,]+]]
// LLVMCIR:    {{^}}[[TERM_CHAIN]]:
// LLVMCIR:      br label %[[TERM:[^ ,]+]]
// LLVMCIR:    {{^}}[[TERM]]:
// LLVMCIR:      call void @__clang_call_terminate(ptr %{{.*}})
// LLVMCIR-NEXT: unreachable

// The join returns.
// LLVM:    {{^}}[[TRY_CONT]]:
// LLVM-NEXT: ret void

// OGCG:       {{^}}[[NOMATCH]]:
// OGCG:         call void @__clang_call_terminate(ptr %{{.*}})
// OGCG-NEXT:    unreachable

// LLVM-NOT:     resume

struct S {
  S();
  ~S();
  bool ok();
  explicit operator bool() const;
};

struct NewObj {
  NewObj();
};

bool cond();
S make();

// Per C++ [except.terminate], cleanups directly inside a terminate scope
// omit EH cleanups and unwind straight to __clang_call_terminate.
void localCleanup() noexcept {
  S s;
  external();
}

// CIR-LABEL: cir.func{{.*}} @_Z12localCleanupv()
// CIR:         %[[S:.*]] = cir.alloca "s" align(1) init : !cir.ptr<!rec_S>
// CIR:         cir.try {
// CIR:           cir.call @_ZN1SC1Ev(%[[S]])
// CIR:           cir.cleanup.scope {
// CIR:             cir.call @_Z8externalv()
// CIR:             cir.yield
// CIR:           } cleanup normal {
// CIR:             cir.call @_ZN1SD1Ev(%[[S]]) nothrow
// CIR:             cir.yield
// CIR:           }
// CIR:           cir.yield
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         }

// LLVM-LABEL: define{{.*}} void @_Z12localCleanupv()
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         %[[S:.*]] = alloca %struct.S, align 1
// LLVM:         invoke void @_ZN1SC1Ev(ptr {{.*}} %[[S]])
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM:[^ ,]+]]
// LLVM:         invoke void @_Z8externalv()
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM:         call void @_ZN1SD1Ev(ptr {{.*}} %[[S]])
// LLVM:       {{^}}[[TERM]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVM-NOT:     @_ZN1SD1Ev
// LLVM:         call void @__clang_call_terminate(ptr %{{.*}})
// LLVM-NEXT:    unreachable

// A nested try block temporarily leaves the terminate scope, so cleanups
// inside the try body retain their EH cleanup while cleanups outside the try
// and inside the catch handler omit EH cleanups.
void tryWithLocals() noexcept {
  S outer;
  try {
    S inner;
    external();
  } catch (int) {
    S in_catch;
    external();
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z13tryWithLocalsv()
// CIR:         %[[OUTER:.*]] = cir.alloca "outer" align(1) init : !cir.ptr<!rec_S>
// CIR:         cir.try {
// CIR:           cir.call @_ZN1SC1Ev(%[[OUTER]])
// CIR:           cir.cleanup.scope {
// CIR:             cir.scope {
// CIR:               %[[INNER:.*]] = cir.alloca "inner" align(1) init : !cir.ptr<!rec_S>
// CIR:               %[[IN_CATCH:.*]] = cir.alloca "in_catch" align(1) init : !cir.ptr<!rec_S>
// CIR:               cir.try {
// CIR:                 cir.call @_ZN1SC1Ev(%[[INNER]])
// CIR:                 cir.cleanup.scope {
// CIR:                   cir.call @_Z8externalv()
// CIR:                   cir.yield
// CIR:                 } cleanup all {
// CIR:                   cir.call @_ZN1SD1Ev(%[[INNER]]) nothrow
// CIR:                   cir.yield
// CIR:                 }
// CIR:                 cir.yield
// CIR:               } catch [type #cir.global_view<@_ZTIi> : !cir.ptr<!u8i>]
// CIR:                 cir.begin_catch
// CIR:                 cir.cleanup.scope {
// CIR:                   cir.init_catch_param scalar
// CIR:                   cir.call @_ZN1SC1Ev(%[[IN_CATCH]])
// CIR:                   cir.cleanup.scope {
// CIR:                     cir.call @_Z8externalv()
// CIR:                     cir.yield
// CIR:                   } cleanup normal {
// CIR:                     cir.call @_ZN1SD1Ev(%[[IN_CATCH]]) nothrow
// CIR:                     cir.yield
// CIR:                   }
// CIR:                   cir.yield
// CIR:                 } cleanup normal {
// CIR:                   cir.end_catch
// CIR:                   cir.yield
// CIR:                 }
// CIR:               } unwind
// CIR:             }
// CIR:             cir.yield
// CIR:           } cleanup normal {
// CIR:             cir.call @_ZN1SD1Ev(%[[OUTER]]) nothrow
// CIR:             cir.yield
// CIR:           }
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         }

// LLVM-LABEL: define{{.*}} void @_Z13tryWithLocalsv()
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         %[[OUTER:.*]] = alloca %struct.S, align 1
// LLVM:         %[[INNER:.*]] = alloca %struct.S, align 1
// LLVM:         %[[IN_CATCH:.*]] = alloca %struct.S, align 1
// LLVM:         invoke void @_ZN1SC1Ev(ptr {{.*}} %[[OUTER]])
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM:[^ ,]+]]
// LLVM:         invoke void @_ZN1SC1Ev(ptr {{.*}} %[[INNER]])
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[INNER_LPAD:[^ ,]+]]
// LLVM:         invoke void @_Z8externalv()
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[INNER_CLEANUP:[^ ,]+]]
// LLVM:         call void @_ZN1SD1Ev(ptr {{.*}} %[[INNER]])
// LLVM:       {{^}}[[INNER_CLEANUP]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr @_ZTIi
// LLVM-NEXT:            catch ptr null
// LLVM:         call void @_ZN1SD1Ev(ptr {{.*}} %[[INNER]])
// LLVM:         call i32 @llvm.eh.typeid.for.p0(ptr @_ZTIi)
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         invoke void @_ZN1SC1Ev(ptr {{.*}} %[[IN_CATCH]])
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM:         invoke void @_Z8externalv()
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM:         call void @_ZN1SD1Ev(ptr {{.*}} %[[IN_CATCH]])
// LLVM:         call void @__cxa_end_catch()
// LLVM:         call void @_ZN1SD1Ev(ptr {{.*}} %[[OUTER]])
// LLVM:       {{^}}[[TERM]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVM-NOT:     @_ZN1SD1Ev
// LLVM-NOT:     @__cxa_end_catch
// LLVM:         call void @__clang_call_terminate(ptr %{{.*}})
// LLVM-NEXT:    unreachable

// An EH-only cleanup (operator delete on a throwing new-expression) is omitted
// completely inside a terminate scope.
NewObj *newInNoexcept() noexcept {
  return new NewObj();
}

// CIR-LABEL: cir.func{{.*}} @_Z13newInNoexceptv()
// CIR:         cir.try {
// CIR-NOT:       cir.cleanup.scope
// CIR:           cir.call @_Znwm(
// CIR-NOT:       cir.cleanup.scope
// CIR:           cir.call @_ZN6NewObjC1Ev(
// CIR-NOT:       @_ZdlPv
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         }

// LLVM-LABEL: define{{.*}} ptr @_Z13newInNoexceptv()
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         invoke noalias noundef nonnull ptr @_Znwm(i64 noundef 1)
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM:[^ ,]+]]
// LLVM:         invoke void @_ZN6NewObjC1Ev(
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM-NOT:     @_ZdlPv
// LLVM:       {{^}}[[TERM]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVM-NOT:     @_ZdlPv
// LLVM:         call void @__clang_call_terminate(ptr %{{.*}})
// LLVM-NEXT:    unreachable

// Array construction omits partial-array EH destruction inside a terminate
// scope.
void arrayInNoexcept() noexcept {
  S arr[3];
}

// CIR-LABEL: cir.func{{.*}} @_Z15arrayInNoexceptv()
// CIR:         cir.try {
// CIR:           cir.do {
// CIR:             cir.call @_ZN1SC1Ev(
// CIR:           } while {
// CIR:           cir.cleanup.scope {
// CIR:             cir.yield
// CIR:           } cleanup normal {
// CIR:             cir.call @_ZN1SD1Ev(
// CIR:           }
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         }

// LLVM-LABEL: define{{.*}} void @_Z15arrayInNoexceptv()
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         invoke void @_ZN1SC1Ev(
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM:[^ ,]+]]
// LLVM:         call void @_ZN1SD1Ev(
// LLVM:       {{^}}[[TERM]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVM-NOT:     @_ZN1SD1Ev
// LLVM:         call void @__clang_call_terminate(ptr %{{.*}})
// LLVM-NEXT:    unreachable

// Conditional temporary and loop-condition cleanups omit EH cleanups inside a
// terminate scope.
void condAndLoopInNoexcept() noexcept {
  if (cond() && S().ok())
    external();
  while (S c = make()) {
    external();
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z21condAndLoopInNoexceptv()
// CIR:         cir.try {
// CIR:           cir.cleanup.scope {
// CIR:             cir.ternary
// CIR:           } cleanup normal {
// CIR:             cir.call @_ZN1SD1Ev(
// CIR:           }
// CIR:           cir.while {
// CIR:             cir.call @_Z4makev(
// CIR:           } do {
// CIR:             cir.call @_Z8externalv()
// CIR:           } cleanup normal {
// CIR:             cir.call @_ZN1SD1Ev(
// CIR:           }
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         }

// LLVM-LABEL: define{{.*}} void @_Z21condAndLoopInNoexceptv()
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         invoke noundef zeroext i1 @_Z4condv()
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM:[^ ,]+]]
// LLVM:         invoke void @_ZN1SC1Ev(
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM:         invoke noundef zeroext i1 @_ZN1S2okEv(
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM:         call void @_ZN1SD1Ev(
// LLVM:         invoke void @_Z8externalv()
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM:         invoke void @_Z4makev(
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM:         invoke noundef zeroext i1 @_ZNK1ScvbEv(
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM:         invoke void @_Z8externalv()
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// LLVM:         call void @_ZN1SD1Ev(
// LLVM:       {{^}}[[TERM]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVM-NOT:     @_ZN1SD1Ev
// LLVM:         call void @__clang_call_terminate(ptr %{{.*}})
// LLVM-NEXT:    unreachable

struct ThrowingElem {
  ~ThrowingElem() noexcept(false);
  int x;
};

// delete[] of elements with a throwing destructor inside a noexcept function
// preserves normal destruction and deallocation, while omitting both unwind
// cleanups (remaining-element destruction and EH operator delete[]).
void deleteArrayInNoexcept(ThrowingElem *p) noexcept {
  delete[] p;
}

// CIR-LABEL: cir.func{{.*}} @_Z21deleteArrayInNoexceptP12ThrowingElem(
// CIR:         cir.try {
// CIR:           cir.cleanup.scope {
// CIR:             cir.do {
// CIR:               cir.call @_ZN12ThrowingElemD1Ev(
// CIR-NOT:           nothrow
// CIR:               cir.yield
// CIR:             } while {
// CIR:             }
// CIR-NOT:       cleanup eh
// CIR:           } cleanup normal {
// CIR:             cir.call @_ZdaPvm(
// CIR:           }
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         }

// LLVM-LABEL: define{{.*}} void @_Z21deleteArrayInNoexceptP12ThrowingElem(
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         invoke void @_ZN12ThrowingElemD1Ev(
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM:[^ ,]+]]
// LLVM:         call void @_ZdaPvm(
// LLVM:       {{^}}[[TERM]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVM-NOT:     @_ZN12ThrowingElemD1Ev
// LLVM-NOT:     @_ZdaPvm
// LLVM:         call void @__clang_call_terminate(ptr %{{.*}})
// LLVM-NEXT:    unreachable

// Inside a try nested within a noexcept function, delete[] retains both unwind
// cleanups before entering the catch handler.
void deleteArrayInTryInNoexcept(ThrowingElem *p) noexcept {
  try {
    delete[] p;
  } catch (...) {
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z26deleteArrayInTryInNoexceptP12ThrowingElem(
// CIR:         cir.try {
// CIR:           cir.try {
// CIR:             cir.cleanup.scope {
// CIR:               cir.cleanup.scope {
// CIR:                 cir.call @_ZN12ThrowingElemD1Ev(
// CIR:               } cleanup eh {
// CIR:                 cir.call @_ZN12ThrowingElemD1Ev(
// CIR:               }
// CIR:             } cleanup all {
// CIR:               cir.call @_ZdaPvm(
// CIR:             }
// CIR:           } catch all
// CIR:         } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:           cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         }

// A throwing element destructor unwinds to the inner try's landing pad. The
// landing pad destroys the remaining elements, with a destructor call that
// unwinds to a terminate landing pad, then calls operator delete[] before
// entering the catch handler. The CIR pipeline emits the terminate landing pad
// before the operator delete[] call, and classic codegen emits it at the end of
// the function.
// LLVM-LABEL: define{{.*}} void @_Z26deleteArrayInTryInNoexceptP12ThrowingElem(
// LLVM-SAME: personality ptr @__gxx_personality_v0
// LLVM:         invoke void @_ZN12ThrowingElemD1Ev(
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[LPAD:[^ ,]+]]
// LLVM:       {{^}}[[LPAD]]:
// LLVM-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVMCIR:      br i1 %{{.*}}, label %[[EH_LOOP:[^ ,]+]], label %[[EH_DELETE:[^ ,]+]]
// OGCG:         br i1 %{{.*}}, label %[[EH_DELETE:[^ ,]+]], label %[[EH_LOOP:[^ ,]+]]
// LLVM:       {{^}}[[EH_LOOP]]:
// LLVM:         invoke void @_ZN12ThrowingElemD1Ev(
// LLVM-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM:[^ ,]+]]
// LLVMCIR:    {{^}}[[TERM]]:
// LLVMCIR-NEXT: %{{.*}} = landingpad { ptr, i32 }
// LLVMCIR-NEXT:         catch ptr null
// LLVMCIR:      call void @__clang_call_terminate(ptr %{{.*}})
// LLVM:       {{^}}[[EH_DELETE]]:
// LLVM:         call void @_ZdaPvm(
// LLVM:         call ptr @__cxa_begin_catch(
// LLVMCIR:      call void @__cxa_end_catch()
// OGCG:         invoke void @__cxa_end_catch()
// OGCG-NEXT:            to label %{{[^ ,]+}} unwind label %[[TERM]]
// OGCG:       {{^}}[[TERM]]:
// OGCG-NEXT:    %{{.*}} = landingpad { ptr, i32 }
// OGCG-NEXT:            catch ptr null
// OGCG:         call void @__clang_call_terminate(ptr %{{.*}})
