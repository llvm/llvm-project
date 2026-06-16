// RUN: %clang_analyze_cc1 -verify %s \
// RUN:   -analyzer-checker=core,cplusplus.Move,alpha.cplusplus.IteratorModeling \
// RUN:   -analyzer-checker=unix.BlockInCriticalSection,debug.ExprInspection \
// RUN:   -analyzer-config aggressive-binary-operation-simplification=true \
// RUN:   -analyzer-config c++-container-inlining=false 2>&1 | FileCheck %s

// Checkers that evaluate a call and invalidate its side effects attribute the conjured values to that call.

#include "../Inputs/system-header-simulator-cxx.h"

template <typename T> void clang_analyzer_dump(T);
void clang_analyzer_printState();

// MoveChecker models the 3-argument std::move into a back_inserter by invalidating the destination container.
void test_move_into_back_inserter() {
  std::list<int> src;
  src.push_back(1);
  std::list<int> dst;
  std::move(src.begin(), src.end(), std::back_inserter(dst));
  clang_analyzer_printState();
  // CHECK:      { "cluster": "dst", "pointer": "{{0x[0-9a-f]+}}", "items": [
  // CHECK-NEXT:   { "kind": "Default", "offset": 0, "value": "conj_${{[0-9]+}}{int, LC{{[0-9]+}}, S{{[0-9]+}}, {{.*}}, cause=unmodeled-call(S{{[0-9]+}})}" }
}

namespace std {
struct mutex {
  void lock();
  void unlock();
};
template <class M> struct lock_guard {
  int state;
  explicit lock_guard(M &);
  ~lock_guard();
};
} // namespace std

// BlockInCriticalSectionChecker evaluates RAII lock constructors and invalidates the guard object.
// The cause records the CXXConstructExpr.
void test_raii_lock_ctor(std::mutex &m) {
  std::lock_guard<std::mutex> g(m);
  clang_analyzer_dump(g.state); // expected-warning-re{{{{derived_\$[0-9]+{conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #[0-9]+, cause=unmodeled-call\(S[0-9]+\)},g.state}}}}}
}
