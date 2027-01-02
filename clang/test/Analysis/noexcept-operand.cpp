// RUN: %clang_analyze_cc1 -analyzer-checker=core,debug.ExprInspection -verify %s

void clang_analyzer_eval(bool);
void clang_analyzer_warnIfReached();

int deref(int *p) { return *p; } // no-warning
void may_throw();

void noexcept_operand_is_unevaluated() {
  bool b = noexcept(deref(nullptr));
  clang_analyzer_eval(b);             // expected-warning{{FALSE}}
  clang_analyzer_eval(noexcept(1));   // expected-warning{{TRUE}}
  clang_analyzer_eval(noexcept(may_throw())); // expected-warning{{FALSE}}
  clang_analyzer_warnIfReached();     // expected-warning{{REACHABLE}}
}

void noexcept_in_condition() {
  if (noexcept(deref(nullptr)))
    clang_analyzer_warnIfReached(); // no-warning
  else
    clang_analyzer_warnIfReached(); // expected-warning{{REACHABLE}}
}

struct Throwing { Throwing(); };
struct NonThrowing { NonThrowing() noexcept; };
template <class T> bool nothrow_constructible() { return noexcept(T()); }

void instantiated_and_inlined() {
  clang_analyzer_eval(nothrow_constructible<Throwing>());    // expected-warning{{FALSE}}
  clang_analyzer_eval(nothrow_constructible<NonThrowing>()); // expected-warning{{TRUE}}
}

struct Counted {
  int *dtors;
  Counted(int *d) : dtors(d) {}
  ~Counted() { ++*dtors; }
  bool m() { return true; }
};

void temporary_in_operand() {
  int evaluated = 0, unevaluated = 0;
  (void)(Counted(&evaluated).m(), noexcept(Counted(&unevaluated)));
  clang_analyzer_eval(evaluated == 1);   // expected-warning{{TRUE}}
  clang_analyzer_eval(unevaluated == 0); // expected-warning{{TRUE}}
}
