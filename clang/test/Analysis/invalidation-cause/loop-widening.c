// RUN: %clang_analyze_cc1 -analyzer-checker=core,debug.ExprInspection \
// RUN:   -analyzer-config widen-loops=true -verify %s

void clang_analyzer_dump(int);

void test_widening_marks_stack_local(void) {
  int x = 0;
  for (int i = 0; i < 1000; ++i) {
    x = i;
  }
  // After widening, 'x' is bound to a SymbolConjured whose cause is "loop-widening".
  clang_analyzer_dump(x); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, no stmt, #[0-9]+, cause=loop-widening\(S[0-9]+\)}}}}}
}

// Loop widening happens at a block entrance, which has no CFG element.
void clang_analyzer_explain(int);
void test_widening_explain(void) {
  int x = 0;
  for (int i = 0; i < 1000; ++i)
    x = i;
  clang_analyzer_explain(x); // expected-warning{{invalidated value (loop-widening) of type 'int'}}
}
