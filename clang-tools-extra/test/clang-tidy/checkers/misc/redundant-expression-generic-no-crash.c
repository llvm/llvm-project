// RUN: %check_clang_tidy -expect-clang-tidy-error %s misc-redundant-expression %t

// A _Generic whose controlling expression contains errors has no result
// expression. The check must not crash looking for side effects in it.
void f(void) {
  __auto_type v = undeclared;
  // CHECK-MESSAGES: :[[@LINE-1]]:19: error: use of undeclared identifier 'undeclared'
  (void)(1 && _Generic(v, default: 1) && 1);
}
