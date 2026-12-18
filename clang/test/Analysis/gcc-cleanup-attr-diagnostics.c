// RUN: %clang_analyze_cc1 -analyzer-checker=core -analyzer-output=text -verify %s

// Diagnostics cross the implicit cleanup call; the calling note is anchored at
// the end of the variable's scope.

// A null dereference in the cleanup body.
static void deref_cleanup(int **p) {
  **p = 1; // expected-warning {{Dereference of null pointer}}
           // expected-note@-1 {{Dereference of null pointer}}
}

void null_deref_in_cleanup(void) {
  int *p __attribute__((cleanup(deref_cleanup)));
  p = 0; // expected-note {{Null pointer value stored to 'p'}}
} // expected-note {{Calling 'deref_cleanup'}}

// The scope is left by an early return, so the calling note is anchored at the
// return statement rather than at the closing brace.
static void return_cleanup(int **p) {
  **p = 1; // expected-warning {{Dereference of null pointer}}
           // expected-note@-1 {{Dereference of null pointer}}
}

void null_deref_in_cleanup_at_return(void) {
  int *p __attribute__((cleanup(return_cleanup)));
  p = 0; // expected-note {{Null pointer value stored to 'p'}}
  return; // expected-note {{Calling 'return_cleanup'}}
}
