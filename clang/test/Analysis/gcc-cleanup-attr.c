// RUN: %clang_analyze_cc1 -analyzer-checker=core,unix.Malloc,deadcode.DeadStores,debug.ExprInspection -verify %s

// Test modeling of GCC's __attribute__((cleanup(f))): the implicit f(&var)
// call at scope exit is evaluated as an implicit call, inlined when a
// definition is available and conservatively evaluated otherwise.

#include "Inputs/system-header-simulator-for-malloc.h"

void clang_analyzer_dump(const char *);
void clang_analyzer_dump_int(int);
void clang_analyzer_eval(int);
void clang_analyzer_checkInlined(int);

void declared_only_cleanup(void *p);

void declared_only_cleanup_escapes(void) {
  void *p __attribute__((cleanup(declared_only_cleanup)));
  p = malloc(10);
} // No leak: p escapes into the conservatively evaluated call.

// https://github.com/llvm/llvm-project/issues/160527
static void free_pointer(char **p) {
  free(*p);
}

void cleanup_releases_on_early_return(void) {
  __attribute__((cleanup(free_pointer))) char *data = malloc(100);
  if (!data)
    return;
  return;
} // No leak on any path, and no dead-store warning on data.

void removeDeadBindings(void);

void cleanup_liveness_after_dead_bindings(void) {
  char *mem = (char *)malloc(4);
  {
    char *p __attribute__((cleanup(free_pointer)));
    p = mem;
    removeDeadBindings();
  }
  *mem = 0; // expected-warning {{Use of memory after it is released}}
}

static void non_releasing_cleanup(char **p) {
  (void)p;
}

void non_releasing_cleanup_leaks(void) {
  char *p __attribute__((cleanup(non_releasing_cleanup)));
  p = malloc(10);
} // expected-warning {{Potential leak of memory pointed to by 'p'}}

static void double_free_cleanup(char **p) {
  free(*p); // expected-warning {{Attempt to release already released memory}}
}

void double_free_via_cleanup(void) {
  char *p __attribute__((cleanup(double_free_cleanup)));
  p = malloc(10);
  free(p);
}

void cleanup_free_evaluated_conservatively(void) {
  void *p __attribute__((cleanup(free))); // expected-warning {{attempt to call free on non-heap object 'p'}}
  p = malloc(10);
} // No leak: p escapes into the conservatively evaluated call.

static int cleanup_count;

static void loop_cleanup(int *p) {
  ++cleanup_count;
  (void)p;
}

void loop_shape(void) {
  cleanup_count = 0;
  for (int i = 0; i < 3; ++i) {
    int x __attribute__((cleanup(loop_cleanup)));
    x = i;
  }
  clang_analyzer_eval(cleanup_count == 3); // expected-warning {{TRUE}}
}

static const char *goto_probe;

static void goto_cleanup(int *p) {
  goto_probe = "cleanup";
  (void)p;
}

void goto_out_of_scope(void) {
  {
    int x __attribute__((cleanup(goto_cleanup)));
    goto_probe = "before goto";
    goto out;
  }
out:
  clang_analyzer_dump(goto_probe); // expected-warning {{"cleanup"}}
}

void goto_within_scope(void) {
  int x __attribute__((cleanup(goto_cleanup)));
  goto_probe = "before goto";
  goto out;
out:
  clang_analyzer_dump(goto_probe); // expected-warning {{"before goto"}}
}

static const char *cleanup_order;

static void x_cleanup(int *p) {
  clang_analyzer_dump(cleanup_order); // expected-warning {{"y cleanup ran first"}}
  (void)p;
}

static void y_cleanup(int *p) {
  cleanup_order = "y cleanup ran first";
  (void)p;
}

void cleanup_runs_in_reverse_declaration_order(void) {
  int x __attribute__((cleanup(x_cleanup)));
  int y __attribute__((cleanup(y_cleanup)));
  cleanup_order = "no cleanup ran yet";
}

static int nested_cleanup_value;

static void nested_cleanup(int *p) {
  nested_cleanup_value = *p;
}

static void nested_handler(int *p) {
  int z __attribute__((cleanup(nested_cleanup))) = 3;
  (void)p;
}

void cleanup_nested_in_cleanup(void) {
  nested_cleanup_value = 0;
  {
    int x __attribute__((cleanup(nested_handler)));
  }
  clang_analyzer_eval(nested_cleanup_value == 3); // expected-warning {{TRUE}}
}

static void inlined_function_cleanup(int *p) {
  clang_analyzer_dump_int(*p); // expected-warning {{42 S32b}}
}

static void inlined_function_with_cleanup(void) {
  int x __attribute__((cleanup(inlined_function_cleanup)));
  clang_analyzer_checkInlined(1); // expected-warning {{TRUE}}
  x = 42;
}

void cleanup_in_inlined_function(void) {
  inlined_function_with_cleanup();
}
