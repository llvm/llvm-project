// RUN: %clang_analyze_cc1 -x c++ -std=c++17 -analyzer-checker=core,deadcode.DeadStores,debug.ExprInspection -verify %s

void clang_analyzer_dump(const char *);

// The cleanup handler runs before the destructor of the same variable.
static const char *dtor_state;

struct WithDtor {
  ~WithDtor() { dtor_state = "dtor"; }
};

static void cleanup_before_dtor(struct WithDtor *) {
  clang_analyzer_dump(dtor_state); // expected-warning {{"cleanup"}}
}

void cleanup_runs_before_destructor(void) {
  struct WithDtor w __attribute__((cleanup(cleanup_before_dtor)));
  dtor_state = "cleanup";
}
