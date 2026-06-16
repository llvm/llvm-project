// RUN: %clang_analyze_cc1 -analyzer-checker=core,debug.ExprInspection \
// RUN:   -analyzer-checker=unix.Malloc -analyzer-checker=unix.Stream \
// RUN:   -verify %s

// Several checkers ("partially modeled" calls — MallocChecker, StreamChecker,
// CStringChecker, etc.) hand off to ProgramState::invalidateRegions for the
// fallback parts of their modeling. After this patch the resulting symbols
// carry a "unmodeled-call" cause to distinguish them from values produced by a
// pure conservative-eval call.

#include "Inputs/system-header-simulator-for-simple-stream.h"

void clang_analyzer_dump_int(int);
void clang_analyzer_dump_ptr(int *);

// ----- StreamChecker: fread invalidates the buffer with a unmodeled-call cause.
void test_fread_buffer_invalidation(void) {
  FILE *F = fopen("/tmp/x", "r");
  if (!F)
    return;
  int buf[2] = {0, 0};
  fread(buf, sizeof(int), 2, F);
  // The buffer's default binding is now a conj_$ symbol carrying a
  // "unmodeled-call" cause.
  clang_analyzer_dump_int(buf[0]); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, unmodeled-call, S[0-9]+, #[0-9]+}}}}}
  fclose(F);
}
