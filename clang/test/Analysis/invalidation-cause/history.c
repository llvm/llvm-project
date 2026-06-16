// RUN: %clang_analyze_cc1 -analyzer-checker=core,debug.ExprInspection -verify %s

// An invalidation records the symbol it replaced in the program state.
// The previous symbol is path-specific, so it is not part of the conjured symbol's identity.
// Otherwise paths that differ only in their history could never merge again.

// The record is kept only while both symbols are alive: once the previous
// symbol is dead, its constraints are gone and it carries no information.

void clang_analyzer_dump(int);
void clang_analyzer_dumpPreviousSymbol(int);

int getInt(void);
void opaque(int *);
void opaque2(int *);
void plain(void);

// While the previous symbol is alive, it can be recovered from the new value.
void test_previous_symbol(void) {
  int x = getInt();
  int keep = x;
  opaque(&x);
  clang_analyzer_dump(x); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1, cause=unmodeled-call\(S[0-9]+\)}}}}}
  clang_analyzer_dumpPreviousSymbol(x); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1}}}}}
  (void)keep;
}

// Once nothing refers to the previous symbol, it is forgotten.
void test_dead_previous_symbol_is_forgotten(void) {
  int x = getInt();
  opaque(&x);
  clang_analyzer_dumpPreviousSymbol(x); // expected-warning{{no previous symbol}}
}

// A concrete previous value is not a symbol, so there is no history to record.
void test_no_previous_symbol(void) {
  int x = 0;
  opaque(&x);
  clang_analyzer_dumpPreviousSymbol(x); // expected-warning{{no previous symbol}}
}

// An uninitialized variable held no symbol.
void test_uninitialized_has_no_previous_symbol(void) {
  int x;
  opaque(&x);
  clang_analyzer_dumpPreviousSymbol(x); // expected-warning{{no previous symbol}}
}

// Repeated invalidations chain through the state, one step at a time.
void test_history_chains(void) {
  int x = getInt();
  int keep1 = x;
  opaque(&x);
  int keep2 = x;
  opaque2(&x);
  clang_analyzer_dumpPreviousSymbol(x);     // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1, cause=unmodeled-call\(S[0-9]+\)}}}}}
  clang_analyzer_dumpPreviousSymbol(keep2); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1}}}}}
  (void)keep1;
}

// Invalidating the same region twice within one event yields the same symbol,
// and does not record the event's own symbol as the previous one.
struct Pair { int a, b; };
void test_same_event_is_idempotent(void) {
  struct Pair p;
  asm("" : "=r"(p.a), "=r"(p.b));
  clang_analyzer_dump(p.a); // expected-warning-re{{{{derived_\$[0-9]+{conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1, cause=unmodeled-expr\(GCCAsmStmt S[0-9]+\)},p.a}}}}}
  clang_analyzer_dumpPreviousSymbol(p.a); // expected-warning{{no previous symbol}}
}

// The record does not keep the previous symbol alive.
void clang_analyzer_warnOnDeadSymbol(int);
void test_previous_symbol_is_not_kept_alive(void) {
  int x = getInt();
  clang_analyzer_warnOnDeadSymbol(x);
  opaque(&x);
  plain(); // expected-warning{{SYMBOL DEAD}}
  clang_analyzer_dump(x); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1, cause=unmodeled-call\(S[0-9]+\)}}}}}
}
