// RUN: %clang_analyze_cc1 -analyzer-checker=core,debug.ExprInspection -verify %s

// A SymbolConjured with a cause records the invalidation history of the value
// it stands for: the cause of the invalidation and the symbol that was bound
// to the region right before it. The history travels with the symbol, so it is
// available wherever the value ends up, from checker callbacks, which run
// before any bug report (and thus any visitor walking the exploded graph)
// exists, and no matter which region the value has been copied to since.

void clang_analyzer_dump(int);

int getInt(void);
void opaque(int *);
void opaque2(int *);

// The symbol bound before the invalidation is part of the invalidated value.
void test_previous_symbol(void) {
  int x = getInt();
  opaque(&x);
  clang_analyzer_dump(x); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, unmodeled-call, S[0-9]+, prev=conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1}, #1}}}}}
}

// A concrete previous value is not a symbol, so there is no history to record.
void test_no_previous_symbol(void) {
  int x = 0;
  opaque(&x);
  clang_analyzer_dump(x); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, unmodeled-call, S[0-9]+, #1}}}}}
}

// Copying the value (or deriving other values from it) preserves the history,
// even after the region that was invalidated has been overwritten. A graph
// walk keyed on the region of 'x' no longer finds the invalidation event when
// asked about 'y' or 'z'; the symbol still knows.
void test_history_follows_copies(void) {
  int x = getInt();
  opaque(&x);
  int y = x;
  int z = y + 1;
  x = 5;
  clang_analyzer_dump(y); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, unmodeled-call, S[0-9]+, prev=conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1}, #1}}}}}
  clang_analyzer_dump(z); // expected-warning-re{{{{\(conj_\$[0-9]+{int, LC[0-9]+, unmodeled-call, S[0-9]+, prev=conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1}, #1}\) \+ 1}}}}
}

// Repeated invalidations chain: the second cause refers to the first one,
// so both causes are recoverable from the final value alone.
void test_history_chains(void) {
  int x = getInt();
  opaque(&x);
  opaque2(&x);
  clang_analyzer_dump(x); // expected-warning-re{{{{conj_\$[0-9]+{int, LC[0-9]+, unmodeled-call, S[0-9]+, prev=conj_\$[0-9]+{int, LC[0-9]+, unmodeled-call, S[0-9]+, prev=conj_\$[0-9]+{int, LC[0-9]+, S[0-9]+, #1}, #1}, #1}}}}}
}
