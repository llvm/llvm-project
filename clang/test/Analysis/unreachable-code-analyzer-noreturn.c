// RUN: %clang_analyze_cc1 -analyzer-checker=alpha.deadcode.UnreachableCode -verify %s
//
// 'analyzer_noreturn' calls can return at runtime, so the code that follows
// them is executable and must not be reported by this checker (the engine
// stops exploring paths there by design). Code after a real 'noreturn' call
// is still reported.
// See https://github.com/llvm/llvm-project/issues/257206

void analyzer_stop(const char *) __attribute__((analyzer_noreturn));
void real_stop(void) __attribute__((noreturn));
void use(int);

void after_analyzer_noreturn(int x) {
  if (x)
    return;
  analyzer_stop("bad");
  use(1); // no warning (used to be a bogus "This statement is never executed")
}

void analyzer_then_real(void) {
  analyzer_stop("bad");
  real_stop();
  use(1); // expected-warning {{This statement is never executed}}
}

// glib-style guard macro: the hidden else-branch calls an analyzer_noreturn
// handler and then returns.
void g_return_if_fail_warning(const char *, const char *, const char *)
    __attribute__((analyzer_noreturn));

typedef enum { EEL_NO_VALUE = 0 } Flags;

#define g_return_val_if_fail(expr, val)                                        \
  do {                                                                         \
    if (expr) {                                                                \
    } else {                                                                   \
      g_return_if_fail_warning("domain", __func__, #expr);                     \
      return (val);                                                            \
    }                                                                          \
  } while (0)

Flags parse_geometry(const char *string) {
  g_return_val_if_fail(string != NULL, EEL_NO_VALUE); // no warning
  return EEL_NO_VALUE;
}
