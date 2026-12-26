// RUN: %clang_cc1 -triple i686-w64-mingw32 -Wfortify-source -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple i686-w64-mingw32 -fdefault-calling-conv=stdcall -DDEFAULT_STDCALL -Wfortify-source -fsyntax-only -verify %s

typedef unsigned int size_t;

#ifdef DEFAULT_STDCALL
// Default calling convention flags must not break implicit C ABI library
// builtins or explicit __cdecl declarations of them.
void *memmove(void *dst, const void *src, size_t n);
void *__cdecl memchr(const void *s, int c, size_t n);

void call_default_cc(void) {
  char dst[4], src[8];
  memmove(dst, src, 8); // expected-warning {{'memmove' will always overflow; destination buffer has size 4, but size argument is 8}}
  (void)memchr(dst, 0, 4);
}

// An explicit non-default calling convention still warns and drops builtin-ness.
void *__stdcall memcpy(void *dst, const void *src, size_t n); // expected-warning {{incompatible redeclaration of library function 'memcpy'}} \
                                                              // expected-note {{'memcpy' is a builtin with type 'void *(void *, const void *, __size_t)' (aka 'void *(void *, const void *, unsigned int)')}}
void call_explicit_stdcall(void) {
  char dst[4], src[8];
  memcpy(dst, src, 8); // no -Wfortify-source warning: no longer a builtin
}
#else
// Combining regparm and stdcall emits a single -Wincompatible-library-redeclaration
// warning (no hard error on regparm, no ignored-attributes warning stripping stdcall).
char *strdup(const char *s) __attribute__((regparm(3), stdcall)); // expected-warning {{incompatible redeclaration of library function 'strdup'}} \
                                                                  // expected-note {{'strdup' is a builtin with type 'char *(const char *)'}} \
                                                                  // expected-note {{previous declaration is here}}
// Subsequent matching redeclaration and attribute-less definition merge cleanly.
char *strdup(const char *s) __attribute__((regparm(3), stdcall));
char *strdup(const char *s) { return (char *)s; }

// Conflicting calling convention on a later declaration still errors against
// the first explicit user declaration (not the implicit builtin).
char *strdup(const char *s) __attribute__((fastcall)); // expected-error {{function declared 'fastcall' here was previously declared 'stdcall'}}

// When Old is not the most recent declaration (e.g. a block-scope extern
// redeclaration without calling-convention sugar follows a file-scope
// declaration), diagnosing a later conflict must walk backward to the first
// explicit declaration rather than wrapping around via redecls().
char *stpcpy(char *dst, const char *src) __attribute__((stdcall)); // expected-warning {{incompatible redeclaration of library function 'stpcpy'}} \
                                                                   // expected-note {{'stpcpy' is a builtin with type 'char *(char *, const char *)'}} \
                                                                   // expected-note {{previous declaration is here}}
void local_extern_no_attr(void) {
  extern char *stpcpy(char *dst, const char *src);
}
void local_extern_conflict(void) {
  extern char *stpcpy(char *dst, const char *src) __attribute__((fastcall)); // expected-error {{function declared 'fastcall' here was previously declared 'stdcall'}}
}

// stdcall alone warns, preserves stdcall, and drops builtin-ness.
size_t strlcpy(char *dst, const char *src, size_t n) __attribute__((stdcall)); // expected-warning {{incompatible redeclaration of library function 'strlcpy'}} \
                                                                               // expected-note {{'strlcpy' is a builtin with type '__size_t (char *, const char *, __size_t)' (aka 'unsigned int (char *, const char *, unsigned int)')}}

// regparm alone warns, preserves regparm, and drops builtin-ness.
void explicit_bzero(void *s, size_t n) __attribute__((regparm(3))); // expected-warning {{incompatible redeclaration of library function 'explicit_bzero'}} \
                                                                    // expected-note {{'explicit_bzero' is a builtin with type 'void (void *, __size_t)' (aka 'void (void *, unsigned int)')}}

// Calling convention via typedef is handled the same way.
typedef __attribute__((stdcall)) void *memccpy_fn(void *, const void *, int, size_t);
memccpy_fn memccpy; // expected-warning {{incompatible redeclaration of library function 'memccpy'}} \
                    // expected-note {{'memccpy' is a builtin with type 'void *(void *, const void *, int, __size_t)' (aka 'void *(void *, const void *, int, unsigned int)')}}

void call_non_builtins(void) {
  char dst[4], src[8];
  strlcpy(dst, src, 8);
  explicit_bzero(dst, 8);
  memccpy(dst, src, 0, 8);
}

// After an explicit compatible declaration, adding regparm still hard-errors,
// while adding a non-default calling convention keeps the existing builtin
// warning path.
char *strndup(const char *s, size_t n); // expected-note {{previous declaration is here}}
char *strndup(const char *s, size_t n) __attribute__((regparm(3))); // expected-error {{function declared with regparm(3) attribute was previously declared without the regparm attribute}}
char *strchr(const char *s, int c);
char *strchr(const char *s, int c) __attribute__((stdcall)); // expected-warning {{stdcall calling convention is not supported on builtin function}}

// Non-library compiler builtins keep existing behavior.
void __vectorcall __builtin_unreachable(void); // expected-warning {{vectorcall calling convention is not supported on builtin function}}
#endif
