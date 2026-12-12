// AIX libc does not provide the fortified `__*_chk` functions, so the
// `__builtin___*_chk` builtins must not be exposed there.

// RUN: %clang_cc1 -triple powerpc-ibm-aix-xcoff -fsyntax-only -verify=aix %s
// RUN: %clang_cc1 -triple powerpc64-ibm-aix-xcoff -fsyntax-only -verify=aix %s
// RUN: %clang_cc1 -triple powerpc64le-unknown-linux-gnu -fsyntax-only \
// RUN:   -verify=other %s

// other-no-diagnostics

typedef __SIZE_TYPE__ size_t;

#ifdef __has_builtin
#if defined(_AIX)
_Static_assert(!__has_builtin(__builtin___memcpy_chk),
               "_chk builtins must not exist on AIX");
#else
_Static_assert(__has_builtin(__builtin___memcpy_chk),
               "_chk builtins must exist on non-AIX targets");
#endif
#endif

// Implicit declarations are block scoped and the diagnostic is issued once per
// function, so use one call per function.

void test_memcpy(char *d, const char *s, size_t n) {
  (void)__builtin___memcpy_chk(d, s, n, n); // aix-error {{use of unknown builtin '__builtin___memcpy_chk'}}
}

void test_memmove(char *d, const char *s, size_t n) {
  (void)__builtin___memmove_chk(d, s, n, n); // aix-error {{use of unknown builtin '__builtin___memmove_chk'}}
}

void test_mempcpy(char *d, const char *s, size_t n) {
  (void)__builtin___mempcpy_chk(d, s, n, n); // aix-error {{use of unknown builtin '__builtin___mempcpy_chk'}}
}

void test_memset(char *d, int c, size_t n) {
  (void)__builtin___memset_chk(d, c, n, n); // aix-error {{use of unknown builtin '__builtin___memset_chk'}}
}

void test_stpcpy(char *d, const char *s, size_t n) {
  (void)__builtin___stpcpy_chk(d, s, n); // aix-error {{use of unknown builtin '__builtin___stpcpy_chk'}}
}

void test_strcat(char *d, const char *s, size_t n) {
  (void)__builtin___strcat_chk(d, s, n); // aix-error {{use of unknown builtin '__builtin___strcat_chk'}}
}

void test_strcpy(char *d, const char *s, size_t n) {
  (void)__builtin___strcpy_chk(d, s, n); // aix-error {{use of unknown builtin '__builtin___strcpy_chk'}}
}

void test_strlcat(char *d, const char *s, size_t n) {
  (void)__builtin___strlcat_chk(d, s, n, n); // aix-error {{use of unknown builtin '__builtin___strlcat_chk'}}
}

void test_strlcpy(char *d, const char *s, size_t n) {
  (void)__builtin___strlcpy_chk(d, s, n, n); // aix-error {{use of unknown builtin '__builtin___strlcpy_chk'}}
}

void test_strncat(char *d, const char *s, size_t n) {
  (void)__builtin___strncat_chk(d, s, n, n); // aix-error {{use of unknown builtin '__builtin___strncat_chk'}}
}

void test_strncpy(char *d, const char *s, size_t n) {
  (void)__builtin___strncpy_chk(d, s, n, n); // aix-error {{use of unknown builtin '__builtin___strncpy_chk'}}
}

void test_stpncpy(char *d, const char *s, size_t n) {
  (void)__builtin___stpncpy_chk(d, s, n, n); // aix-error {{use of unknown builtin '__builtin___stpncpy_chk'}}
}

void test_snprintf(char *d, size_t n) {
  (void)__builtin___snprintf_chk(d, n, 0, n, "x"); // aix-error {{use of unknown builtin '__builtin___snprintf_chk'}}
}

void test_sprintf(char *d, size_t n) {
  (void)__builtin___sprintf_chk(d, 0, n, "x"); // aix-error {{use of unknown builtin '__builtin___sprintf_chk'}}
}

void test_printf(void) {
  (void)__builtin___printf_chk(0, "x"); // aix-error {{use of unknown builtin '__builtin___printf_chk'}}
}

// Compiler-only builtins stay available everywhere.
size_t test_object_size(char *p) {
  return __builtin_object_size(p, 0) + __builtin_dynamic_object_size(p, 0);
}
