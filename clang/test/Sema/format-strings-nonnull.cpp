// RUN: %clang_cc1 -fsyntax-only -verify -Wnonnull %s

#ifdef __cplusplus
# define EXTERN_C extern "C"
#else
# define EXTERN_C extern
#endif

typedef struct _FILE FILE;
typedef __SIZE_TYPE__ size_t;
typedef __builtin_va_list va_list;

EXTERN_C int printf(const char *, ...);
EXTERN_C int fprintf(FILE *, const char *restrict, ...);
EXTERN_C int sprintf(char* restrict, char const* res, ...);
EXTERN_C int snprintf(char* restrict, size_t, char const* res, ...);
EXTERN_C int vfprintf(FILE* restrict, char const* res, __builtin_va_list);
EXTERN_C int vsnprintf(char* restrict, size_t, char const* res, __builtin_va_list);

EXTERN_C int scanf(char const *restrict, ...);
EXTERN_C int fscanf(FILE* restrict, char const* res, ...);
EXTERN_C int sscanf(char const* restrict, char const* res, ...);

void test(FILE *fp, va_list ap) {
  char buf[256];
  int num;

  __builtin_printf(__null, "x");
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  printf(__null, "xxd");
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  fprintf(fp, __null, 42);
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  sprintf(buf, __null);
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  scanf(__null);
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  fscanf(fp, __null);
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  vfprintf(__null, "xxd", ap);
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  sscanf(__null, "%d", &num);
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}
}

namespace std {
using ::snprintf;
}

template <size_t N> void test_snprintf_size() {
  snprintf(nullptr, N, "x");
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}
}

void test_snprintf_buffer(va_list ap) {
  // The buffer may be null when the size is zero.
  snprintf(__null, 0, "x");
  snprintf(nullptr, 0, "x");
  vsnprintf(__null, 0, "x", ap);
  std::snprintf(nullptr, 0, "x");
  test_snprintf_size<0>();

  snprintf(__null, 4, "x");
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  vsnprintf(nullptr, 4, "x", ap);
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  std::snprintf(nullptr, 4, "x");
  // expected-warning@-1 {{null passed to a callee that requires a non-null argument}}

  test_snprintf_size<4>();
  // expected-note-re@-1 {{in instantiation of function template specialization 'test_snprintf_size<4{{.*}}>' requested here}}
}
