// RUN: %clang_cc1 -fsyntax-only --std=c23 -verify -Wnonnull -Wno-format-security %s
// RUN: %clang_cc1 -fsyntax-only --std=c23 -verify -Wnonnull -Wno-format-security -fexperimental-new-constant-interpreter %s

#define NULL  (void*)0

typedef struct _FILE FILE;
typedef __SIZE_TYPE__ size_t;
typedef __builtin_va_list va_list;
int printf(char const* restrict, ...);
int __builtin_printf(char const* restrict, ...);
int fprintf(FILE* restrict, char const* restrict, ...);
int snprintf(char* restrict, size_t, char const* restrict, ...);
int sprintf(char* restrict, char const* restrict, ...);
int vprintf(char const* restrict, __builtin_va_list);
int vfprintf(FILE* restrict, char const* restrict, __builtin_va_list);
int vsnprintf(char* restrict, size_t, char const* restrict, __builtin_va_list);
int vsprintf(char* restrict, char const* restrict, __builtin_va_list);

int scanf(char const* restrict, ...);
int fscanf(FILE* restrict, char const* restrict, ...);
int sscanf(char const* restrict, char const* restrict, ...);
int vscanf(char const* restrict, __builtin_va_list);
int vfscanf(FILE* restrict, char const* restrict, __builtin_va_list);
int vsscanf(char const* restrict, char const* restrict, __builtin_va_list);


void check_format_string(FILE *fp, va_list ap) {
    char buf[256];
    int num;
    char* const fmt = NULL;

    printf(fmt);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    __builtin_printf(NULL, "xxd");
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    fprintf(fp, NULL, 25);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    sprintf(NULL, NULL, 42);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}
    // expected-warning@-2{{null passed to a callee that requires a non-null argument}}

    snprintf(buf, 10, 0, 42);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    vprintf(fmt, ap);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    vfprintf(fp, 0, ap);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    vsprintf(buf, nullptr, ap);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    vsnprintf(buf, 10, fmt, ap);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    scanf(NULL);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    fscanf(nullptr, nullptr);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}
    // expected-warning@-2{{null passed to a callee that requires a non-null argument}}

    sscanf(NULL, "%d %s", &num, buf);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}
    sscanf(buf, fmt);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    vscanf(NULL, ap);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    vfscanf(fp, fmt, ap);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    vsscanf(buf, NULL, ap);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}
}

enum { NonZeroSize = 8 };

void check_snprintf_buffer(char *buf, size_t n, va_list ap) {
    // The buffer may be null when the size is zero.
    snprintf(NULL, 0, "x");
    snprintf(0, 0, "x");
    snprintf(nullptr, 0, "x");
    vsnprintf(NULL, 0, "x", ap);
    __builtin_snprintf(NULL, 0, "x");
    __builtin_vsnprintf(NULL, 0, "x", ap);

    snprintf(NULL, 4, "x");
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    snprintf(0, sizeof(int), "x");
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    snprintf(nullptr, NonZeroSize, "x");
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    vsnprintf(NULL, 4, "x", ap);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    __builtin_snprintf(NULL, 4, "x");
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    __builtin_vsnprintf(nullptr, 4, "x", ap);
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}

    // Both the buffer and the format string are diagnosed.
    snprintf(NULL, 4, NULL);
    // expected-warning@-1 2{{null passed to a callee that requires a non-null argument}}

    // Only a null pointer constant with a nonzero constant size is diagnosed.
    snprintf(NULL, n, "x");
    vsnprintf(NULL, n, "x", ap);
    snprintf(buf, 4, "x");
    snprintf(buf, 0, "x");
}

// A declaration which has the attribute for the buffer itself still gets one
// diagnostic for each call.
int snprintf(char* restrict, size_t, char const* restrict, ...)
    __attribute__((nonnull_if_nonzero(1, 2)));

void check_snprintf_redeclared(void) {
    snprintf(NULL, 0, "x");

    snprintf(NULL, 4, "x");
    // expected-warning@-1{{null passed to a callee that requires a non-null argument}}
}
