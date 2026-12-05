// RUN: %clang_cc1 -fsyntax-only -verify -Wno-strict-prototypes %s

#if !__has_attribute(nonnull_if_nonzero)
#error "expected nonnull_if_nonzero to be supported"
#endif
#if !__has_c_attribute(gnu::nonnull_if_nonzero)
#error "expected gnu::nonnull_if_nonzero to be supported"
#endif

#define NULL ((void *)0)
typedef __SIZE_TYPE__ size_t;
enum E { E0, E1 };
typedef union {
  char *str;
  int *ints;
} Buffer __attribute__((transparent_union));

void copy(void *dst, const void *src, size_t n)
    __attribute__((nonnull_if_nonzero(1, 3), nonnull_if_nonzero(2, 3)));
void fill(int n, char *p) __attribute__((nonnull_if_nonzero(2, 1)));
void read_items(void *buf, size_t size, size_t count)
    __attribute__((nonnull_if_nonzero(1, 2, 3)));
void write_items(size_t count, const void *buf, size_t size)
    __attribute__((nonnull_if_nonzero(2, 3, 1)));
void same_twice(void *p, int n) __attribute__((nonnull_if_nonzero(1, 2, 2)));
void by_char_and_enum(void *p, char n, enum E m) __attribute__((nonnull_if_nonzero(1, 2, 3)));
void by_char(void *p, char n) __attribute__((nonnull_if_nonzero(1, 2)));
void by_enum(void *p, enum E n) __attribute__((nonnull_if_nonzero(1, 2)));
void by_union(Buffer b, int n) __attribute__((nonnull_if_nonzero(1, 2)));
void variadic(void *p, int n, ...) __attribute__((nonnull_if_nonzero(1, 2)));
[[gnu::nonnull_if_nonzero(1, 2)]] void c23_spelling(void *p, int n);
void (*fnptr)(void *p, int n) __attribute__((nonnull_if_nonzero(1, 2)));

void no_args(void *p, int n) __attribute__((nonnull_if_nonzero)); // expected-error {{'nonnull_if_nonzero' attribute takes at least 2 arguments}}
void one_arg(void *p, int n) __attribute__((nonnull_if_nonzero(1))); // expected-error {{'nonnull_if_nonzero' attribute takes at least 2 arguments}}
void four_args(void *p, int n, int m, int o) __attribute__((nonnull_if_nonzero(1, 2, 3, 4))); // expected-error {{'nonnull_if_nonzero' attribute takes no more than 3 arguments}}

void not_constant1(void *p, int n) __attribute__((nonnull_if_nonzero("p", 2))); // expected-error {{'nonnull_if_nonzero' attribute requires parameter 1 to be an integer constant}}
void not_constant2(void *p, int n) __attribute__((nonnull_if_nonzero(1, "n"))); // expected-error {{'nonnull_if_nonzero' attribute requires parameter 2 to be an integer constant}}
void not_constant3(void *p, int n, int m) __attribute__((nonnull_if_nonzero(1, 2, "m"))); // expected-error {{'nonnull_if_nonzero' attribute requires parameter 3 to be an integer constant}}

void bounds1(void *p, int n) __attribute__((nonnull_if_nonzero(0, 2))); // expected-error {{'nonnull_if_nonzero' attribute parameter 1 is out of bounds}}
void bounds2(void *p, int n) __attribute__((nonnull_if_nonzero(3, 2))); // expected-error {{'nonnull_if_nonzero' attribute parameter 1 is out of bounds}}
void bounds3(void *p, int n) __attribute__((nonnull_if_nonzero(1, 0))); // expected-error {{'nonnull_if_nonzero' attribute parameter 2 is out of bounds}}
void bounds4(void *p, int n) __attribute__((nonnull_if_nonzero(1, 3))); // expected-error {{'nonnull_if_nonzero' attribute parameter 2 is out of bounds}}
void bounds5(void *p, int n, ...) __attribute__((nonnull_if_nonzero(3, 2))); // expected-error {{'nonnull_if_nonzero' attribute parameter 1 is out of bounds}}
void bounds6(void *p, int n, ...) __attribute__((nonnull_if_nonzero(1, 3))); // expected-error {{'nonnull_if_nonzero' attribute parameter 2 is out of bounds}}
void bounds7(void *p, int n, int m) __attribute__((nonnull_if_nonzero(1, 2, 0))); // expected-error {{'nonnull_if_nonzero' attribute parameter 3 is out of bounds}}
void bounds8(void *p, int n, int m) __attribute__((nonnull_if_nonzero(1, 2, 4))); // expected-error {{'nonnull_if_nonzero' attribute parameter 3 is out of bounds}}
void bounds9(void *p, int n, ...) __attribute__((nonnull_if_nonzero(1, 2, 3))); // expected-error {{'nonnull_if_nonzero' attribute parameter 3 is out of bounds}}

void not_pointer1(int p, int n) __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute only applies to pointer arguments}}
void not_pointer2(void *p, int n) __attribute__((nonnull_if_nonzero(2, 2))); // expected-error {{'nonnull_if_nonzero' attribute only applies to pointer arguments}}
void not_integer1(void *p, void *n) __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer2(void *p, int n) __attribute__((nonnull_if_nonzero(1, 1))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer3(void *p, double n) __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer4(void *p, _Bool n) __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer5(void *p, int n, void *m) __attribute__((nonnull_if_nonzero(1, 2, 3))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer6(void *p, int n, int m) __attribute__((nonnull_if_nonzero(1, 2, 1))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer7(void *p, int n, double m) __attribute__((nonnull_if_nonzero(1, 2, 3))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer8(void *p, int n, _Bool m) __attribute__((nonnull_if_nonzero(1, 2, 3))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer9(void *p, void *n, int m) __attribute__((nonnull_if_nonzero(1, 2, 3))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}

int not_function __attribute__((nonnull_if_nonzero(1, 2))); // expected-warning {{'nonnull_if_nonzero' attribute only applies to non-K&R-style functions}}
void no_prototype() __attribute__((nonnull_if_nonzero(1, 2))); // expected-warning {{'nonnull_if_nonzero' attribute only applies to non-K&R-style functions}}
void on_parameter(void *p __attribute__((nonnull_if_nonzero(1, 2))), int n); // expected-warning {{'nonnull_if_nonzero' attribute only applies to non-K&R-style functions}}

static const int nonzero = 4;

void test_calls(void *p, char *s, size_t n, int cond) {
  char buf[4];

  copy(NULL, NULL, 0);
  copy(NULL, NULL, n);
  copy(buf, p, 4);
  copy(NULL, p, 4); // expected-warning {{null passed to a callee that requires a non-null argument}}
  copy(p, NULL, 4); // expected-warning {{null passed to a callee that requires a non-null argument}}
  copy(NULL, NULL, sizeof(buf)); // expected-warning 2{{null passed to a callee that requires a non-null argument}}
  copy(0, (char *)0, -1); // expected-warning 2{{null passed to a callee that requires a non-null argument}}
  copy(NULL, p, 4 - 4);
  copy(NULL, p, nonzero); // expected-warning {{null passed to a callee that requires a non-null argument}}

  copy(NULL, p, n = 1);
  copy(NULL, p, cond ? 2 : 4);
  copy(cond ? NULL : buf, p, 4);

  fill(0, NULL);
  fill(1, NULL); // expected-warning {{null passed to a callee that requires a non-null argument}}
  fill(1, s);

  read_items(NULL, 0, 0);
  read_items(NULL, 4, 0);
  read_items(NULL, 0, 4);
  read_items(NULL, 4, 4); // expected-warning {{null passed to a callee that requires a non-null argument}}
  read_items(NULL, sizeof(buf[0]), sizeof(buf)); // expected-warning {{null passed to a callee that requires a non-null argument}}
  read_items(NULL, n, 4);
  read_items(NULL, 4, n);
  read_items(buf, 1, 4);
  write_items(4, NULL, 0);
  write_items(0, NULL, 4);
  write_items(4, NULL, 4); // expected-warning {{null passed to a callee that requires a non-null argument}}
  write_items(4, p, 4);
  same_twice(NULL, 0);
  same_twice(NULL, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  by_char_and_enum(NULL, 'a', E0);
  by_char_and_enum(NULL, '\0', E1);
  by_char_and_enum(NULL, 'a', E1); // expected-warning {{null passed to a callee that requires a non-null argument}}

  by_char(NULL, '\0');
  by_char(NULL, 'a'); // expected-warning {{null passed to a callee that requires a non-null argument}}
  by_enum(NULL, E0);
  by_enum(NULL, E1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  by_union(0, 0);
  by_union(0, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  by_union(s, 1);
  variadic(NULL, 0, NULL);
  variadic(NULL, 1, NULL); // expected-warning {{null passed to a callee that requires a non-null argument}}
  c23_spelling(NULL, 0);
  c23_spelling(NULL, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  fnptr(NULL, 0);
  fnptr(NULL, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}

  (void)sizeof(fill(1, NULL), 0);
}

void test_callback(void (*cb)(void *p, int n) __attribute__((nonnull_if_nonzero(1, 2))),
                   void (*cb3)(void *p, int n, int m) __attribute__((nonnull_if_nonzero(1, 2, 3)))) {
  cb(NULL, 0);
  cb(NULL, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  cb3(NULL, 1, 0);
  cb3(NULL, 1, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
}

void redecl(void *p, void *q, int n) __attribute__((nonnull_if_nonzero(1, 3)));
void redecl(void *p, void *q, int n) __attribute__((nonnull_if_nonzero(2, 3)));
void redecl(void *p, void *q, int n);

void test_redecl(void *p) {
  redecl(NULL, NULL, 0);
  redecl(NULL, p, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  redecl(p, NULL, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
}

void mixed(void *p, void *q, int n, int m)
    __attribute__((nonnull_if_nonzero(1, 3), nonnull_if_nonzero(2, 3, 4)));
void either(void *p, int n, int m)
    __attribute__((nonnull_if_nonzero(1, 2), nonnull_if_nonzero(1, 2, 3)));

void test_mixed(void) {
  mixed(NULL, NULL, 0, 1);
  mixed(NULL, NULL, 1, 0); // expected-warning {{null passed to a callee that requires a non-null argument}}
  mixed(NULL, NULL, 1, 1); // expected-warning 2{{null passed to a callee that requires a non-null argument}}
  either(NULL, 0, 1);
  either(NULL, 1, 0); // expected-warning {{null passed to a callee that requires a non-null argument}}
  either(NULL, 1, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
}

void both(void *p, int n) __attribute__((nonnull(1), nonnull_if_nonzero(1, 2)));
void all(void *p, int n) __attribute__((nonnull, nonnull_if_nonzero(1, 2)));

void test_both(void) {
  both(NULL, 0); // expected-warning {{null passed to a callee that requires a non-null argument}}
  both(NULL, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  all(NULL, 0); // expected-warning {{null passed to a callee that requires a non-null argument}}
  all(NULL, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
}
