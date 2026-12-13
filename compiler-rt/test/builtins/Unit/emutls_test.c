// RUN: %clang_builtins -femulated-tls %s %librt -o %t && %run %t
// REQUIRES: librt_has_emutls

#include <stdio.h>

#if defined(_MSC_VER)
#define TLS __declspec(thread)
#else
#define TLS __thread
#endif

// Access > 16 distinct TLS objects to exercise emutls_address_array growth
// (realloc) as well as initialized and zero-initialized objects.
#define FOR_EACH_TLS(X)                                                        \
  X(0)  X(1)  X(2)  X(3)  X(4)  X(5)  X(6)  X(7)                               \
  X(8)  X(9)  X(10) X(11) X(12) X(13) X(14) X(15)                              \
  X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23)                              \
  X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)

#define DECL_TLS(n) static TLS int tls_##n = 100 + (n);
FOR_EACH_TLS(DECL_TLS)

static TLS int tls_zero;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void mutate_tls(void) {
#define INC_TLS(n) tls_##n += 3;
  FOR_EACH_TLS(INC_TLS)
  tls_zero += 7;
}

static int check_tls(int expected_delta, int expected_zero) {
#define CHECK_TLS(n)                                                           \
  if (tls_##n != 100 + (n) + expected_delta) {                                 \
    printf("error: tls_%d = %d, expected %d\n", (n), tls_##n,                  \
           100 + (n) + expected_delta);                                        \
    return 1;                                                                  \
  }
  FOR_EACH_TLS(CHECK_TLS)
  if (tls_zero != expected_zero) {
    printf("error: tls_zero = %d, expected %d\n", tls_zero, expected_zero);
    return 1;
  }
  return 0;
}

int main(void) {
  if (check_tls(0, 0))
    return 1;

  mutate_tls();
  if (check_tls(3, 7))
    return 1;

  mutate_tls();
  if (check_tls(6, 14))
    return 1;

  return 0;
}
