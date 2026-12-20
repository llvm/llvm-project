// RUN: %check_clang_tidy -std=c++23-or-later %s bugprone-std-exception-baseclass %t -- -- -fcxx-exceptions

namespace std {
constexpr bool is_constant_evaluated() noexcept {
  return __builtin_is_constant_evaluated();
}
}

consteval int immediate(int x) {
  if (x < 0)
    throw 1;
  return x;
}

constexpr int check(int x) {
  if (std::is_constant_evaluated()) {
    if (x < 0)
      throw 2;
    auto runtime = [] { throw 3; };
    // CHECK-MESSAGES: [[@LINE-1]]:31: warning: throwing an exception
  } else {
    throw 4;
    // CHECK-MESSAGES: [[@LINE-1]]:11: warning: throwing an exception
  }

  if (!std::is_constant_evaluated())
    throw 5;
    // CHECK-MESSAGES: [[@LINE-1]]:11: warning: throwing an exception
  else if (x < 0)
    throw 6;

  if consteval {
    if (x < 0)
      throw 7;
  } else {
    throw 8;
    // CHECK-MESSAGES: [[@LINE-1]]:11: warning: throwing an exception
  }
  return x;
}
