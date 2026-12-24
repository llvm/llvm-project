// RUN: %check_clang_tidy -expect-clang-tidy-error %s bugprone-implicit-widening-of-multiplication-result %t

namespace ns {

enum Base : int {
  A = 1,
  B = 2,
  C = 4,
};

constexpr Base operator|(Base Lhs, Base Rhs) {
  return static_cast<Base>(static_cast<unsigned long long>(Lhs) |
                           static_cast<unsigned long long>(Rhs));
}

enum class Flags : uint64_t {
  // CHECK-MESSAGES: [[@LINE-1]]:20: error: unknown type name 'uint64_t' [clang-diagnostic-error]
  kCombined = A | B | C,
};

} // namespace ns
