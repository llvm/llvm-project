// RUN: %check_clang_tidy %s abseil-unchecked-statusor-access %t

namespace absl {
template <typename T>
class StatusOr {
public:
  bool ok() const;
  T &operator*() &;
};
} // namespace absl

struct Other {};
int f(absl::StatusOr<int> x, Other) { return x.ok() ? *x : 0; }
// CHECK-FIXES: int f(absl::StatusOr<int> x, Other) { return x.ok() ? *x : 0; }
