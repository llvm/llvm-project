// RUN: %check_clang_tidy %s abseil-unchecked-statusor-access %t

namespace absl {
inline namespace lts {
class Status {
public:
  bool ok() const;
};
template <typename T>
class StatusOr {
public:
  bool ok() const;
  T &operator*() &;
};
} // namespace lts
} // namespace absl

int f(absl::StatusOr<int> x) { return *x; }
// CHECK-MESSAGES: :[[@LINE-1]]:39: warning: unchecked access to 'absl::StatusOr' value
