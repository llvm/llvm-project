// RUN: %check_clang_tidy -std=c++20-or-later %s bugprone-unique-ptr-non-virtual-destructor %t
#include <memory>

namespace std {
struct destroying_delete_t {};
} // namespace std

struct Base {
  void operator delete(Base *, std::destroying_delete_t);
};
struct Derived : Base {};
struct MoreDerived : Derived {};

struct RegularBase {};
struct RegularDerived : RegularBase {};

void destroyingDelete() {
  std::unique_ptr<Base> Ptr = std::make_unique<Derived>();
  std::unique_ptr<Derived> Inherited = std::make_unique<MoreDerived>();
  std::unique_ptr<RegularBase> Unsafe = std::make_unique<RegularDerived>();
  // CHECK-MESSAGES: :[[@LINE-1]]:41: warning: 'RegularDerived' may be deleted
}
