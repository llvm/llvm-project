// RUN: %check_clang_tidy -std=c++11-or-later %s bugprone-exception-escape %t -- \
// RUN:     -config="{CheckOptions: {bugprone-exception-escape.IgnoreBadAlloc: false}}" \
// RUN:     -- -fexceptions

namespace std {
using size_t = decltype(sizeof(0));
class exception {};
class bad_alloc : public exception {};
struct nothrow_t {};
extern const nothrow_t nothrow;
} // namespace std

void *operator new(std::size_t, const std::nothrow_t &) noexcept;
void *operator new(std::size_t, void *) noexcept;

// CHECK-MESSAGES: :[[@LINE+1]]:6: warning: an exception may be thrown in function 'plain_new' which should not throw exceptions [bugprone-exception-escape]
void plain_new() noexcept { new int; }

void nothrow_new() noexcept { new (std::nothrow) int; }

void placement_new() noexcept {
  alignas(int) char buf[sizeof(int)];
  new (buf) int;
}

void caught_bad_alloc() noexcept {
  try { new int; } catch (const std::bad_alloc &) {}
}

void caught_all() noexcept {
  try { new int; } catch (...) {}
}

// CHECK-MESSAGES: :[[@LINE+1]]:6: warning: an exception may be thrown in function 'wrong_catch' which should not throw exceptions [bugprone-exception-escape]
void wrong_catch() noexcept {
  try { new int; } catch (int) {}
}

struct S {
  // CHECK-MESSAGES: :[[@LINE+1]]:3: warning: an exception may be thrown in function '~S' which should not throw exceptions [bugprone-exception-escape]
  ~S() { new int; }
};