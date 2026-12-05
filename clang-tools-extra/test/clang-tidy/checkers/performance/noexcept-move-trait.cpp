// RUN: %check_clang_tidy %s performance-noexcept-move-trait %t -- -- -fexceptions

namespace std {
template <typename T>
struct is_nothrow_move_constructible {
  static constexpr bool value = __is_nothrow_constructible(T, __add_rvalue_reference(T));
};

template <typename T>
constexpr bool is_nothrow_move_constructible_v =
    is_nothrow_move_constructible<T>::value;

template <typename T>
T &&move_if_noexcept(T &x) noexcept;
} // namespace std

struct GoodNoexcept {
  GoodNoexcept(GoodNoexcept &&) noexcept {}
};

struct BadMove {
  BadMove(BadMove &&) {}
};

struct DeletedMove {
  DeletedMove(DeletedMove &&) = delete;
};

// Triggers the trait specialization for BadMove; must warn.
bool kBad = std::is_nothrow_move_constructible<BadMove>::value;
// CHECK-MESSAGES: :[[@LINE-1]]:13: warning: 'std::is_nothrow_move_constructible' is instantiated for 'BadMove' whose move constructor is not 'noexcept'; standard-library code will fall back to copying [performance-noexcept-move-trait]
// CHECK-MESSAGES: :22:3: note: move constructor declared here

bool kBadV = std::is_nothrow_move_constructible_v<BadMove>;
// CHECK-MESSAGES: :[[@LINE-1]]:19: warning: 'std::is_nothrow_move_constructible_v' is instantiated for 'BadMove' whose move constructor is not 'noexcept'; standard-library code will fall back to copying [performance-noexcept-move-trait]
// CHECK-MESSAGES: :22:3: note: move constructor declared here

// GoodNoexcept must not warn.
bool kGood = std::is_nothrow_move_constructible<GoodNoexcept>::value;

// Deleted move: must not warn.
bool kDel = std::is_nothrow_move_constructible<DeletedMove>::value;

void useMoveIfNoexcept(BadMove &b) {
  (void)std::move_if_noexcept(b);
  // CHECK-MESSAGES: :[[@LINE-1]]:9: warning: 'std::move_if_noexcept' is instantiated for 'BadMove' whose move constructor is not 'noexcept'; standard-library code will fall back to copying [performance-noexcept-move-trait]
  // CHECK-MESSAGES: :22:3: note: move constructor declared here
}

void useMoveIfNoexceptGood(GoodNoexcept &g) {
  (void)std::move_if_noexcept(g);
}
