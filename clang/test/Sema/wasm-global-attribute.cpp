// RUN: %clang_cc1 -triple wasm32-unknown-unknown-wasm -target-feature +reference-types -std=c++17 -Wno-unevaluated-expression -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple wasm64-unknown-unknown-wasm -target-feature +reference-types -std=c++17 -Wno-unevaluated-expression -fsyntax-only -verify %s

int wasm_global_scalar [[clang::wasm_global]];
const int wasm_global_const [[clang::wasm_global]] = 0;
int *wasm_global_pointer [[clang::wasm_global]];
bool wasm_global_bool [[clang::wasm_global]];
long long wasm_global_integer [[clang::wasm_global]];
unsigned _BitInt(64) wasm_global_bitint [[clang::wasm_global]];
float wasm_global_float [[clang::wasm_global]];
double wasm_global_double [[clang::wasm_global]];
enum class ScalarEnum { Zero };
ScalarEnum wasm_global_enum [[clang::wasm_global]];
thread_local int wasm_global_tls [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute cannot be applied to a thread-local variable}}
__thread int wasm_global_gnu_tls [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute cannot be applied to a thread-local variable}}

struct Record { int value; };
using MemberFunction = void (Record::*)();
using MemberData = int Record::*;
_Complex double wasm_global_complex [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute does not support type}}
MemberFunction wasm_global_member_function [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute does not support type}}
MemberData wasm_global_member_data [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute does not support type}}
long double wasm_global_long_double [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute does not support type}}
__fp16 wasm_global_half [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute does not support type}}
unsigned _BitInt(65) wasm_global_wide_bitint [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute does not support type}}
__int128 wasm_global_int128 [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute does not support type}}
__externref_t wasm_global_externref [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute does not support type}}

auto wasm_global_auto [[clang::wasm_global]] = 0;
auto wasm_global_auto_pointer [[clang::wasm_global]] = static_cast<int *>(nullptr);
decltype(auto) wasm_global_decltype_auto [[clang::wasm_global]] = 0;
auto wasm_global_auto_record [[clang::wasm_global]] = Record{}; // expected-error {{'wasm_global' attribute requires a scalar type}}
auto wasm_global_auto_wide [[clang::wasm_global]] = (__int128)0; // expected-error {{'wasm_global' attribute does not support type}}

int wasm_global_converted_zero [[clang::wasm_global]] = static_cast<int>(0.5);
extern int wasm_global_nonzero [[clang::wasm_global]];
auto wasm_global_nonzero = 1; // expected-error {{nonzero constant initializer is not supported for a WebAssembly global}}
float wasm_global_negative_zero [[clang::wasm_global]] = -0.0f; // expected-error {{nonzero constant initializer is not supported for a WebAssembly global}}

int wasm_global_duplicate [[clang::wasm_global, clang::wasm_global]];
extern int wasm_global_late; // expected-note {{previous declaration is here}}
int wasm_global_late [[clang::wasm_global]]; // expected-error {{attribute does not appear on the first declaration}}
extern int wasm_global_redeclared_tls [[clang::wasm_global]];
thread_local int wasm_global_redeclared_tls; // expected-error {{'wasm_global' attribute cannot be applied to a thread-local variable}}

static_assert(__is_same(decltype(wasm_global_scalar), int));
static_assert(__is_same(decltype((wasm_global_scalar)), int));
static_assert(__is_same(decltype(wasm_global_scalar = 0.0), int));
static_assert(__is_same(decltype(++wasm_global_scalar), int));

template <class T>
T wasm_global_template [[clang::wasm_global]] = T{}; // expected-error {{'wasm_global' attribute requires a scalar type}} expected-error {{'wasm_global' attribute does not support type}}
int read_wasm_global_template() { return wasm_global_template<int>; }
Record instantiate_record = wasm_global_template<Record>; // expected-note {{in instantiation of variable template specialization}}
auto instantiate_wide = wasm_global_template<__int128>; // expected-note {{in instantiation of variable template specialization}}

template <int Value>
int wasm_global_initialized [[clang::wasm_global]] = Value; // expected-error {{nonzero constant initializer is not supported for a WebAssembly global}}
int instantiate_nonzero = wasm_global_initialized<1>; // expected-note {{in instantiation of variable template specialization}}

template <class T>
struct ClassGlobal {
  static T value [[clang::wasm_global]]; // expected-error {{'wasm_global' attribute requires a scalar type}}
};
int read_class_global() { return ClassGlobal<int>::value; }
Record instantiate_class_record = ClassGlobal<Record>::value; // expected-note {{in instantiation of template class}}

template <int Value> struct ValueArgument {};
ValueArgument<wasm_global_const> value_argument;

template <class T> struct Deduced {};
template <class T> Deduced<T> deduce(T);
static_assert(__is_same(decltype(deduce(wasm_global_scalar)), Deduced<int>));

template <class T> T &&forward_reference(T &&value);

namespace std {
template <class T> struct remove_reference { using type = T; };
template <class T> struct remove_reference<T &> { using type = T; };
template <class T> struct remove_reference<T &&> { using type = T; };
template <class T>
constexpr typename remove_reference<T>::type &&move(T &&value) noexcept;
}

void wasm_global_address_test() {
  auto pointer = &wasm_global_scalar; // expected-error {{cannot take the address of a WebAssembly global}}
  auto builtin_pointer = __builtin_addressof(wasm_global_scalar); // expected-error {{cannot take the address of a WebAssembly global}}
  int &reference = wasm_global_scalar; // expected-error {{cannot bind a non-const lvalue reference to a WebAssembly global}}
  const int &const_reference = wasm_global_scalar;
  int &&rvalue_reference = wasm_global_scalar;
  int &&xvalue_reference = static_cast<int &&>(wasm_global_scalar);
  int moved_value = std::move(wasm_global_scalar);
  int forwarded_value = forward_reference(wasm_global_scalar);

  ClassGlobal<int> object;
  auto member_pointer = &object.value; // expected-error {{cannot take the address of a WebAssembly global}}
  const int &member_reference = object.value;
  ++wasm_global_bool; // expected-error {{ISO C++17 does not allow incrementing expression of type bool}}

  auto copied_pointer_value = wasm_global_pointer;
  auto pointee_pointer = &*wasm_global_pointer;
  auto &pointee_reference = *wasm_global_pointer;
  int ordinary = wasm_global_scalar;
  auto ordinary_pointer = &ordinary;
  auto &ordinary_reference = ordinary;
  int unsequenced = wasm_global_scalar++ + wasm_global_scalar; // expected-warning {{unsequenced modification and access to 'wasm_global_scalar'}}
}