// RUN: %check_clang_tidy -std=c++11-or-later %s performance-unnecessary-const-ref-param %t

// The default value of ValueTypes.

namespace std {
template <typename CharT> struct char_traits;
template <typename CharT, typename Traits = char_traits<CharT>>
class basic_string_view {
public:
  const CharT *data() const;
  unsigned long size() const;
};
using string_view = basic_string_view<char>;
using wstring_view = basic_string_view<wchar_t>;

template <typename T, unsigned long Extent = static_cast<unsigned long>(-1)>
class span {
public:
  T *data() const;
  unsigned long size() const;
};

template <typename CharT> class basic_string {};
using string = basic_string<char>;
} // namespace std

void positiveStringView(const std::string_view &S) {}
// CHECK-MESSAGES: :[[@LINE-1]]:49: warning: the parameter 'S' of type 'std::string_view' (aka 'basic_string_view<char>') is cheap to copy; consider passing it by value instead of by const reference [performance-unnecessary-const-ref-param]
// CHECK-FIXES: void positiveStringView(std::string_view S) {}

void positiveWideStringView(const std::wstring_view &S) {}
// CHECK-MESSAGES: :[[@LINE-1]]:54: warning: the parameter 'S' of type 'std::wstring_view'
// CHECK-FIXES: void positiveWideStringView(std::wstring_view S) {}

void positiveBasicStringView(const std::basic_string_view<char16_t> &S) {}
// CHECK-MESSAGES: :[[@LINE-1]]:70: warning: the parameter 'S' of type 'std::basic_string_view<char16_t>'
// CHECK-FIXES: void positiveBasicStringView(std::basic_string_view<char16_t> S) {}

void positiveSpan(const std::span<const int> &S) {}
// CHECK-MESSAGES: :[[@LINE-1]]:47: warning: the parameter 'S' of type 'std::span<const int>'
// CHECK-FIXES: void positiveSpan(std::span<const int> S) {}

void positiveFixedSpan(const std::span<int, 4> &S) {}
// CHECK-MESSAGES: :[[@LINE-1]]:49: warning: the parameter 'S' of type 'std::span<int, 4>'
// CHECK-FIXES: void positiveFixedSpan(std::span<int, 4> S) {}

using StringView = std::string_view;
void positiveUserAlias(const StringView &S) {}
// CHECK-MESSAGES: :[[@LINE-1]]:42: warning: the parameter 'S' of type 'StringView'
// CHECK-FIXES: void positiveUserAlias(StringView S) {}

template <typename T> void positiveDependentSpan(const std::span<T> &S) {}
// CHECK-MESSAGES: :[[@LINE-1]]:70: warning: the parameter 'S' of type 'std::span<T>'
// CHECK-FIXES: template <typename T> void positiveDependentSpan(std::span<T> S) {}

void negativeString(const std::string &S) {}
void negativeInt(const int &I) {}
namespace other {
struct span {};
struct string_view {};
} // namespace other
void negativeOtherSpan(const other::span &S) {}
void negativeOtherStringView(const other::string_view &S) {}
