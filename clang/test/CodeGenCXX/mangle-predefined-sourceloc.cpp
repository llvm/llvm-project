// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s

// __builtin_FILE() and friends are mangled as calls to the builtin, and
// __func__ and friends as references to an internal-linkage variable of
// that name, like GCC does. Expressions that differ only in which builtin
// they use must not be treated as equivalent.

template <typename T> constexpr T val() { return T(); }

// CHECK-LABEL: define weak_odr {{.*}} @_Z4fileIiEDTcmcl3valIT_EEclL_Z14__builtin_FILEEEES0_(
template <typename T> decltype(val<T>(), __builtin_FILE()) file(T) { return 0; }
template const char *file(int);

// CHECK-LABEL: define weak_odr {{.*}} @_Z8filenameIiEDTcmcl3valIT_EEclL_Z19__builtin_FILE_NAMEEEES0_(
template <typename T> decltype(val<T>(), __builtin_FILE_NAME()) filename(T) { return 0; }
template const char *filename(int);

// CHECK-LABEL: define weak_odr {{.*}} @_Z4lineIiEDTplcl3valIT_EEclL_Z14__builtin_LINEEEES0_(
template <typename T> decltype(val<T>() + __builtin_LINE()) line(T) { return 0; }
template unsigned line(int);

// CHECK-LABEL: define weak_odr {{.*}} @_Z6columnIiEDTplcl3valIT_EEclL_Z16__builtin_COLUMNEEES0_(
template <typename T> decltype(val<T>() + __builtin_COLUMN()) column(T) { return 0; }
template unsigned column(int);

// CHECK-LABEL: define weak_odr {{.*}} @_Z4funcIiEDTcmcmcl3valIT_EEL_ZL8__func__ELi0EES0_(
template <typename T> decltype(val<T>(), __func__, 0) func(T) { return 0; }
template int func(int);

// CHECK-LABEL: define weak_odr {{.*}} @_Z8FUNCTIONIiEDTcmcmcl3valIT_EEL_ZL12__FUNCTION__ELi0EES0_(
template <typename T> decltype(val<T>(), __FUNCTION__, 0) FUNCTION(T) { return 0; }
template int FUNCTION(int);

// CHECK-LABEL: define weak_odr {{.*}} @_Z6prettyIiEDTcmcmcl3valIT_EEL_ZL19__PRETTY_FUNCTION__ELi0EES0_(
template <typename T> decltype(val<T>(), __PRETTY_FUNCTION__, 0) pretty(T) { return 0; }
template int pretty(int);

struct S {
  template <typename T>
  decltype(val<T>(), __PRETTY_FUNCTION__, __builtin_FILE()) m(T);
};
// CHECK-LABEL: define weak_odr {{.*}} @_ZN1S1mIiEEDTcmcmcl3valIT_EEL_ZL19__PRETTY_FUNCTION__EclL_Z14__builtin_FILEEEES1_(
template <typename T>
decltype(val<T>(), __PRETTY_FUNCTION__, __builtin_FILE()) S::m(T) { return 0; }
template const char *S::m(int);

// The shape of glibc's C++26 variadic assert.
extern "C" void __assert_fail(const char *, const char *, unsigned,
                              const char *) noexcept __attribute__((noreturn));
#define my_assert(...)                                                         \
  (static_cast<bool>(__VA_ARGS__)                                              \
       ? void(0)                                                               \
       : __assert_fail(#__VA_ARGS__, __builtin_FILE(), __builtin_LINE(),       \
                       __PRETTY_FUNCTION__))

// CHECK-LABEL: define weak_odr {{.*}} @_Z12assert_worksIiEDTcmquscbcl3valIT_EEcvvLi0EclL_Z13__assert_failEL{{.*}}EclL_Z14__builtin_FILEEEclL_Z14__builtin_LINEEEL_ZL19__PRETTY_FUNCTION__EELb0EEi(
template <typename T>
decltype((my_assert(val<T>()), false)) assert_works(int) { return true; }
template bool assert_works<int>(int);
