// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef _LIBCPP___FUNCTIONAL_COPYABLE_FUNCTION_H
#define _LIBCPP___FUNCTIONAL_COPYABLE_FUNCTION_H

#include <__assert>
#include <__config>
#include <__cstddef/max_align_t.h>
#include <__cstddef/byte.h>
#include <__cstddef/nullptr_t.h>
#include <__type_traits/conditional.h>
#include <__type_traits/decay.h>
#include <__type_traits/integral_constant.h>
#include <__type_traits/invoke.h>
#include <__type_traits/is_constructible.h>
#include <__type_traits/is_destructible.h>
#include <__type_traits/is_function.h>
#include <__type_traits/is_member_pointer.h>
#include <__type_traits/is_nothrow_constructible.h>
#include <__type_traits/is_pointer.h>
#include <__type_traits/is_same.h>
#include <__type_traits/remove_pointer.h>
#include <__type_traits/remove_cvref.h>
#include <__utility/in_place.h>
#include <__utility/forward.h>
#include <__utility/move.h>
#include <__new/launder.h>
#include <initializer_list>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD
#if _LIBCPP_STD_VER >= 26

template <class... _ArgTypes>
class copyable_function;

namespace __cf_impl {
template <class _Tp, bool _Const, int _Ref>
struct __add_cv_ref;

template <class _Tp, bool _Const>
struct __add_cv_ref<_Tp, _Const, 0> {
  using __type _LIBCPP_NODEBUG = std::conditional_t<_Const, const _Tp, _Tp>;
};

template <class _Tp, bool _Const>
struct __add_cv_ref<_Tp, _Const, 1> {
  using __type _LIBCPP_NODEBUG = std::conditional_t<_Const, const _Tp&, _Tp&>;
};

template <class _Tp, bool _Const>
struct __add_cv_ref<_Tp, _Const, 2> {
  using __type _LIBCPP_NODEBUG = std::conditional_t<_Const, const _Tp&&, _Tp&&>;
};

template <class _Tp, bool _Const, int _Ref>
using __add_cv_ref_t _LIBCPP_NODEBUG = __add_cv_ref<_Tp, _Const, _Ref>::__type;

template <class>
struct __is_in_place: std::false_type {};

template <class _Tp>
struct __is_in_place<std::in_place_type_t<_Tp>>: std::true_type {};

template <class _Tp>
inline constexpr bool __is_in_place_v _LIBCPP_NODEBUG = __is_in_place<std::remove_cvref_t<_Tp>>::value;

template <class _Tp>
inline constexpr bool __is_nullable_v _LIBCPP_NODEBUG =
    (std::is_pointer_v<_Tp> && std::is_function_v<std::remove_pointer_t<_Tp>>) || std::is_member_pointer_v<_Tp>;

template <class _Tp>
_LIBCPP_HIDE_FROM_ABI bool __is_null(const _Tp& __value) noexcept {
  if constexpr (__is_nullable_v<_Tp>) {
    return __value == nullptr;
  } else {
    return false;
  }
}

template <class>
struct __is_copyable_function: std::false_type {};

template <class... _ArgTypes>
struct __is_copyable_function<copyable_function<_ArgTypes...>>: std::true_type {};

template <class _Tp>
inline constexpr bool __is_copyable_function_v _LIBCPP_NODEBUG =
    __is_copyable_function<std::remove_cvref_t<_Tp>>::value;

inline constexpr auto __buffer_size = 3ULL * sizeof(void*);

union __storage {
  void* __ptr;
  alignas(std::max_align_t) std::byte __buf[__buffer_size];
};

template <class _StorageType, class _InvokeType>
struct __policy {
  void (*__copy_fn)(_StorageType&, const _StorageType&);

  void (*__move_fn)(_StorageType&, _StorageType&) noexcept;

  void (*__destroy_fn)(_StorageType&) noexcept;

  _InvokeType __invoke_fn;
};

template <bool _Const>
using __storage_cref_t _LIBCPP_NODEBUG = std::conditional_t<_Const, const __storage&, __storage&>;

template <class _Rp, bool _Const, bool _Noexcept, class... _ArgTypes>
using __invoke_t _LIBCPP_NODEBUG = _Rp (*)(__storage_cref_t<_Const>, _ArgTypes&&...) noexcept(_Noexcept);

template <class _Rp, bool _Const, bool _Noexcept, class... _ArgTypes>
using __policy_t _LIBCPP_NODEBUG = __policy<__storage, __invoke_t<_Rp, _Const, _Noexcept, _ArgTypes...>>;

template <class _Tp>
_LIBCPP_HIDE_FROM_ABI constexpr bool __is_enable_sbo( ) noexcept {
  return sizeof(_Tp) <= sizeof (__storage::__buf) && alignof(_Tp) <= alignof(__storage) &&
      std::is_nothrow_move_constructible_v<_Tp> && std::is_nothrow_destructible_v<_Tp>;
}

template <class _Tp>
_LIBCPP_HIDE_FROM_ABI _Tp* __target(__storage& __s) noexcept {
  if constexpr (__is_enable_sbo<_Tp>( )) {
    return std::launder(reinterpret_cast<_Tp*>(__s.__buf));
  } else {
    return static_cast<_Tp*>(__s.__ptr);
  }
}

template <class _Tp>
_LIBCPP_HIDE_FROM_ABI const _Tp* __target(const __storage& __s) noexcept {
  if constexpr (__is_enable_sbo<_Tp>( )) {
    return std::launder(reinterpret_cast<const _Tp*>(__s.__buf));
  } else {
    return static_cast<const _Tp*>(__s.__ptr);
  }
}

template <class _Tp, class... _Args>
_LIBCPP_HIDE_FROM_ABI void __emplace(__storage& __s, _Args&&... __a) {
  if constexpr (__is_enable_sbo<_Tp>( )) {
    ::new(static_cast<void*>(__s.__buf)) _Tp(std::forward<_Args>(__a)...);
  } else {
    __s.__ptr = new _Tp(std::forward<_Args>(__a)...);
  }
}

template <class _Tp>
_LIBCPP_HIDE_FROM_ABI void __copy(__storage& __dst, const __storage& __src) {
  if constexpr (__is_enable_sbo<_Tp>( )) {
    ::new(static_cast<void*>(__dst.__buf)) _Tp(*__target<_Tp>(__src));
  } else {
    __dst.__ptr = new _Tp(*__target<_Tp>(__src));
  }
}

template <class _Tp>
_LIBCPP_HIDE_FROM_ABI void __destroy(__storage& __s) noexcept {
  if constexpr (__is_enable_sbo<_Tp>( )) {
    __target<_Tp>(__s)->~_Tp( );
  } else {
    delete __target<_Tp>(__s);
  }
}

template <class _Tp>
_LIBCPP_HIDE_FROM_ABI void __move(__storage& __dst, __storage& __src) noexcept {
  if constexpr (__is_enable_sbo<_Tp>( )) {
    ::new(static_cast<void*>(__dst.__buf)) _Tp(std::move(*__target<_Tp>(__src)));
    __target<_Tp>(__src)->~_Tp( );
  } else {
    __dst.__ptr = __src.__ptr;
  }
}

template <class _Tp, class _Rp, bool _Const, int _Ref, bool _Noexcept, class... _ArgTypes>
_LIBCPP_HIDE_FROM_ABI _Rp __invoke(__storage_cref_t<_Const> __s, _ArgTypes&&... __args) noexcept(_Noexcept) {
  using _Fn = __add_cv_ref_t<_Tp, _Const, _Ref == 2 ? 2 : 1>;
  return std::__invoke_r<_Rp>(static_cast<_Fn>(*__target<_Tp>(__s)), std::forward<_ArgTypes>(__args)...);
}

template <class _Tp, class _Rp, bool _Const, int _Ref, bool _Noexcept, class... _ArgTypes>
_LIBCPP_HIDE_FROM_ABI const __policy_t<_Rp, _Const, _Noexcept, _ArgTypes...>* __get_policy( ) noexcept {
  using _Policy = __policy_t<_Rp, _Const, _Noexcept, _ArgTypes...>;
  static const _Policy __p = {
    &__copy<_Tp>,
    &__move<_Tp>,
    &__destroy<_Tp>,
    &__invoke<_Tp, _Rp, _Const, _Ref, _Noexcept, _ArgTypes...>
  };
  return &__p;
}

template <class _Tp, class _Rp, bool _Const, int _Ref, bool _Noexcept, class... _ArgTypes>
_LIBCPP_HIDE_FROM_ABI constexpr bool __is_callable( ) noexcept {
  using _Fn1 = __add_cv_ref_t<_Tp, _Const, _Ref>;
  using _Fn2 = __add_cv_ref_t<_Tp, _Const, _Ref == 2 ? 2 : 1>;
  if constexpr (_Noexcept) {
    return std::is_nothrow_invocable_r_v<_Rp, _Fn1, _ArgTypes...> &&
           std::is_nothrow_invocable_r_v<_Rp, _Fn2, _ArgTypes...>;
  } else {
    return std::is_invocable_r_v<_Rp, _Fn1, _ArgTypes...> &&
           std::is_invocable_r_v<_Rp, _Fn2, _ArgTypes...>;
  }
}

template <class _Fp, class _Self, class _Rp, bool _Const, int _Ref,bool _Noexcept, class... _ArgTypes>
concept __constructor_constraint = (!std::is_same_v<std::remove_cvref_t<_Fp>, _Self>) &&
                                   (!__is_in_place_v<_Fp>) &&
    __is_callable<std::decay_t<_Fp>, _Rp, _Const, _Ref, _Noexcept, _ArgTypes...>( );

template <class _Tp, class _Rp, bool _Const, int _Ref, bool _Noexcept, class... _ArgTypes>
concept __in_place_constraint = __is_callable<std::decay_t<_Tp>, _Rp, _Const, _Ref, _Noexcept, _ArgTypes...>( );

template <class...>
struct __type_list {};

template <class _Tp, class _Ls>
struct __is_constructible_from_list;

template <class _Tp, class... _Args>
struct __is_constructible_from_list<_Tp, __type_list<_Args...>>
    : std::is_constructible<_Tp, _Args...> {};

template <class _Tp, class _Up, class _Ls>
struct __is_initlist_constructible_from_list;

template <class _Tp, class _Up, class... _Args>
struct __is_initlist_constructible_from_list<_Tp, _Up, __type_list<_Args...>>
    : std::is_constructible<_Tp, std::initializer_list<_Up>&, _Args...> {};

template <class _Tp, class _Ls, class _Rp, bool _Const, int _Ref, bool _Noexcept, class... _ArgTypes>
concept __is_inplace_construct =
    __is_constructible_from_list<std::decay_t<_Tp>, _Ls>::value &&
    __in_place_constraint<_Tp, _Rp, _Const, _Ref, _Noexcept, _ArgTypes...>;

template <class _Tp, class _Up, class _Ls, class _Rp, bool _Const, int _Ref, bool _Noexcept, class... _ArgTypes>
concept __is_initlist_construct =
    __is_initlist_constructible_from_list<std::decay_t<_Tp>, _Up, _Ls>::value &&
    __in_place_constraint<_Tp, _Rp, _Const, _Ref, _Noexcept, _ArgTypes...>;

template <class _Tp>
_LIBCPP_HIDE_FROM_ABI void __swap(const _Tp*& __policy1, __storage& __s1, const _Tp*& __policy2, __storage& __s2) noexcept {
  if (&__s1 == &__s2) {
    return;
  }
  const auto* __policy1_ref = __policy1;
  const auto* __policy2_ref = __policy2;
  __storage __st;
  if (__policy1_ref) {
    __policy1_ref->__move_fn(__st, __s1);
  }
  if (__policy2_ref) {
    __policy2_ref->__move_fn(__s1, __s2);
  }
  if (__policy1_ref) {
    __policy1_ref->__move_fn(__s2, __st);
  }
  __policy1 = __policy2_ref;
  __policy2 = __policy1_ref;
}
} //__copyable_function

template <class _Rp, class... _ArgTypes, bool _Noexcept>
class copyable_function<_Rp(_ArgTypes...) noexcept(_Noexcept)> {
  using __storage      _LIBCPP_NODEBUG = __cf_impl::__storage;
  using __storage_cref _LIBCPP_NODEBUG = __cf_impl::__storage_cref_t<false>;
  using __invoke_type  _LIBCPP_NODEBUG = __cf_impl::__invoke_t<_Rp, false, _Noexcept, _ArgTypes...>;
  using __policy       _LIBCPP_NODEBUG = __cf_impl::__policy_t<_Rp, false, _Noexcept, _ArgTypes...>;

  const __policy* __policy_ = nullptr;
  __storage __storage_{};

  template <class _Tp>
  _LIBCPP_HIDE_FROM_ABI static const __policy* __policy_for( ) noexcept {
    return __cf_impl::__get_policy<_Tp, _Rp, false, 0, _Noexcept, _ArgTypes...>( );
  }

public:
  using result_type = _Rp;

  _LIBCPP_HIDE_FROM_ABI copyable_function( ) noexcept = default;

  _LIBCPP_HIDE_FROM_ABI copyable_function(nullptr_t) noexcept
      : copyable_function( ) {}

  _LIBCPP_HIDE_FROM_ABI copyable_function(const copyable_function& __other)
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__copy_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
    }
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function(copyable_function&& __other) noexcept
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__move_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
      __other.__policy_ = nullptr;
    }
  }

  template <class _Fp>
    requires __cf_impl::__constructor_constraint<_Fp, copyable_function, _Rp, false, 0, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI copyable_function(_Fp&& __f) {
    using __T = std::decay_t<_Fp>;
    static_assert(std::is_constructible_v<__T, _Fp>);
    static_assert(std::is_copy_constructible_v<__T>);
    if constexpr (__cf_impl::__is_copyable_function_v<__T>) {
      if (!__f)
        return;
    } else if constexpr (__cf_impl::__is_nullable_v<__T>) {
      if (__cf_impl::__is_null(static_cast<__T>(std::forward<_Fp>(__f)))) {
        return;
      }
    }
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Fp>(__f));
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class... _Args>
    requires __cf_impl::__is_inplace_construct<_Tp, __cf_impl::__type_list<_Args...>, _Rp, false, 0, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class _Up, class... _Args>
    requires __cf_impl::__is_initlist_construct<_Tp, _Up, __cf_impl::__type_list<_Args...>, _Rp, false, 0, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, std::initializer_list<_Up> __il, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, __il, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  _LIBCPP_HIDE_FROM_ABI ~copyable_function( ) {
    if (__policy_)
      __policy_->__destroy_fn(__storage_);
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(const copyable_function& __other) {
    copyable_function(__other).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(copyable_function&& __other) {
    copyable_function(std::move(__other)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(nullptr_t) noexcept {
    if (__policy_) {
      __policy_->__destroy_fn(__storage_);
      __policy_ = nullptr;
    }
    return *this;
  }

  template <class _Fp>
  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(_Fp&& __f) {
    copyable_function(std::forward<_Fp>(__f)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI explicit operator bool( ) const noexcept {
    return __policy_ != nullptr;
  }

  _LIBCPP_HIDE_FROM_ABI _Rp operator()(_ArgTypes... __args) noexcept(_Noexcept) {
    _LIBCPP_ASSERT_NON_NULL(__policy_ != nullptr, "copyable_function called with no target");
    return __policy_->__invoke_fn(__storage_, std::forward<_ArgTypes>(__args)...);
  }

  _LIBCPP_HIDE_FROM_ABI void swap(copyable_function& __other) noexcept {
    __cf_impl::__swap(__policy_, __storage_, __other.__policy_, __other.__storage_);
  }

  friend void swap(copyable_function& __a, copyable_function& __b) noexcept {
    __a.swap(__b);
  }

  friend bool operator==(const copyable_function& __f, nullptr_t) noexcept {
    return __f.__policy_ == nullptr;
  }
};

template <class _Rp, class... _ArgTypes, bool _Noexcept>
class copyable_function<_Rp(_ArgTypes...) const noexcept(_Noexcept)> {
  using __storage      _LIBCPP_NODEBUG = __cf_impl::__storage;
  using __storage_cref _LIBCPP_NODEBUG = __cf_impl::__storage_cref_t<true>;
  using __invoke_type  _LIBCPP_NODEBUG = __cf_impl::__invoke_t<_Rp, true, _Noexcept, _ArgTypes...>;
  using __policy       _LIBCPP_NODEBUG = __cf_impl::__policy_t<_Rp, true, _Noexcept, _ArgTypes...>;

  const __policy* __policy_ = nullptr;
  __storage __storage_{};

  template <class _Tp>
  _LIBCPP_HIDE_FROM_ABI static const __policy* __policy_for( ) noexcept {
    return __cf_impl::__get_policy<_Tp, _Rp, true, 0, _Noexcept, _ArgTypes...>( );
  }

public:
  using result_type = _Rp;

  _LIBCPP_HIDE_FROM_ABI copyable_function( ) noexcept = default;

  _LIBCPP_HIDE_FROM_ABI copyable_function(nullptr_t) noexcept
      : copyable_function( ) {}

  _LIBCPP_HIDE_FROM_ABI copyable_function(const copyable_function& __other)
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__copy_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
    }
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function(copyable_function&& __other) noexcept
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__move_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
      __other.__policy_ = nullptr;
    }
  }

  template <class _Fp>
    requires __cf_impl::__constructor_constraint<_Fp, copyable_function, _Rp, true, 0, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI copyable_function(_Fp&& __f) {
    using __T = std::decay_t<_Fp>;
    static_assert(std::is_constructible_v<__T, _Fp>);
    static_assert(std::is_copy_constructible_v<__T>);
    if constexpr (__cf_impl::__is_copyable_function_v<__T>) {
      if (!__f) {
        return;
      }
    } else if constexpr (__cf_impl::__is_nullable_v<__T>) {
      if (__cf_impl::__is_null(static_cast<__T>(std::forward<_Fp>(__f)))) {
        return;
      }
    }
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Fp>(__f));
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class... _Args>
    requires __cf_impl::__is_inplace_construct<_Tp, __cf_impl::__type_list<_Args...>, _Rp, true, 0, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class _Up, class... _Args>
    requires __cf_impl::__is_initlist_construct<_Tp, _Up, __cf_impl::__type_list<_Args...>, _Rp, true, 0, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, std::initializer_list<_Up> __il, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, __il, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  _LIBCPP_HIDE_FROM_ABI ~copyable_function( ) {
    if (__policy_)
      __policy_->__destroy_fn(__storage_);
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(const copyable_function& __other) {
    copyable_function(__other).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(copyable_function&& __other) {
    copyable_function(std::move(__other)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(nullptr_t) noexcept {
    if (__policy_) {
      __policy_->__destroy_fn(__storage_);
      __policy_ = nullptr;
    }
    return *this;
  }

  template <class _Fp>
  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(_Fp&& __f) {
    copyable_function(std::forward<_Fp>(__f)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI explicit operator bool( ) const noexcept {
    return __policy_ != nullptr;
  }

  _LIBCPP_HIDE_FROM_ABI _Rp operator()(_ArgTypes... __args) const noexcept(_Noexcept) {
    _LIBCPP_ASSERT_NON_NULL(__policy_ != nullptr, "copyable_function called with no target");
    return __policy_->__invoke_fn(__storage_, std::forward<_ArgTypes>(__args)...);
  }

  _LIBCPP_HIDE_FROM_ABI void swap(copyable_function& __other) noexcept {
    __cf_impl::__swap(__policy_, __storage_, __other.__policy_, __other.__storage_);
  }

  friend void swap(copyable_function& __a, copyable_function& __b) noexcept {
    __a.swap(__b);
  }

  friend bool operator==(const copyable_function& __f, nullptr_t) noexcept {
    return __f.__policy_ == nullptr;
  }
};

template <class _Rp, class... _ArgTypes, bool _Noexcept>
class copyable_function<_Rp(_ArgTypes...) & noexcept(_Noexcept)> {
  using __storage       _LIBCPP_NODEBUG = __cf_impl::__storage;
  using __storage_cref  _LIBCPP_NODEBUG = __cf_impl::__storage_cref_t<false>;
  using __invoke_type   _LIBCPP_NODEBUG = __cf_impl::__invoke_t<_Rp, false, _Noexcept, _ArgTypes...>;
  using __policy        _LIBCPP_NODEBUG = __cf_impl::__policy_t<_Rp, false, _Noexcept, _ArgTypes...>;

  const __policy* __policy_ = nullptr;
  __storage __storage_{};

  template <class _Tp>
  _LIBCPP_HIDE_FROM_ABI static const __policy* __policy_for( ) noexcept {
    return __cf_impl::__get_policy<
      _Tp, _Rp, false, 1, _Noexcept, _ArgTypes...>( );
  }

public:
  using result_type = _Rp;

  _LIBCPP_HIDE_FROM_ABI copyable_function( ) noexcept = default;

  _LIBCPP_HIDE_FROM_ABI copyable_function(nullptr_t) noexcept
      : copyable_function( ) {}

  _LIBCPP_HIDE_FROM_ABI copyable_function(const copyable_function& __other)
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__copy_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
    }
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function(copyable_function&& __other) noexcept
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__move_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
      __other.__policy_ = nullptr;
    }
  }

  template <class _Fp>
    requires __cf_impl::__constructor_constraint<_Fp, copyable_function, _Rp, false, 1, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI copyable_function(_Fp&& __f) {
    using __T = std::decay_t<_Fp>;
    static_assert(std::is_constructible_v<__T, _Fp>);
    static_assert(std::is_copy_constructible_v<__T>);
    if constexpr (__cf_impl::__is_copyable_function_v<__T>) {
      if (!__f) {
        return;
      }
    } else if constexpr (__cf_impl::__is_nullable_v<__T>) {
      if (__cf_impl::__is_null(static_cast<__T>(std::forward<_Fp>(__f)))) {
        return;
      }
    }
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Fp>(__f));
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class... _Args>
    requires __cf_impl::__is_inplace_construct<_Tp, __cf_impl::__type_list<_Args...>, _Rp, false, 1, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(
    std::in_place_type_t<_Tp>, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class _Up, class... _Args>
    requires __cf_impl::__is_initlist_construct<_Tp, _Up, __cf_impl::__type_list<_Args...>, _Rp, false, 1, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, std::initializer_list<_Up> __il, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, __il, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  _LIBCPP_HIDE_FROM_ABI~copyable_function( ) {
    if (__policy_)
      __policy_->__destroy_fn(__storage_);
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(const copyable_function& __other) {
    copyable_function(__other).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(copyable_function&& __other) {
    copyable_function(std::move(__other)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(nullptr_t) noexcept {
    if (__policy_) {
      __policy_->__destroy_fn(__storage_);
      __policy_ = nullptr;
    }
    return *this;
  }

  template <class _Fp>
  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(_Fp&& __f) {
    copyable_function(std::forward<_Fp>(__f)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI explicit operator bool( ) const noexcept {
    return __policy_ != nullptr;
  }

  _LIBCPP_HIDE_FROM_ABI _Rp operator()(_ArgTypes... __args) & noexcept(_Noexcept) {
    _LIBCPP_ASSERT_NON_NULL(__policy_ != nullptr, "copyable_function called with no target");
    return __policy_->__invoke_fn(__storage_, std::forward<_ArgTypes>(__args)...);
  }

  _LIBCPP_HIDE_FROM_ABI void swap(copyable_function& __other) noexcept {
    __cf_impl::__swap(__policy_, __storage_, __other.__policy_, __other.__storage_);
  }

  friend void swap(copyable_function& __a, copyable_function& __b) noexcept {
    __a.swap(__b);
  }

  friend bool operator==(const copyable_function& __f, nullptr_t) noexcept {
    return __f.__policy_ == nullptr;
  }
};

template <class _Rp, class... _ArgTypes, bool _Noexcept>
class copyable_function<_Rp(_ArgTypes...) const & noexcept(_Noexcept)> {
  using __storage      _LIBCPP_NODEBUG = __cf_impl::__storage;
  using __storage_cref _LIBCPP_NODEBUG = __cf_impl::__storage_cref_t<true>;
  using __invoke_type  _LIBCPP_NODEBUG = __cf_impl::__invoke_t<_Rp, true, _Noexcept, _ArgTypes...>;
  using __policy       _LIBCPP_NODEBUG = __cf_impl::__policy_t<_Rp, true, _Noexcept, _ArgTypes...>;

  const __policy* __policy_ = nullptr;
  __storage __storage_{};

  template <class _Tp>
  _LIBCPP_HIDE_FROM_ABI static const __policy* __policy_for( ) noexcept {
    return __cf_impl::__get_policy<_Tp, _Rp, true, 1, _Noexcept, _ArgTypes...>( );
  }

public:
  using result_type = _Rp;

  _LIBCPP_HIDE_FROM_ABI copyable_function( ) noexcept = default;

  _LIBCPP_HIDE_FROM_ABI copyable_function(nullptr_t) noexcept
      : copyable_function( ) {}

  _LIBCPP_HIDE_FROM_ABI copyable_function(const copyable_function& __other)
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__copy_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
    }
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function(copyable_function&& __other) noexcept
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__move_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
      __other.__policy_ = nullptr;
    }
  }

  template <class _Fp>
    requires __cf_impl::__constructor_constraint<_Fp, copyable_function, _Rp, true, 1, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI copyable_function(_Fp&& __f) {
    using __T = std::decay_t<_Fp>;
    static_assert(std::is_constructible_v<__T, _Fp>);
    static_assert(std::is_copy_constructible_v<__T>);
    if constexpr (__cf_impl::__is_copyable_function_v<__T>) {
      if (!__f) {
        return;
      }
    } else if constexpr (__cf_impl::__is_nullable_v<__T>) {
      if (__cf_impl::__is_null(static_cast<__T>(std::forward<_Fp>(__f))))
        return;
    }
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Fp>(__f));
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class... _Args>
    requires __cf_impl::__is_inplace_construct<_Tp, __cf_impl::__type_list<_Args...>, _Rp, true, 1, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class _Up, class... _Args>
    requires __cf_impl::__is_initlist_construct<_Tp, _Up, __cf_impl::__type_list<_Args...>, _Rp, true, 1, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, std::initializer_list<_Up> __il, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, __il, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  _LIBCPP_HIDE_FROM_ABI ~copyable_function( ) {
    if (__policy_)
      __policy_->__destroy_fn(__storage_);
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(const copyable_function& __other) {
    copyable_function(__other).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(copyable_function&& __other) {
    copyable_function(std::move(__other)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(nullptr_t) noexcept {
    if (__policy_) {
      __policy_->__destroy_fn(__storage_);
      __policy_ = nullptr;
    }
    return *this;
  }

  template <class _Fp>
  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(_Fp&& __f) {
    copyable_function(std::forward<_Fp>(__f)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI explicit operator bool( ) const noexcept {
    return __policy_ != nullptr;
  }

  _LIBCPP_HIDE_FROM_ABI _Rp operator()(_ArgTypes... __args) const & noexcept(_Noexcept) {
    _LIBCPP_ASSERT_NON_NULL(__policy_ != nullptr, "copyable_function called with no target");
    return __policy_->__invoke_fn(__storage_, std::forward<_ArgTypes>(__args)...);
  }

  _LIBCPP_HIDE_FROM_ABI void swap(copyable_function& __other) noexcept {
    __cf_impl::__swap(__policy_, __storage_, __other.__policy_, __other.__storage_);
  }

  friend void swap(copyable_function& __a, copyable_function& __b) noexcept {
    __a.swap(__b);
  }

  friend bool operator==(const copyable_function& __f, nullptr_t) noexcept {
    return __f.__policy_ == nullptr;
  }
};

template <class _Rp, class... _ArgTypes, bool _Noexcept>
class copyable_function<_Rp(_ArgTypes...) && noexcept(_Noexcept)> {
  using __storage      _LIBCPP_NODEBUG = __cf_impl::__storage;
  using __storage_cref _LIBCPP_NODEBUG = __cf_impl::__storage_cref_t<false>;
  using __invoke_type  _LIBCPP_NODEBUG = __cf_impl::__invoke_t<_Rp, false, _Noexcept, _ArgTypes...>;
  using __policy       _LIBCPP_NODEBUG = __cf_impl::__policy_t<_Rp, false, _Noexcept, _ArgTypes...>;

  const __policy* __policy_ = nullptr;
  __storage __storage_{};

  template <class _Tp>
  _LIBCPP_HIDE_FROM_ABI static const __policy* __policy_for( ) noexcept {
    return __cf_impl::__get_policy<_Tp, _Rp, false, 2, _Noexcept, _ArgTypes...>( );
  }

public:
  using result_type = _Rp;

  _LIBCPP_HIDE_FROM_ABI copyable_function( ) noexcept = default;

  _LIBCPP_HIDE_FROM_ABI copyable_function(nullptr_t) noexcept
      : copyable_function( ) {}

  _LIBCPP_HIDE_FROM_ABI copyable_function(const copyable_function& __other)
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__copy_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
    }
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function(copyable_function&& __other) noexcept
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__move_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
      __other.__policy_ = nullptr;
    }
  }

  template <class _Fp>
    requires __cf_impl::__constructor_constraint<_Fp, copyable_function, _Rp, false, 2, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI copyable_function(_Fp&& __f) {
    using __T = std::decay_t<_Fp>;
    static_assert(std::is_constructible_v<__T, _Fp>);
    static_assert(std::is_copy_constructible_v<__T>);
    if constexpr (__cf_impl::__is_copyable_function_v<__T>) {
      if (!__f) {
        return;
      }
    } else if constexpr (__cf_impl::__is_nullable_v<__T>) {
      if (__cf_impl::__is_null(static_cast<__T>(std::forward<_Fp>(__f)))) {
        return;
      }
    }
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Fp>(__f));
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class... _Args>
    requires __cf_impl::__is_inplace_construct<_Tp, __cf_impl::__type_list<_Args...>, _Rp, false, 2, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class _Up, class... _Args>
    requires __cf_impl::__is_initlist_construct<_Tp, _Up, __cf_impl::__type_list<_Args...>, _Rp, false, 2, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, std::initializer_list<_Up> __il,_Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, __il, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  _LIBCPP_HIDE_FROM_ABI~copyable_function( ) {
    if (__policy_)
      __policy_->__destroy_fn(__storage_);
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(const copyable_function& __other) {
    copyable_function(__other).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(copyable_function&& __other) {
    copyable_function(std::move(__other)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(nullptr_t) noexcept {
    if (__policy_) {
      __policy_->__destroy_fn(__storage_);
      __policy_ = nullptr;
    }
    return *this;
  }

  template <class _Fp>
  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(_Fp&& __f) {
    copyable_function(std::forward<_Fp>(__f)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI explicit operator bool( ) const noexcept {
    return __policy_ != nullptr;
  }

  _LIBCPP_HIDE_FROM_ABI _Rp operator()(_ArgTypes... __args) && noexcept(_Noexcept) {
    _LIBCPP_ASSERT_NON_NULL(__policy_ != nullptr, "copyable_function called with no target");
    return __policy_->__invoke_fn(__storage_, std::forward<_ArgTypes>(__args)...);
  }

  _LIBCPP_HIDE_FROM_ABI void swap(copyable_function& __other) noexcept {
    __cf_impl::__swap(__policy_, __storage_, __other.__policy_, __other.__storage_);
  }

  friend void swap(copyable_function& __a, copyable_function& __b) noexcept {
    __a.swap(__b);
  }

  friend bool operator==(const copyable_function& __f, nullptr_t) noexcept {
    return __f.__policy_ == nullptr;
  }
};

template <class _Rp, class... _ArgTypes, bool _Noexcept>
class copyable_function<_Rp(_ArgTypes...) const && noexcept(_Noexcept)> {
  using __storage      _LIBCPP_NODEBUG = __cf_impl::__storage;
  using __storage_cref _LIBCPP_NODEBUG = __cf_impl::__storage_cref_t<true>;
  using __invoke_type  _LIBCPP_NODEBUG = __cf_impl::__invoke_t<_Rp, true, _Noexcept, _ArgTypes...>;
  using __policy       _LIBCPP_NODEBUG = __cf_impl::__policy_t<_Rp, true, _Noexcept, _ArgTypes...>;

  const __policy* __policy_ = nullptr;
  __storage __storage_{};

  template <class _Tp>
  _LIBCPP_HIDE_FROM_ABI static const __policy* __policy_for( ) noexcept {
    return __cf_impl::__get_policy<_Tp, _Rp, true, 2, _Noexcept, _ArgTypes...>( );
  }

public:
  using result_type = _Rp;

  _LIBCPP_HIDE_FROM_ABI copyable_function( ) noexcept = default;

  _LIBCPP_HIDE_FROM_ABI copyable_function(nullptr_t) noexcept
      : copyable_function( ) {}

  _LIBCPP_HIDE_FROM_ABI copyable_function(const copyable_function& __other)
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__copy_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
    }
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function(copyable_function&& __other) noexcept
      : __policy_(nullptr) {
    if (__other.__policy_) {
      __other.__policy_->__move_fn(__storage_, __other.__storage_);
      __policy_ = __other.__policy_;
      __other.__policy_ = nullptr;
    }
  }

  template <class _Fp>
    requires __cf_impl::__constructor_constraint<_Fp, copyable_function, _Rp, true, 2, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI copyable_function(_Fp&& __f) {
    using __T = std::decay_t<_Fp>;
    static_assert(std::is_constructible_v<__T, _Fp>);
    static_assert(std::is_copy_constructible_v<__T>);
    if constexpr (__cf_impl::__is_copyable_function_v<__T>) {
      if (!__f) {
        return;
      }
    } else if constexpr (__cf_impl::__is_nullable_v<__T>) {
      if (__cf_impl::__is_null(static_cast<__T>(std::forward<_Fp>(__f)))) {
        return;
      }
    }
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Fp>(__f));
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class... _Args>
    requires __cf_impl::__is_inplace_construct<_Tp, __cf_impl::__type_list<_Args...>, _Rp, true, 2, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  template <class _Tp, class _Up, class... _Args>
    requires __cf_impl::__is_initlist_construct<_Tp, _Up, __cf_impl::__type_list<_Args...>, _Rp, true, 2, _Noexcept, _ArgTypes...>
  _LIBCPP_HIDE_FROM_ABI explicit copyable_function(std::in_place_type_t<_Tp>, std::initializer_list<_Up> __il, _Args&&... __args) {
    using __T = std::decay_t<_Tp>;
    static_assert(std::is_same_v<__T, _Tp>);
    static_assert(std::is_copy_constructible_v<__T>);
    __cf_impl::__emplace<__T>(__storage_, __il, std::forward<_Args>(__args)...);
    __policy_ = __policy_for<__T>( );
  }

  _LIBCPP_HIDE_FROM_ABI ~copyable_function( ) {
    if (__policy_) {
      __policy_->__destroy_fn(__storage_);
    }
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(const copyable_function& __other) {
    copyable_function(__other).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(copyable_function&& __other) {
    copyable_function(std::move(__other)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(nullptr_t) noexcept {
    if (__policy_) {
      __policy_->__destroy_fn(__storage_);
      __policy_ = nullptr;
    }
    return *this;
  }

  template <class _Fp>
  _LIBCPP_HIDE_FROM_ABI copyable_function& operator=(_Fp&& __f) {
    copyable_function(std::forward<_Fp>(__f)).swap(*this);
    return *this;
  }

  _LIBCPP_HIDE_FROM_ABI explicit operator bool( ) const noexcept {
    return __policy_ != nullptr;
  }

  _LIBCPP_HIDE_FROM_ABI _Rp operator()(_ArgTypes... __args) const && noexcept(_Noexcept) {
    _LIBCPP_ASSERT_NON_NULL(__policy_ != nullptr, "copyable_function called with no target");
    return __policy_->__invoke_fn(__storage_, std::forward<_ArgTypes>(__args)...);
  }

  _LIBCPP_HIDE_FROM_ABI void swap(copyable_function& __other) noexcept {
    __cf_impl::__swap(__policy_, __storage_, __other.__policy_, __other.__storage_);
  }

  friend void swap(copyable_function& __a, copyable_function& __b) noexcept {
    __a.swap(__b);
  }

  friend bool operator==(const copyable_function& __f, nullptr_t) noexcept {
    return __f.__policy_ == nullptr;
  }
};

#endif //_LIBCPP_STD_VER

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___FUNCTIONAL_COPYABLE_FUNCTION_H
