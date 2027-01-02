//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___MUTEX_ONCE_FLAG_H
#define _LIBCPP___MUTEX_ONCE_FLAG_H

#include <__config>
#include <__memory/addressof.h>
#include <__tuple/tuple_size.h>
#include <__type_traits/invoke.h>
#include <__utility/forward.h>
#include <__utility/integer_sequence.h>
#include <__utility/move.h>
#include <cstdint>
#ifndef _LIBCPP_CXX03_LANG
#  include <tuple>
#endif

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

struct once_flag;

#ifndef _LIBCPP_CXX03_LANG

template <class _Callable, class... _Args>
void call_once(once_flag&, _Callable&&, _Args&&...);

#else // _LIBCPP_CXX03_LANG

template <class _Callable>
void call_once(once_flag&, _Callable&);

template <class _Callable>
void call_once(once_flag&, const _Callable&);

#endif // _LIBCPP_CXX03_LANG

struct _LIBCPP_WARN_UNUSED once_flag {
  _LIBCPP_CONSTEXPR once_flag() _NOEXCEPT : __state_(_Unset) {}
  once_flag(const once_flag&)            = delete;
  once_flag& operator=(const once_flag&) = delete;

#ifdef _WIN32
  typedef uintptr_t _State_type;
#else
  typedef unsigned long _State_type;
#endif

  static const _State_type _Unset    = 0;
  static const _State_type _Pending  = 1;
  static const _State_type _Complete = ~_State_type(0);

private:
  _State_type __state_;

#ifndef _LIBCPP_CXX03_LANG
  template <class _Callable, class... _Args>
  friend void call_once(once_flag&, _Callable&&, _Args&&...);
#else  // _LIBCPP_CXX03_LANG
  template <class _Callable>
  friend void call_once(once_flag&, _Callable&);

  template <class _Callable>
  friend void call_once(once_flag&, const _Callable&);
#endif // _LIBCPP_CXX03_LANG
};

#ifndef _LIBCPP_CXX03_LANG

template <class _Func, class... _Args>
class __call_once_param {
  _Func __func_;
  tuple<_Args...> __args_;

public:
  explicit __call_once_param(_Func __func, _Args... __args)
      : __func_(std::forward<_Func>(__func)), __args_(std::forward<_Args>(__args)...) {}

  void operator()() { std::__apply(std::forward<_Func>(__func_), std::move(__args_)); }
};

#else

template <class _Fp>
class __call_once_param {
  _Fp& __f_;

public:
  explicit __call_once_param(_Fp& __f) : __f_(__f) {}

  void operator()() { __f_(); }
};

#endif

template <class _Param>
void __call_once_proxy(void* __vp) {
  _Param* __p = static_cast<_Param*>(__vp);
  (*__p)();
}

_LIBCPP_BEGIN_EXPLICIT_ABI_ANNOTATIONS
_LIBCPP_EXPORTED_FROM_ABI void __call_once(volatile once_flag::_State_type&, void*, void (*)(void*));
_LIBCPP_END_EXPLICIT_ABI_ANNOTATIONS

template <class _ValueType>
inline _ValueType __libcpp_acquire_load(_ValueType const* __value) {
#if _LIBCPP_HAS_THREADS
  return __atomic_load_n(__value, __ATOMIC_ACQUIRE);
#else
  return *__value;
#endif
}

#ifndef _LIBCPP_CXX03_LANG

template <class _Callable, class... _Args>
inline void call_once(once_flag& __flag, _Callable&& __func, _Args&&... __args) {
  if (__libcpp_acquire_load(&__flag.__state_) != once_flag::_Complete) {
    using _Param = __call_once_param<_Callable&&, _Args&&...>;
    _Param __p(std::forward<_Callable>(__func), std::forward<_Args>(__args)...);
    std::__call_once(__flag.__state_, std::addressof(__p), std::addressof(__call_once_proxy<_Param>));
  }
}

#else // _LIBCPP_CXX03_LANG

template <class _Callable>
inline void call_once(once_flag& __flag, _Callable& __func) {
  if (__libcpp_acquire_load(&__flag.__state_) != once_flag::_Complete) {
    __call_once_param<_Callable> __p(__func);
    std::__call_once(
        __flag.__state_, std::addressof(__p), std::addressof(__call_once_proxy<__call_once_param<_Callable> >));
  }
}

template <class _Callable>
inline void call_once(once_flag& __flag, const _Callable& __func) {
  if (__libcpp_acquire_load(&__flag.__state_) != once_flag::_Complete) {
    __call_once_param<const _Callable> __p(__func);
    std::__call_once(
        __flag.__state_, std::addressof(__p), std::addressof(__call_once_proxy<__call_once_param<const _Callable> >));
  }
}

#endif // _LIBCPP_CXX03_LANG

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___MUTEX_ONCE_FLAG_H
