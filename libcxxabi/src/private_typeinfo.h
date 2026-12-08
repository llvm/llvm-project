//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef __PRIVATE_TYPEINFO_H_
#define __PRIVATE_TYPEINFO_H_

#include "__cxxabi_config.h"
#include "abort_message.h"

#include <stddef.h>
#include <typeinfo>

namespace __cxxabiv1 {

class _LIBCXXABI_TYPE_VIS __shim_type_info : public std::type_info {
public:
  _LIBCXXABI_HIDDEN ~__shim_type_info() override;

  _LIBCXXABI_HIDDEN virtual void noop1() const;
  _LIBCXXABI_HIDDEN virtual void noop2() const;
  _LIBCXXABI_HIDDEN virtual bool can_catch(const __shim_type_info* thrown_type, void*& adjustedPtr) const = 0;
};

class _LIBCXXABI_TYPE_VIS __fundamental_type_info final : public __shim_type_info {
public:
  _LIBCXXABI_HIDDEN ~__fundamental_type_info() final;
  _LIBCXXABI_HIDDEN bool can_catch(const __shim_type_info*, void*&) const final;
};

class _LIBCXXABI_TYPE_VIS __array_type_info final : public __shim_type_info {
public:
  _LIBCXXABI_HIDDEN ~__array_type_info() final;
  _LIBCXXABI_HIDDEN bool can_catch(const __shim_type_info*, void*&) const final;
};

class _LIBCXXABI_TYPE_VIS __function_type_info final : public __shim_type_info {
public:
  _LIBCXXABI_HIDDEN ~__function_type_info() final;
  _LIBCXXABI_HIDDEN bool can_catch(const __shim_type_info*, void*&) const final;
};

class _LIBCXXABI_TYPE_VIS __enum_type_info final : public __shim_type_info {
public:
  _LIBCXXABI_HIDDEN ~__enum_type_info() final;
  _LIBCXXABI_HIDDEN bool can_catch(const __shim_type_info*, void*&) const final;
};

enum class path_kind : uint8_t {
  unknown,
  public_path,
  not_public_path,
};

class _LIBCXXABI_TYPE_VIS __class_type_info;

struct catch_info {
  const __class_type_info* static_type;

  // pointer to a dst_type which has (static_ptr, static_type) above it
  const void* dst_ptr_leading_to_static_ptr;
  // pointer to a dst_type which does not have (static_ptr, static_type) above it
  const void* dst_ptr_not_leading_to_static_ptr;

  // access of path from dst_ptr_leading_to_static_ptr to (static_ptr, static_type)
  path_kind path_dst_ptr_to_static_ptr;

  // Number of dst_types below (static_ptr, static_type)
  int number_to_static_ptr;

  // There is no object (seen when we throw a null pointer to object).
  bool have_object;
  // Virtual base
  const void* vbase_cookie;
};

enum class result {
  unknown,
  success,
  failure,
};

enum class [[nodiscard]] downcast_result {
  not_found,
  different_static_ptr,
  is_private,
  is_public,
};

struct downcast_info {
  const __class_type_info* static_type;
  const void* static_ptr;
  ptrdiff_t src2dst_offset;
};

struct [[nodiscard]] search_for_dst_result {
  const void* ptr;
  bool dynamic_to_dst_is_public;
  bool is_base;
  bool dst_to_static_is_public;

  static const search_for_dst_result not_found;
  static search_for_dst_result ambiguous(bool is_base) { return search_for_dst_result(nullptr, true, is_base, false); }

  friend bool operator==(search_for_dst_result, search_for_dst_result) = default;
};

inline constexpr search_for_dst_result search_for_dst_result::not_found = {nullptr, false, false, false};

struct search_for_dst_info : downcast_info {
  const __class_type_info* dst_type;
};

enum class [[nodiscard]] search_for_static_result {
  not_found,
  different_static_ptr,
  is_private,
  is_public,
};

struct search_for_static_info {
  const void* static_ptr;
  const __class_type_info* static_type;
};

// Has no base class
class _LIBCXXABI_TYPE_VIS __class_type_info : public __shim_type_info {
public:
  _LIBCXXABI_HIDDEN ~__class_type_info() override;

  // dynamic_cast implementation
  // ===========================

  // try_downcast
  // ------------

  template <bool use_strcmp>
  downcast_result try_downcast_slow(const downcast_info& info, const void* current_ptr, bool is_public) const {
#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
    if constexpr (use_strcmp)
      return try_downcast_strcmp(info, current_ptr, is_public);
#endif
    return try_downcast_ptrcmp(info, current_ptr, is_public);
  }

  _LIBCXXABI_HIDDEN virtual downcast_result
  try_downcast_ptrcmp(const downcast_info& info, const void* current_ptr, bool is_public) const {
    return try_downcast_impl<false>(info, current_ptr, is_public);
  }

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  _LIBCXXABI_HIDDEN virtual downcast_result
  try_downcast_strcmp(const downcast_info& info, const void* current_ptr, bool is_public) const {
    return try_downcast_impl<true>(info, current_ptr, is_public);
  }
#endif

  template <bool use_strcmp>
  downcast_result try_downcast_impl(const downcast_info& info, const void* current_ptr, bool is_public) const;

  template <bool use_strcmp>
  downcast_result try_downcast(const downcast_info& info, const void* current_ptr) const;

  // search_for_dst_ptr
  // ------------------

  template <bool use_strcmp>
  search_for_dst_result
  search_for_dst_ptr(const search_for_dst_info& info, const void* current_ptr, bool is_public) const {
#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
    if constexpr (use_strcmp)
      return search_for_dst_ptr_strcmp(info, current_ptr, is_public);
#endif
    return search_for_dst_ptr_ptrcmp(info, current_ptr, is_public);
  }

  _LIBCXXABI_HIDDEN virtual search_for_dst_result
  search_for_dst_ptr_ptrcmp(const search_for_dst_info& info, const void* current_ptr, bool is_public) const {
    return search_for_dst_ptr_impl<false>(info, current_ptr, is_public);
  }

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  _LIBCXXABI_HIDDEN virtual search_for_dst_result
  search_for_dst_ptr_strcmp(const search_for_dst_info& info, const void* current_ptr, bool is_public) const {
    return search_for_dst_ptr_impl<true>(info, current_ptr, is_public);
  }
#endif

  template <bool use_strcmp>
  search_for_dst_result
  search_for_dst_ptr_impl(const search_for_dst_info& info, const void* current_ptr, bool is_public) const;

  // search_for_static_ptr
  // ---------------------

  template <bool use_strcmp>
  search_for_static_result
  search_for_static_ptr(const search_for_static_info& info, const void* current_ptr, bool is_public) const {
#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
    if constexpr (use_strcmp)
      return search_for_static_ptr_strcmp(info, current_ptr, is_public);
#endif
    return search_for_static_ptr_ptrcmp(info, current_ptr, is_public);
  }

  _LIBCXXABI_HIDDEN virtual search_for_static_result
  search_for_static_ptr_ptrcmp(const search_for_static_info& info, const void* current_ptr, bool is_public) const {
    return search_for_static_ptr_impl<false>(info, current_ptr, is_public);
  }

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  _LIBCXXABI_HIDDEN virtual search_for_static_result
  search_for_static_ptr_strcmp(const search_for_static_info& info, const void* current_ptr, bool is_public) const {
    return search_for_static_ptr_impl<true>(info, current_ptr, is_public);
  }
#endif

  template <bool use_strcmp>
  search_for_static_result
  search_for_static_ptr_impl(const search_for_static_info& info, const void* current_ptr, bool is_public) const;

  // catch implementation
  // ====================

  _LIBCXXABI_HIDDEN [[nodiscard]] result process_found_base_class(catch_info*, void*, path_kind) const;

  _LIBCXXABI_HIDDEN bool can_catch(const __shim_type_info*, void*&) const final;
  _LIBCXXABI_HIDDEN [[nodiscard]] virtual result has_unambiguous_public_base(catch_info*, void*, path_kind) const;
};

// Has one non-virtual public base class at offset zero
class _LIBCXXABI_TYPE_VIS __si_class_type_info final : public __class_type_info {
public:
  _LIBCXXABI_DISABLE_POINTER_FIELD_PROTECTION const __class_type_info* __base_type;

  _LIBCXXABI_HIDDEN ~__si_class_type_info() final;

  // try_downcast
  // ------------

  template <bool use_strcmp>
  _LIBCXXABI_HIDDEN downcast_result
  try_downcast_impl(const downcast_info& static_type, const void* current_ptr, bool is_public) const;

  _LIBCXXABI_HIDDEN downcast_result
  try_downcast_ptrcmp(const downcast_info& static_type, const void* current_ptr, bool is_public) const final {
    return try_downcast_impl<false>(static_type, current_ptr, is_public);
  }

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  _LIBCXXABI_HIDDEN downcast_result
  try_downcast_strcmp(const downcast_info& static_type, const void* current_ptr, bool is_public) const final {
    return try_downcast_impl<true>(static_type, current_ptr, is_public);
  }
#endif

  // search_for_dst_ptr
  // ------------------

  template <bool use_strcmp>
  _LIBCXXABI_HIDDEN search_for_dst_result
  search_for_dst_ptr_impl(const search_for_dst_info& info, const void* current_ptr, bool is_public) const;

  _LIBCXXABI_HIDDEN search_for_dst_result
  search_for_dst_ptr_ptrcmp(const search_for_dst_info& info, const void* current_ptr, bool is_public) const final {
    return search_for_dst_ptr_impl<false>(info, current_ptr, is_public);
  }

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  _LIBCXXABI_HIDDEN search_for_dst_result
  search_for_dst_ptr_strcmp(const search_for_dst_info& info, const void* current_ptr, bool is_public) const final {
    return search_for_dst_ptr_impl<true>(info, current_ptr, is_public);
  }
#endif

  // search_for_static_ptr
  // ------------------

  template <bool use_strcmp>
  _LIBCXXABI_HIDDEN search_for_static_result
  search_for_static_ptr_impl(const search_for_static_info& info, const void* current_ptr, bool is_public) const;

  _LIBCXXABI_HIDDEN search_for_static_result search_for_static_ptr_ptrcmp(
      const search_for_static_info& info, const void* current_ptr, bool is_public) const final {
    return search_for_static_ptr_impl<false>(info, current_ptr, is_public);
  }

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  _LIBCXXABI_HIDDEN search_for_static_result search_for_static_ptr_strcmp(
      const search_for_static_info& info, const void* current_ptr, bool is_public) const final {
    return search_for_static_ptr_impl<true>(info, current_ptr, is_public);
  }
#endif

  _LIBCXXABI_HIDDEN [[nodiscard]] result has_unambiguous_public_base(catch_info*, void*, path_kind) const final;
};

struct _LIBCXXABI_HIDDEN __base_class_type_info {
public:
  const __class_type_info* __base_type;
  long __offset_flags;

  enum __offset_flags_masks {
    __virtual_mask = 0x1,
    __public_mask  = 0x2, // base is public
    __offset_shift = 8
  };

  template <bool use_strcmp>
  downcast_result try_downcast(const downcast_info& static_type, const void* current_ptr, bool is_public) const;

  template <bool use_strcmp>
  search_for_dst_result
  search_for_dst_ptr(const search_for_dst_info& info, const void* current_ptr, bool is_public) const;

  template <bool use_strcmp>
  search_for_static_result
  search_for_static_ptr(const search_for_static_info& info, const void* current_ptr, bool is_public) const;

  [[nodiscard]] result has_unambiguous_public_base(catch_info*, void*, path_kind) const;
};

// Has one or more base classes
class _LIBCXXABI_TYPE_VIS __vmi_class_type_info final : public __class_type_info {
public:
  unsigned int __flags;
  unsigned int __base_count;
  __base_class_type_info __base_info[1];

  enum __flags_masks {
    __non_diamond_repeat_mask = 0x1, // has two or more distinct base class
                                     //    objects of the same type
    __diamond_shaped_mask     = 0x2  // has base class object with two or
                                     //    more derived objects
  };

  _LIBCXXABI_HIDDEN ~__vmi_class_type_info() final;

  // try_downcast
  // ------------

  template <bool use_strcmp>
  _LIBCXXABI_HIDDEN downcast_result
  try_downcast_impl(const downcast_info& static_type, const void* current_ptr, bool is_public) const;

  _LIBCXXABI_HIDDEN downcast_result
  try_downcast_ptrcmp(const downcast_info& static_type, const void* current_ptr, bool is_public) const final {
    return try_downcast_impl<false>(static_type, current_ptr, is_public);
  }

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  _LIBCXXABI_HIDDEN downcast_result
  try_downcast_strcmp(const downcast_info& static_type, const void* current_ptr, bool is_public) const final {
    return try_downcast_impl<true>(static_type, current_ptr, is_public);
  }
#endif

  // search_for_dst_ptr
  // ------------------

  template <bool use_strcmp>
  _LIBCXXABI_HIDDEN search_for_dst_result
  search_for_dst_ptr_impl(const search_for_dst_info& info, const void* current_ptr, bool is_public) const;

  _LIBCXXABI_HIDDEN search_for_dst_result
  search_for_dst_ptr_ptrcmp(const search_for_dst_info& info, const void* current_ptr, bool is_public) const final {
    return search_for_dst_ptr_impl<false>(info, current_ptr, is_public);
  }

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  _LIBCXXABI_HIDDEN search_for_dst_result
  search_for_dst_ptr_strcmp(const search_for_dst_info& info, const void* current_ptr, bool is_public) const final {
    return search_for_dst_ptr_impl<true>(info, current_ptr, is_public);
  }
#endif

  // search_for_static_ptr
  // ------------------

  template <bool use_strcmp>
  _LIBCXXABI_HIDDEN search_for_static_result
  search_for_static_ptr_impl(const search_for_static_info& info, const void* current_ptr, bool is_public) const;

  _LIBCXXABI_HIDDEN search_for_static_result search_for_static_ptr_ptrcmp(
      const search_for_static_info& info, const void* current_ptr, bool is_public) const final {
    return search_for_static_ptr_impl<false>(info, current_ptr, is_public);
  }

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  _LIBCXXABI_HIDDEN search_for_static_result search_for_static_ptr_strcmp(
      const search_for_static_info& info, const void* current_ptr, bool is_public) const final {
    return search_for_static_ptr_impl<true>(info, current_ptr, is_public);
  }
#endif

  _LIBCXXABI_HIDDEN [[nodiscard]] result has_unambiguous_public_base(catch_info*, void*, path_kind) const final;
};

class _LIBCXXABI_TYPE_VIS __pbase_type_info : public __shim_type_info {
public:
  unsigned int __flags;
  _LIBCXXABI_DISABLE_POINTER_FIELD_PROTECTION const __shim_type_info* __pointee;

  enum __masks {
    __const_mask            = 0x1,
    __volatile_mask         = 0x2,
    __restrict_mask         = 0x4,
    __incomplete_mask       = 0x8,
    __incomplete_class_mask = 0x10,
    __transaction_safe_mask = 0x20,
    // This implements the following proposal from cxx-abi-dev (not yet part of
    // the ABI document):
    //
    //   http://sourcerytools.com/pipermail/cxx-abi-dev/2016-October/002986.html
    //
    // This is necessary for support of http://wg21.link/p0012, which permits
    // throwing noexcept function and member function pointers and catching
    // them as non-noexcept pointers.
    __noexcept_mask = 0x40,

    // Flags that cannot be removed by a standard conversion.
    __no_remove_flags_mask = __const_mask | __volatile_mask | __restrict_mask,
    // Flags that cannot be added by a standard conversion.
    __no_add_flags_mask = __transaction_safe_mask | __noexcept_mask
  };

  _LIBCXXABI_HIDDEN ~__pbase_type_info() override;
  _LIBCXXABI_HIDDEN bool can_catch(const __shim_type_info*, void*&) const override;
};

class _LIBCXXABI_TYPE_VIS __pointer_type_info final : public __pbase_type_info {
public:
  _LIBCXXABI_HIDDEN ~__pointer_type_info() final;
  _LIBCXXABI_HIDDEN bool can_catch(const __shim_type_info*, void*&) const final;
  _LIBCXXABI_HIDDEN bool can_catch_nested(const __shim_type_info*) const;
};

class _LIBCXXABI_TYPE_VIS __pointer_to_member_type_info final : public __pbase_type_info {
public:
  _LIBCXXABI_DISABLE_POINTER_FIELD_PROTECTION const __class_type_info* __context;

  _LIBCXXABI_HIDDEN ~__pointer_to_member_type_info() final;
  _LIBCXXABI_HIDDEN bool can_catch(const __shim_type_info*, void*&) const final;
  _LIBCXXABI_HIDDEN bool can_catch_nested(const __shim_type_info*) const;
};

} // namespace __cxxabiv1

#endif // __PRIVATE_TYPEINFO_H_
