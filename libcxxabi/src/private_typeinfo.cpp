//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "private_typeinfo.h"

// The flag _LIBCXXABI_FORGIVING_DYNAMIC_CAST is used to make dynamic_cast
// more forgiving when type_info's mistakenly have hidden visibility and
// thus multiple type_infos can exist for a single type.
//
// When _LIBCXXABI_FORGIVING_DYNAMIC_CAST is defined, and only in the case where
// there is a detected inconsistency in the type_info hierarchy during a
// dynamic_cast, then the equality operation will fall back to using strcmp
// on type_info names to determine type_info equality.
//
// This change happens *only* under dynamic_cast, and only when
// dynamic_cast is faced with the choice:  abort, or possibly give back the
// wrong answer.  If when the dynamic_cast is done with this fallback
// algorithm and an inconsistency is still detected, dynamic_cast will call
// abort with an appropriate message.
//
// The current implementation of _LIBCXXABI_FORGIVING_DYNAMIC_CAST requires a
// printf-like function called syslog:
//
//     void syslog(int facility_priority, const char* format, ...);
//
// If you want this functionality but your platform doesn't have syslog,
// just implement it in terms of fprintf(stderr, ...).
//
// _LIBCXXABI_FORGIVING_DYNAMIC_CAST is currently off by default.

// On Windows, typeids are different between DLLs and EXEs, so comparing
// type_info* will work for typeids from the same compiled file but fail
// for typeids from a DLL and an executable. Among other things, exceptions
// are not caught by handlers since can_catch() returns false.
//
// Defining _LIBCXXABI_FORGIVING_DYNAMIC_CAST does not help since can_catch() calls
// is_equal() with use_strcmp=false so the string names are not compared.

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string.h>

#include "abort_message.h"

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
#  include <atomic>
#  include <sys/syslog.h>
#endif

#if __has_feature(ptrauth_calls)
#  include <ptrauth.h>
#endif

template <typename T>
static inline T* strip_vtable(T* vtable) {
#if __has_feature(ptrauth_calls)
  vtable = ptrauth_strip(vtable, ptrauth_key_cxx_vtable_pointer);
#endif
  return vtable;
}

static inline bool is_equal(const std::type_info* x, const std::type_info* y, bool use_strcmp) {
  // Use std::type_info's default comparison unless we've explicitly asked
  // for strcmp.
  if (!use_strcmp)
    return *x == *y;
  // Still allow pointer equality to short circut.
  return x == y || strcmp(x->name(), y->name()) == 0;
}

static inline ptrdiff_t update_offset_to_base(const char* vtable, ptrdiff_t offset_to_base) {
#if __has_feature(cxx_abi_relative_vtable)
  // VTable components are 32 bits in the relative vtables ABI.
  return *reinterpret_cast<const int32_t*>(vtable + offset_to_base);
#else
  return *reinterpret_cast<const ptrdiff_t*>(vtable + offset_to_base);
#endif
}

namespace __cxxabiv1 {

// __shim_type_info

__shim_type_info::~__shim_type_info() {}

void __shim_type_info::noop1() const {}
void __shim_type_info::noop2() const {}

// __fundamental_type_info

// This miraculously (compiler magic) emits the type_info's for:
//   1. all of the fundamental types
//   2. pointers to all of the fundamental types
//   3. pointers to all of the const fundamental types
__fundamental_type_info::~__fundamental_type_info() {}

// __array_type_info

__array_type_info::~__array_type_info() {}

// __function_type_info

__function_type_info::~__function_type_info() {}

// __enum_type_info

__enum_type_info::~__enum_type_info() {}

// __class_type_info

__class_type_info::~__class_type_info() {}

// __si_class_type_info

__si_class_type_info::~__si_class_type_info() {}

// __vmi_class_type_info

__vmi_class_type_info::~__vmi_class_type_info() {}

// __pbase_type_info

__pbase_type_info::~__pbase_type_info() {}

// __pointer_type_info

__pointer_type_info::~__pointer_type_info() {}

// __pointer_to_member_type_info

__pointer_to_member_type_info::~__pointer_to_member_type_info() {}

// can_catch

// A handler is a match for an exception object of type E if
//   1. The handler is of type cv T or cv T& and E and T are the same type
//      (ignoring the top-level cv-qualifiers), or
//   2. the handler is of type cv T or cv T& and T is an unambiguous public
//       base class of E, or
//   3. the handler is of type cv1 T* cv2 and E is a pointer type that can be
//      converted to the type of the handler by either or both of
//      A. a standard pointer conversion (4.10) not involving conversions to
//         pointers to private or protected or ambiguous classes
//      B. a qualification conversion
//   4. the handler is a pointer or pointer to member type and E is
//      std::nullptr_t.

// adjustedPtr:
//
// catch (A& a) : adjustedPtr == &a
// catch (A* a) : adjustedPtr == a
// catch (A** a) : adjustedPtr == a
//
// catch (D2& d2) : adjustedPtr == &d2  (d2 is base class of thrown object)
// catch (D2* d2) : adjustedPtr == d2
// catch (D2*& d2) : adjustedPtr == d2
//
// catch (...) : adjustedPtr == & of the exception
//
// If the thrown type is nullptr_t and the caught type is a pointer to
// member type, adjustedPtr points to a statically-allocated null pointer
// representation of that type.

// Handles bullet 1
inline bool __fundamental_type_info::can_catch(const __shim_type_info* thrown_type, void*&) const {
  return is_equal(this, thrown_type, false);
}

inline bool __array_type_info::can_catch(const __shim_type_info*, void*&) const {
  // We can get here if someone tries to catch an array by reference.
  //   However if someone tries to throw an array, it immediately gets
  //   converted to a pointer, which will not convert back to an array
  //   at the catch clause.  So this can never catch anything.
  return false;
}

inline bool __function_type_info::can_catch(const __shim_type_info*, void*&) const {
  // We can get here if someone tries to catch a function by reference.
  //   However if someone tries to throw a function, it immediately gets
  //   converted to a pointer, which will not convert back to a function
  //   at the catch clause.  So this can never catch anything.
  return false;
}

// Handles bullet 1
inline bool __enum_type_info::can_catch(const __shim_type_info* thrown_type, void*&) const {
  return is_equal(this, thrown_type, false);
}

#ifdef __clang__
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wmissing-field-initializers"
#endif

// Handles bullets 1 and 2
inline bool __class_type_info::can_catch(const __shim_type_info* thrown_type, void*& adjustedPtr) const {
  // bullet 1
  if (is_equal(this, thrown_type, false))
    return true;
  const __class_type_info* thrown_class_type = dynamic_cast<const __class_type_info*>(thrown_type);
  if (thrown_class_type == 0)
    return false;
  // bullet 2
  _LIBCXXABI_ASSERT(adjustedPtr, "catching a class without an object?");
  catch_info info = {this, nullptr, nullptr, path_kind::unknown, 0, true, nullptr};
  if (thrown_class_type->has_unambiguous_public_base(&info, adjustedPtr, path_kind::public_path) == result::failure)
    return false;
  if (info.path_dst_ptr_to_static_ptr == path_kind::public_path) {
    adjustedPtr = const_cast<void*>(info.dst_ptr_leading_to_static_ptr);
    return true;
  }
  return false;
}

#ifdef __clang__
#  pragma clang diagnostic pop
#endif

// When we have an object to inspect - we just pass the pointer to the sub-
// object that matched the static_type we just checked.  If that is different
// from any previously recorded pointer to that object type, then we have
// an ambiguous case.

// When we have no object to inspect, we need to account for virtual bases
// explicitly.
// info->vbase_cookie is a pointer to the name of the innermost virtual base
// type, or nullptr if there is no virtual base on the path so far.
// adjustedPtr points to the subobject we just found.
// If vbase_cookie != any previously recorded (including the case of nullptr
// representing an already-found static sub-object) then we have an ambiguous
// case.  Assuming that the vbase_cookie values agree; if then we have a
// different offset (adjustedPtr) from any previously recorded, this indicates
// an ambiguous case within the virtual base.

inline result
__class_type_info::process_found_base_class(catch_info* info, void* adjustedPtr, path_kind path_below) const {
  if (info->number_to_static_ptr == 0) {
    // First time we found this base
    info->dst_ptr_leading_to_static_ptr = adjustedPtr;
    info->path_dst_ptr_to_static_ptr    = path_below;
    // stash the virtual base cookie.
    info->dst_ptr_not_leading_to_static_ptr = info->vbase_cookie;
    info->number_to_static_ptr              = 1;
  } else if (info->dst_ptr_not_leading_to_static_ptr == info->vbase_cookie &&
             info->dst_ptr_leading_to_static_ptr == adjustedPtr) {
    // We've been here before.  Update path to "most public"
    if (info->path_dst_ptr_to_static_ptr == path_kind::not_public_path)
      info->path_dst_ptr_to_static_ptr = path_below;
  } else {
    // We've detected an ambiguous cast from (thrown_class_type, adjustedPtr) to a static_type.
    return result::failure;
  }
  return result::unknown;
}

inline result
__class_type_info::has_unambiguous_public_base(catch_info* info, void* adjustedPtr, path_kind path_below) const {
  if (is_equal(this, info->static_type, false))
    return process_found_base_class(info, adjustedPtr, path_below);
  return result::unknown;
}

inline result
__si_class_type_info::has_unambiguous_public_base(catch_info* info, void* adjustedPtr, path_kind path_below) const {
  if (is_equal(this, info->static_type, false))
    return process_found_base_class(info, adjustedPtr, path_below);
  else
    return __base_type->has_unambiguous_public_base(info, adjustedPtr, path_below);
}

inline result
__base_class_type_info::has_unambiguous_public_base(catch_info* info, void* adjustedPtr, path_kind path_below) const {
  bool is_virtual          = __offset_flags & __virtual_mask;
  ptrdiff_t offset_to_base = 0;
  if (info->have_object) {
    /* We have an object to inspect, we can look through its vtables to
       find the layout.  */
    offset_to_base = __offset_flags >> __offset_shift;
    if (is_virtual) {
      const char* vtable = strip_vtable(*static_cast<const char* const*>(adjustedPtr));
      offset_to_base     = update_offset_to_base(vtable, offset_to_base);
    }
  } else if (!is_virtual) {
    /* We have no object; however, for non-virtual bases, (since we do not
       need to inspect any content) we can pretend to have an object based
       at '0'.  */
    offset_to_base = __offset_flags >> __offset_shift;
  } else {
    /* No object to inspect, and the next base is virtual.
       We cannot indirect through the vtable to find the actual object offset.
       So, update vbase_cookie to the new innermost virtual base using the
       pointer to the typeinfo name as a key.  */
    info->vbase_cookie = static_cast<const void*>(__base_type->name());
    // .. and reset the pointer.
    adjustedPtr = nullptr;
  }
  return __base_type->has_unambiguous_public_base(
      info,
      reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(adjustedPtr) + offset_to_base),
      (__offset_flags & __public_mask) ? path_below : path_kind::not_public_path);
}

inline result
__vmi_class_type_info::has_unambiguous_public_base(catch_info* info, void* adjustedPtr, path_kind path_below) const {
  if (is_equal(this, info->static_type, false))
    return process_found_base_class(info, adjustedPtr, path_below);
  else {
    typedef const __base_class_type_info* Iter;
    const Iter e = __base_info + __base_count;
    Iter p       = __base_info;
    if (result res = p->has_unambiguous_public_base(info, adjustedPtr, path_below); res != result::unknown)
      return res;
    if (++p < e) {
      do {
        if (result res = p->has_unambiguous_public_base(info, adjustedPtr, path_below); res != result::unknown)
          return res;
      } while (++p < e);
    }
    return result::unknown;
  }
}

// Handles bullet 1 for both pointers and member pointers
inline bool __pbase_type_info::can_catch(const __shim_type_info* thrown_type, void*&) const {
  bool use_strcmp = this->__flags & (__incomplete_class_mask | __incomplete_mask);
  if (!use_strcmp) {
    const __pbase_type_info* thrown_pbase = dynamic_cast<const __pbase_type_info*>(thrown_type);
    if (!thrown_pbase)
      return false;
    use_strcmp = thrown_pbase->__flags & (__incomplete_class_mask | __incomplete_mask);
  }
  return is_equal(this, thrown_type, use_strcmp);
}

// Handles bullets 1, 3 and 4
// NOTE: It might not be safe to adjust the pointer if it is not not a pointer
// type. Only adjust the pointer after we know it is safe to do so.
inline bool __pointer_type_info::can_catch(const __shim_type_info* thrown_type, void*& adjustedPtr) const {
  // bullet 4
  if (is_equal(thrown_type, &typeid(std::nullptr_t), false)) {
    adjustedPtr = nullptr;
    return true;
  }

  // bullet 1
  if (__pbase_type_info::can_catch(thrown_type, adjustedPtr)) {
    if (adjustedPtr != NULL)
      adjustedPtr = *static_cast<void**>(adjustedPtr);
    return true;
  }
  // bullet 3
  const __pointer_type_info* thrown_pointer_type = dynamic_cast<const __pointer_type_info*>(thrown_type);
  if (thrown_pointer_type == 0)
    return false;
  // Do the dereference adjustment
  if (adjustedPtr != NULL)
    adjustedPtr = *static_cast<void**>(adjustedPtr);
  // bullet 3B and 3C
  if (thrown_pointer_type->__flags & ~__flags & __no_remove_flags_mask)
    return false;
  if (__flags & ~thrown_pointer_type->__flags & __no_add_flags_mask)
    return false;
  if (is_equal(__pointee, thrown_pointer_type->__pointee, false))
    return true;
  // bullet 3A
  if (is_equal(__pointee, &typeid(void), false)) {
    // pointers to functions cannot be converted to void*.
    // pointers to member functions are not handled here.
    const __function_type_info* thrown_function =
        dynamic_cast<const __function_type_info*>(thrown_pointer_type->__pointee);
    return (thrown_function == nullptr);
  }
  // Handle pointer to pointer
  const __pointer_type_info* nested_pointer_type = dynamic_cast<const __pointer_type_info*>(__pointee);
  if (nested_pointer_type) {
    if (~__flags & __const_mask)
      return false;
    return nested_pointer_type->can_catch_nested(thrown_pointer_type->__pointee);
  }

  // Handle pointer to pointer to member
  const __pointer_to_member_type_info* member_ptr_type = dynamic_cast<const __pointer_to_member_type_info*>(__pointee);
  if (member_ptr_type) {
    if (~__flags & __const_mask)
      return false;
    return member_ptr_type->can_catch_nested(thrown_pointer_type->__pointee);
  }

  // Handle pointer to class type
  const __class_type_info* catch_class_type = dynamic_cast<const __class_type_info*>(__pointee);
  if (catch_class_type == 0)
    return false;
  const __class_type_info* thrown_class_type = dynamic_cast<const __class_type_info*>(thrown_pointer_type->__pointee);
  if (thrown_class_type == 0)
    return false;
  bool have_object = adjustedPtr != nullptr;
  catch_info info  = {catch_class_type, nullptr, nullptr, path_kind::unknown, 0, have_object, nullptr};
  if (thrown_class_type->has_unambiguous_public_base(&info, adjustedPtr, path_kind::public_path) == result::failure)
    return false;
  if (info.path_dst_ptr_to_static_ptr == path_kind::public_path) {
    // In the case of a thrown null pointer, we have no object but we might
    // well have computed the offset to where a public sub-object would be.
    // However, we do not want to return that offset to the user; we still
    // want them to catch a null ptr.
    if (have_object)
      adjustedPtr = const_cast<void*>(info.dst_ptr_leading_to_static_ptr);
    else
      adjustedPtr = nullptr;
    return true;
  }
  return false;
}

inline bool __pointer_type_info::can_catch_nested(const __shim_type_info* thrown_type) const {
  const __pointer_type_info* thrown_pointer_type = dynamic_cast<const __pointer_type_info*>(thrown_type);
  if (thrown_pointer_type == 0)
    return false;
  // bullet 3B
  if (thrown_pointer_type->__flags & ~__flags)
    return false;
  if (is_equal(__pointee, thrown_pointer_type->__pointee, false))
    return true;
  // If the pointed to types differ then the catch type must be const
  // qualified.
  if (~__flags & __const_mask)
    return false;

  // Handle pointer to pointer
  const __pointer_type_info* nested_pointer_type = dynamic_cast<const __pointer_type_info*>(__pointee);
  if (nested_pointer_type) {
    return nested_pointer_type->can_catch_nested(thrown_pointer_type->__pointee);
  }

  // Handle pointer to pointer to member
  const __pointer_to_member_type_info* member_ptr_type = dynamic_cast<const __pointer_to_member_type_info*>(__pointee);
  if (member_ptr_type) {
    return member_ptr_type->can_catch_nested(thrown_pointer_type->__pointee);
  }

  return false;
}

inline bool __pointer_to_member_type_info::can_catch(const __shim_type_info* thrown_type, void*& adjustedPtr) const {
  // bullet 4
  if (is_equal(thrown_type, &typeid(std::nullptr_t), false)) {
    // We assume that the pointer to member representation is the same for
    // all pointers to data members and for all pointers to member functions.
    struct X {};
    if (dynamic_cast<const __function_type_info*>(__pointee)) {
      static int (X::* const null_ptr_rep)() = nullptr;
      adjustedPtr                            = const_cast<int (X::**)()>(&null_ptr_rep);
    } else {
      static int X::* const null_ptr_rep = nullptr;
      adjustedPtr                        = const_cast<int X::**>(&null_ptr_rep);
    }
    return true;
  }

  // bullet 1
  if (__pbase_type_info::can_catch(thrown_type, adjustedPtr))
    return true;

  const __pointer_to_member_type_info* thrown_pointer_type =
      dynamic_cast<const __pointer_to_member_type_info*>(thrown_type);
  if (thrown_pointer_type == 0)
    return false;
  if (thrown_pointer_type->__flags & ~__flags & __no_remove_flags_mask)
    return false;
  if (__flags & ~thrown_pointer_type->__flags & __no_add_flags_mask)
    return false;
  if (!is_equal(__pointee, thrown_pointer_type->__pointee, false))
    return false;
  if (is_equal(__context, thrown_pointer_type->__context, false))
    return true;

  // [except.handle] does not allow the pointer-to-member conversions mentioned
  // in [mem.conv] to take place. For this reason we don't check Derived->Base
  // for Derived->Base conversions.

  return false;
}

inline bool __pointer_to_member_type_info::can_catch_nested(const __shim_type_info* thrown_type) const {
  const __pointer_to_member_type_info* thrown_member_ptr_type =
      dynamic_cast<const __pointer_to_member_type_info*>(thrown_type);
  if (thrown_member_ptr_type == 0)
    return false;
  if (~__flags & thrown_member_ptr_type->__flags)
    return false;
  if (!is_equal(__pointee, thrown_member_ptr_type->__pointee, false))
    return false;
  if (!is_equal(__context, thrown_member_ptr_type->__context, false))
    return false;
  return true;
}

// dynamic_cast implementation
// ===========================

struct derived_object_info {
  const void* dynamic_ptr;
  const __class_type_info* dynamic_type;
  std::ptrdiff_t offset_to_derived;
};

/// A helper function that gets (dynamic_ptr, dynamic_type, offset_to_derived) from static_ptr.
static derived_object_info dyn_cast_get_derived_info(const void* static_ptr) {
  derived_object_info info;
#if __has_feature(cxx_abi_relative_vtable)
  // The vtable address will point to the first virtual function, which is 8
  // bytes after the start of the vtable (4 for the offset from top + 4 for
  // the typeinfo component).
  const int32_t* vtable  = *reinterpret_cast<const int32_t* const*>(static_ptr);
  info.offset_to_derived = static_cast<std::ptrdiff_t>(vtable[-2]);
  info.dynamic_ptr       = static_cast<const char*>(static_ptr) + info.offset_to_derived;

  // The typeinfo component is now a relative offset to a proxy.
  int32_t offset_to_ti_proxy     = vtable[-1];
  const uint8_t* ptr_to_ti_proxy = reinterpret_cast<const uint8_t*>(vtable) + offset_to_ti_proxy;
  info.dynamic_type              = *(reinterpret_cast<const __class_type_info* const*>(ptr_to_ti_proxy));
#else
  void** vtable          = strip_vtable(*static_cast<void** const*>(static_ptr));
  info.offset_to_derived = reinterpret_cast<ptrdiff_t>(vtable[-2]);
  info.dynamic_ptr       = static_cast<const char*>(static_ptr) + info.offset_to_derived;
  info.dynamic_type      = static_cast<const __class_type_info*>(vtable[-1]);
#endif
  return info;
}

static const void* cast_to_most_derived(downcast_info di, derived_object_info doi, std::ptrdiff_t src2dst_offset) {
  // Go through the possible hints first:

  // dst_ptr is a known offset from src, so this cast succeeds iff we are at that offset.
  if (src2dst_offset >= 0) {
    if (doi.offset_to_derived != -src2dst_offset)
      return nullptr;
    return doi.dynamic_ptr;
  }

  // static_type is not a public base of dst_type.
  if (src2dst_offset == -2)
    return nullptr;

  // We don't have any information about the position of static_type, so we have to fall back to searching through the
  // DAG for the static_ptr.
  auto res = doi.dynamic_type->try_downcast_slow<false>(di, doi.dynamic_ptr, true);
  if (res == downcast_result::is_public)
    return doi.dynamic_ptr;

#ifdef _LIBCXXABI_FORGIVING_DYNAMIC_CAST
  // We didn't find the static_type, even on a private path, so something went wrong. Try again, but this time do string
  // comparisons instead of assuming that all types have appropriate visibility.
  if (res == downcast_result::not_found) {
    // Log that something went wrong, but not every time, since that's prohibitively expensive.
    static_assert(std::atomic<size_t>::is_always_lock_free);
    static std::atomic<size_t> error_count(0);
    size_t error_count_snapshot = error_count.fetch_add(1, std::memory_order_relaxed);
    if ((error_count_snapshot & (error_count_snapshot - 1)) == 0)
      syslog(LOG_ERR,
             "dynamic_cast error 1: Both of the following type_info's "
             "should have public visibility. At least one of them is hidden. %s"
             ", %s.\n",
             di.static_type->name(),
             doi.dynamic_type->name());

    auto forgiving_res = doi.dynamic_type->try_downcast_slow<true>(di, doi.dynamic_ptr, true);
    if (forgiving_res == downcast_result::is_public)
      return doi.dynamic_ptr;
  }
#endif

  return nullptr;
}

#pragma GCC diagnostic push
// __dynamic_cast is called by the compiler, so there is no prototype
#pragma GCC diagnostic ignored "-Wmissing-prototypes"

// __dynamic_cast

// static_ptr: pointer to an object of type static_type; nonnull, and since the
//   object is polymorphic, *(void**)static_ptr is a virtual table pointer.
//   static_ptr is &v in the expression dynamic_cast<T>(v).
// static_type: static type of the object pointed to by static_ptr.
// dst_type: destination type of the cast (the "T" in "dynamic_cast<T>(v)").
// src2dst_offset: a static hint about the location of the
//                 source subobject with respect to the complete object;
//                 special negative values are:
//                     -1: no hint
//                     -2: static_type is not a public base of dst_type
//                     -3: static_type is a multiple public base type but never a
//                         virtual base type
//                 otherwise, the static_type type is a unique public nonvirtual
//                 base type of dst_type at offset src2dst_offset from the
//                 origin of dst_type.
//
// (dynamic_ptr, dynamic_type) are the run time type of the complete object
// referred to by static_ptr and a pointer to it.  These can be found from
// static_ptr for polymorphic types.
// static_type is guaranteed to be a polymorphic type.
//
// (dynamic_ptr, dynamic_type) is the root of a DAG that grows upward.  Each
// node of the tree represents a base class/object of its parent (or parents) below.
// Each node is uniquely represented by a pointer to the object, and a pointer
// to a type_info - its type.  Different nodes may have the same pointer and
// different nodes may have the same type.  But only one node has a specific
// (pointer-value, type) pair.  In C++ two objects of the same type can not
// share the same address.
//
// There are two flavors of nodes which have the type dst_type:
//    1.  Those that are derived from (below) (static_ptr, static_type).
//    2.  Those that are not derived from (below) (static_ptr, static_type).
//
// Invariants of the DAG:
//
// There is at least one path from the root (dynamic_ptr, dynamic_type) to
// the node (static_ptr, static_type).  This path may or may not be public.
// There may be more than one such path (some public some not).  Such a path may
// or may not go through a node having type dst_type.
//
// No node of type T appears above a node of the same type.  That means that
// there is only one node with dynamic_type.  And if dynamic_type == dst_type,
// then there is only one dst_type in the DAG.
//
// No node of type dst_type appears above a node of type static_type.  Such
// DAG's are possible in C++, but the compiler computes those dynamic_casts at
// compile time, and only calls __dynamic_cast when dst_type lies below
// static_type in the DAG.
//
// dst_type != static_type:  The compiler computes the dynamic_cast in this case too.
// dynamic_type != static_type:  The compiler computes the dynamic_cast in this case too.
//
// Returns:
//
// If there is exactly one dst_type of flavor 1, and
//    If there is a public path from that dst_type to (static_ptr, static_type), or
//    If there are 0 dst_types of flavor 2, and there is a public path from
//        (dynamic_ptr, dynamic_type) to (static_ptr, static_type) and a public
//        path from (dynamic_ptr, dynamic_type) to the one dst_type, then return
//        a pointer to that dst_type.
// Else if there are 0 dst_types of flavor 1 and exactly 1 dst_type of flavor 2, and
//    if there is a public path from (dynamic_ptr, dynamic_type) to
//    (static_ptr, static_type) and a public path from (dynamic_ptr, dynamic_type)
//    to the one dst_type, then return a pointer to that one dst_type.
// Else return nullptr.
//
// If dynamic_type == dst_type, then the above algorithm collapses to the
// following cheaper algorithm:
//
// If there is a public path from (dynamic_ptr, dynamic_type) to
//    (static_ptr, static_type), then return dynamic_ptr.
// Else return nullptr.

extern "C" _LIBCXXABI_FUNC_VIS const void*
__dynamic_cast(const void* static_ptr,
               const __class_type_info* static_type,
               const __class_type_info* dst_type,
               std::ptrdiff_t src2dst_offset) {
  auto doi                                            = dyn_cast_get_derived_info(static_ptr);
  auto [dynamic_ptr, dynamic_type, offset_to_derived] = doi;

  downcast_info di{
      .static_type    = static_type,
      .static_ptr     = static_ptr,
      .src2dst_offset = src2dst_offset,
  };

  // Optimzie for cast-to-most-derived-object. We can skip some virtual function calls for this common case.
  if (is_equal(dynamic_type, dst_type, false))
    return cast_to_most_derived(di, doi, src2dst_offset);

  search_for_dst_info sfdi{
      di,
      .dst_type = dst_type,
  };

  auto dst_ptr_result = dynamic_type->search_for_dst_ptr<false>(sfdi, dynamic_ptr, true);

  if (dst_ptr_result.is_base && dst_ptr_result.dst_to_static_is_public) {
    return dst_ptr_result.ptr;
  }

  if (!dst_ptr_result.ptr || !dst_ptr_result.dynamic_to_dst_is_public)
    return nullptr;

  // We found a public dst_type, but it's not derived from static_ptr. Try to do a sidecast.
  search_for_static_info sfsi{
      .static_ptr  = static_ptr,
      .static_type = static_type,
  };

  if (dynamic_type->search_for_static_ptr<false>(sfsi, dynamic_ptr, true) == search_for_static_result::is_public)
    return dst_ptr_result.ptr;

  return nullptr;
}

#pragma GCC diagnostic pop

// downcast implementation
// -----------------------

// Simple case: no base classes
template <bool use_strcmp>
inline downcast_result
__class_type_info::try_downcast_impl(const downcast_info& info, const void* current_ptr, bool is_public) const {
  if (is_equal(this, info.static_type, use_strcmp) && current_ptr == info.static_ptr)
    return is_public ? downcast_result::is_public : downcast_result::is_private;
  return downcast_result::not_found;
}

// Simple case: single base class at offset 0 with public non-virtual inheritance
template <bool use_strcmp>
inline downcast_result
__si_class_type_info::try_downcast_impl(const downcast_info& info, const void* current_ptr, bool is_public) const {
  if (is_equal(this, info.static_type, use_strcmp) && current_ptr == info.static_ptr)
    return is_public ? downcast_result::is_public : downcast_result::is_private;
  return __base_type->try_downcast_slow<use_strcmp>(info, current_ptr, is_public);
}

// General case:
// At least 1 base class, possibly with virtual inheritance
static ptrdiff_t update_offset_to_base(const char* vtable, ptrdiff_t offset_to_base) {
#if __has_feature(cxx_abi_relative_vtable)
  // VTable components are 32 bits in the relative vtables ABI.
  return *reinterpret_cast<const int32_t*>(vtable + offset_to_base);
#else
  return *reinterpret_cast<const ptrdiff_t*>(vtable + offset_to_base);
#endif
}

template <bool use_strcmp>
inline downcast_result
__base_class_type_info::try_downcast(const downcast_info& info, const void* current_ptr, bool is_public) const {
  ptrdiff_t offset_to_base = __offset_flags >> __offset_shift;
  if (__offset_flags & __virtual_mask) {
    if (info.src2dst_offset == -3)
      return downcast_result::not_found;
    const char* vtable = strip_vtable(*static_cast<const char* const*>(current_ptr));
    offset_to_base     = update_offset_to_base(vtable, offset_to_base);
  }
  return __base_type->try_downcast_slow<use_strcmp>(
      info, static_cast<const char*>(current_ptr) + offset_to_base, is_public && (__offset_flags & __public_mask));
}

template <bool use_strcmp>
inline downcast_result
__vmi_class_type_info::try_downcast_impl(const downcast_info& info, const void* current_ptr, bool is_public) const {
  if (is_equal(this, info.static_type, use_strcmp) && current_ptr == info.static_ptr)
    return is_public ? downcast_result::is_public : downcast_result::is_private;

  auto result = downcast_result::not_found;

  // Iterating backwards avoids storing an end iterator in a register.
  const __base_class_type_info* iter = __base_info + __base_count - 1;
  do {
    downcast_result res = iter->try_downcast<use_strcmp>(info, current_ptr, is_public);
    switch (res) {
    [[likely]] case downcast_result::not_found:
      continue;

    case downcast_result::is_private: {
      result = downcast_result::is_private;

      // If there is no diamond, there is only a single path to static_ptr and we found it. No need to look further.
      if (!(__flags & __diamond_shaped_mask))
        return result;
      continue;
    }

    case downcast_result::is_public:
      return res;

    case downcast_result::different_static_ptr: {
      if (result < downcast_result::different_static_ptr) {
        result = downcast_result::different_static_ptr;

        // If there are no repeated types above '*this', we can stop searching.
        if (!(__flags & __non_diamond_repeat_mask))
          return result;
      }
      continue;
    }
    }
    __builtin_unreachable();
  } while (iter-- != __base_info);

  return result;
}

template <bool use_strcmp>
downcast_result __class_type_info::try_downcast(const downcast_info &info, const void *current_ptr) const {
  if (info.src2dst_offset >= 0) {
    if (static_cast<const char*>(current_ptr) + info.src2dst_offset == info.static_ptr)
      return downcast_result::is_public;
    return downcast_result::different_static_ptr;
  }
  return try_downcast_slow<use_strcmp>(info, current_ptr, true);
}

// search_for_dst_ptr implementation
// ---------------------------------

template <bool use_strcmp>
inline search_for_dst_result __class_type_info::search_for_dst_ptr_impl(
    const search_for_dst_info& info, const void* current_ptr, bool is_public) const {
  if (is_equal(this, info.dst_type, use_strcmp)) {
    auto res = try_downcast<use_strcmp>(info, current_ptr);
    if (res >= downcast_result::is_private)
      return {current_ptr, is_public, true, res == downcast_result::is_public};
    return {current_ptr, is_public, false, false};
  }
  return search_for_dst_result::not_found;
}

template <bool use_strcmp>
inline search_for_dst_result __si_class_type_info::search_for_dst_ptr_impl(
    const search_for_dst_info& info, const void* current_ptr, bool is_public) const {
  if (is_equal(this, info.dst_type, use_strcmp)) {
    auto res = try_downcast<use_strcmp>(info, current_ptr);
    if (res >= downcast_result::is_private)
      return {current_ptr, is_public, true, res == downcast_result::is_public};
    return {current_ptr, is_public, false, false};
  }
  return __base_type->search_for_dst_ptr<use_strcmp>(info, current_ptr, is_public);
}

template <bool use_strcmp>
inline search_for_dst_result __base_class_type_info::search_for_dst_ptr(
    const search_for_dst_info& info, const void* current_ptr, bool is_public) const {
  ptrdiff_t offset_to_base = __offset_flags >> __offset_shift;
  if (__offset_flags & __virtual_mask) {
    const char* vtable = strip_vtable(*static_cast<const char* const*>(current_ptr));
    offset_to_base     = update_offset_to_base(vtable, offset_to_base);
  }
  return __base_type->search_for_dst_ptr<use_strcmp>(
      info, static_cast<const char*>(current_ptr) + offset_to_base, is_public && (__offset_flags & __public_mask));
}

template <bool use_strcmp>
inline search_for_dst_result __vmi_class_type_info::search_for_dst_ptr_impl(
    const search_for_dst_info& info, const void* current_ptr, bool is_public) const {
  if (is_equal(this, info.dst_type, use_strcmp)) {
    auto res = try_downcast<use_strcmp>(info, current_ptr);
    if (res >= downcast_result::is_private)
      return {current_ptr, is_public, true, res == downcast_result::is_public};
    return {current_ptr, is_public, false, false};
  }

  const __base_class_type_info* iter = __base_info + __base_count - 1;
  auto result                        = search_for_dst_result::not_found;
  do {
    auto res = iter->search_for_dst_ptr<use_strcmp>(info, current_ptr, is_public);
    if (!res.ptr) [[likely]] {
      if (res.dynamic_to_dst_is_public) {
        if (res == search_for_dst_result::ambiguous(false)) {
          if (!result.is_base)
            result = res;
        } else {
          return res;
        }
      }

      continue;
    }

    if (result.ptr || result.dynamic_to_dst_is_public) {
      // We've already found a dst_type. Merge the information and try to return if possible.

      // We found the dst_ptr which derives from static_ptr.
      if (res.is_base) {
        // If we have the same base in multiple objects of the same derived type, we have an ambiguous cast.
        if (result.is_base) {
          if (result.ptr != res.ptr)
            return search_for_dst_result::ambiguous(true);
          if (res.dst_to_static_is_public)
            result.dst_to_static_is_public = true;
        } else {
          // Update our current result.
          result = res;
        }
        continue;
      }

      // If we already have a dst_ptr derived from static_ptr we only try to make it more public.
      // Don't bother with side casts anymore.
      if (result.is_base)
        continue;

      // If we found two potential side casts, the cast is now ambiguous. This is only relevant if we don't find a
      // dst_type which derives from static_ptr, so keep looking for now.
      if (result.ptr != res.ptr)
        result = search_for_dst_result::ambiguous(false);
      else if (res.dynamic_to_dst_is_public) {
        // We found the same dst_type, but on a potentially more public path this time.
        result.dynamic_to_dst_is_public = true;
      }
    } else {
      // This is the first dst_type we've found.

      result = res;

      // If there are no repeated types above '*this' and
      // - we found a public base, or
      // - there is no virtual inheritance diamond
      //  we can stop searching.
      if (!(__flags & __non_diamond_repeat_mask) && (res.dynamic_to_dst_is_public || !(__flags & __diamond_shaped_mask)))
        return result;
    }
  } while (iter-- != __base_info);
  return result;
}

// search_for_static_ptr implementation
// ------------------------------------

template <bool use_strcmp>
inline search_for_static_result __class_type_info::search_for_static_ptr_impl(
    const search_for_static_info& info, const void* current_ptr, bool is_public) const {
  if (!is_equal(this, info.static_type, use_strcmp))
    return search_for_static_result::not_found;
  if (info.static_ptr != current_ptr)
    return search_for_static_result::different_static_ptr;
  return is_public ? search_for_static_result::is_public : search_for_static_result::is_private;
}

template <bool use_strcmp>
inline search_for_static_result __si_class_type_info::search_for_static_ptr_impl(
    const search_for_static_info& info, const void* current_ptr, bool is_public) const {
  if (is_equal(this, info.static_type, use_strcmp)) {
    if (info.static_ptr == current_ptr)
      return is_public ? search_for_static_result::is_public : search_for_static_result::is_private;
    return search_for_static_result::different_static_ptr;
  }
  return __base_type->search_for_static_ptr<use_strcmp>(info, current_ptr, is_public);
}

template <bool use_strcmp>
inline search_for_static_result __base_class_type_info::search_for_static_ptr(
    const search_for_static_info& info, const void* current_ptr, bool is_public) const {
  ptrdiff_t offset_to_base = __offset_flags >> __offset_shift;
  if (__offset_flags & __virtual_mask) {
    const char* vtable = strip_vtable(*static_cast<const char* const*>(current_ptr));
    offset_to_base     = update_offset_to_base(vtable, offset_to_base);
  }
  return __base_type->search_for_static_ptr<use_strcmp>(
      info, static_cast<const char*>(current_ptr) + offset_to_base, is_public && (__offset_flags & __public_mask));
}

template <bool use_strcmp>
inline search_for_static_result __vmi_class_type_info::search_for_static_ptr_impl(
    const search_for_static_info& info, const void* current_ptr, bool is_public) const {
  if (is_equal(this, info.static_type, use_strcmp)) {
    if (info.static_ptr == current_ptr)
      return is_public ? search_for_static_result::is_public : search_for_static_result::is_private;
    return search_for_static_result::not_found;
  }

  const __base_class_type_info* iter = __base_info + __base_count - 1;
  auto result                        = search_for_static_result::not_found;
  do {
    auto res = iter->search_for_static_ptr<use_strcmp>(info, current_ptr, is_public);
    switch (res) {
    [[likely]] case search_for_static_result::not_found:
      continue;

    case search_for_static_result::different_static_ptr: {
      // If there are no repeated types above '*this' we can stop searching. static_ptr can't be there.
      if (!(__flags & __non_diamond_repeat_mask))
        return search_for_static_result::different_static_ptr;
      if (result < search_for_static_result::different_static_ptr)
        result = search_for_static_result::different_static_ptr;
      continue;
    }

    case search_for_static_result::is_private: {
      // If there is no diamond we can stop searching, since the path won't become more public.
      if (!(__flags & __diamond_shaped_mask))
        return search_for_static_result::is_private;
      result = search_for_static_result::is_private;
      continue;
    }

    case search_for_static_result::is_public:
      return search_for_static_result::is_public;
    }
    __builtin_unreachable();
  } while (iter-- != __base_info);
  return result;
}

} // namespace __cxxabiv1
