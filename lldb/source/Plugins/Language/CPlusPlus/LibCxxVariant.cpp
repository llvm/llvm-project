//===-- LibCxxVariant.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LibCxxVariant.h"
#include "LibCxx.h"
#include "lldb/DataFormatters/FormattersHelpers.h"
#include "lldb/Symbol/CompilerType.h"
#include "lldb/Utility/LLDBAssert.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <optional>

using namespace lldb;
using namespace lldb_private;

// libc++ variant implementation contains two members that we care about both
// are contained in the __impl member.
// - __index which tells us which of the variadic template types is the active
//   type for the variant
// - __data is a variadic union (`__union<_Trait, _Index, _Types...>`).
//   In older libc++ versions (for all sizes) and in newer libc++ versions for
//   nodes with at most 8 alternatives, it is a singly-linked union:
//   - __head which refers to the leading non-pack type (`__alt<_Index, _Tp>`)
//     - __value refers to the actual value contained
//   - __tail which refers to the remaining pack types
//   In newer libc++ versions, nodes with more than 8 alternatives are split
//   into a balanced tree of contiguous `__union` children named `__c0_`,
//   `__c1_`, ..., `__c7_`, terminating in `__head`/`__tail` leaves.
//
// e.g. given std::variant<int,double,char> v1
//
// (lldb) frame var -R v1.__impl.__data
//(... __union<... 0, int, double, char>) v1.__impl.__data = {
// ...
//  __head = {
//    __value = ...
//  }
//  __tail = {
//  ...
//    __head = {
//      __value = ...
//    }
//    __tail = {
//    ...
//      __head = {
//        __value = ...
//  ...
//
// So given
// - __index equal to 0 the active value is contained in
//
//     __data.__head.__value
//
// - __index equal to 1 the active value is contained in
//
//     __data.__tail.__head.__value
//
// - __index equal to 2 the active value is contained in
//
//      __data.__tail.__tail.__head.__value
//

namespace {
// libc++ std::variant index could have one of three states
// 1) Valid, we can obtain it and its not variant_npos
// 2) Invalid, we can't obtain it or it is not a type we expect
// 3) NPos, its value is variant_npos which means the variant has no value
enum class LibcxxVariantIndexValidity { Valid, Invalid, NPos };

uint64_t VariantNposValue(uint64_t index_byte_size) {
  switch (index_byte_size) {
  case 1:
    return static_cast<uint8_t>(-1);
  case 2:
    return static_cast<uint16_t>(-1);
  case 4:
    return static_cast<uint32_t>(-1);
  }
  lldbassert(false && "Unknown index type size");
  return static_cast<uint32_t>(-1); // Fallback to stable ABI type.
}

LibcxxVariantIndexValidity
LibcxxVariantGetIndexValidity(ValueObjectSP &impl_sp) {
  ValueObjectSP index_sp(impl_sp->GetChildMemberWithName("__index"));

  if (!index_sp)
    return LibcxxVariantIndexValidity::Invalid;

  // In the stable ABI, the type of __index is just int.
  // In the unstable ABI, where _LIBCPP_ABI_VARIANT_INDEX_TYPE_OPTIMIZATION is
  // enabled, the type can either be unsigned char/short/int depending on
  // how many variant types there are.
  // We only need to do this here when comparing against npos, because npos is
  // just `-1`, but that translates to different unsigned values depending on
  // the byte size.
  CompilerType index_type = index_sp->GetCompilerType();

  llvm::Expected<uint64_t> index_type_bytes = index_type.GetByteSize(nullptr);
  if (!index_type_bytes) {
    LLDB_LOG_ERRORV(GetLog(LLDBLog::DataFormatters),
                    index_type_bytes.takeError(), "{0}");
    if (!index_type_bytes)
      return LibcxxVariantIndexValidity::Invalid;
  }
  uint64_t npos_value = VariantNposValue(*index_type_bytes);
  uint64_t index_value = index_sp->GetValueAsUnsigned(0);

  if (index_value == npos_value)
    return LibcxxVariantIndexValidity::NPos;

  return LibcxxVariantIndexValidity::Valid;
}

std::optional<uint64_t> LibcxxVariantIndexValue(ValueObjectSP &impl_sp) {
  ValueObjectSP index_sp(impl_sp->GetChildMemberWithName("__index"));

  if (!index_sp)
    return {};

  return {index_sp->GetValueAsUnsigned(0)};
}

ValueObjectSP LibcxxVariantGetNthHead(ValueObjectSP &impl_sp, uint64_t index) {
  ValueObjectSP current_level(impl_sp->GetChildMemberWithName("__data"));
  uint64_t remaining = index;

  while (current_level) {
    // Linear/leaf layout: `__head` holds element 0 and `__tail` holds the rest.
    // Used for all variants in older libc++ versions and for nodes with at most
    // 8 alternatives in the tree layout.
    if (remaining == 0) {
      if (ValueObjectSP head_sp =
              current_level->GetChildMemberWithName("__head"))
        return head_sp;
    } else if (ValueObjectSP tail_sp =
                   current_level->GetChildMemberWithName("__tail")) {
      current_level = std::move(tail_sp);
      --remaining;
      continue;
    }

    // Tree branch layout: `__c0_`, `__c1_`, ..., `__c{K-1}_` partition the
    // node's N alternatives into contiguous `__union<_Trait, _Index,
    // _Types...>` slices `[(N * i) / K, (N * (i + 1)) / K)`, matching libc++'s
    // `__b1_`..
    // `__b7_` split points. Compute the active child from `current_level`'s own
    // template argument count rather than querying inactive sibling children:
    // under Clang's constructor-based debug-info homing, unconstructed sibling
    // unions of a non-standard-layout variant are emitted as
    // `DW_AT_declaration`, so `GetNumTemplateArguments` returns 0 for them,
    // whereas every `__union` along the active path was constructed and is
    // complete.
    llvm::SmallVector<size_t, 8> child_indices;
    llvm::SmallString<16> child_name;
    for (uint32_t i = 0;; ++i) {
      child_name.clear();
      llvm::raw_svector_ostream(child_name) << "__c" << i << '_';
      llvm::Expected<size_t> child_idx =
          current_level->GetIndexOfChildWithName(child_name);
      if (!child_idx) {
        llvm::consumeError(child_idx.takeError());
        break;
      }
      child_indices.push_back(*child_idx);
    }
    if (child_indices.empty())
      return ValueObjectSP{};

    CompilerType node_type =
        current_level->GetCompilerType().GetCanonicalType();
    if (!node_type)
      return ValueObjectSP{};

    size_t num_args = node_type.GetNumTemplateArguments(/*expand_pack=*/true);
    if (num_args < 2)
      return ValueObjectSP{};

    uint64_t node_count = num_args - 2;
    uint64_t num_children = child_indices.size();
    if (remaining >= node_count || node_count < num_children ||
        num_children > UINT32_MAX)
      return ValueObjectSP{};

    // Compute floor(node_count * k / num_children) without 64-bit overflow.
    uint64_t q = node_count / num_children;
    uint64_t r = node_count % num_children;
    uint64_t start = 0;
    ValueObjectSP next_level;
    for (uint64_t i = 0; i < num_children; ++i) {
      uint64_t k = i + 1;
      uint64_t end =
          (k == num_children) ? node_count : q * k + (r * k) / num_children;
      if (remaining < end) {
        remaining -= start;
        next_level = current_level->GetChildAtIndex(
            static_cast<uint32_t>(child_indices[i]));
        break;
      }
      start = end;
    }
    current_level = std::move(next_level);
  }

  return ValueObjectSP{};
}
} // namespace

namespace lldb_private {
namespace formatters {
bool LibcxxVariantSummaryProvider(ValueObject &valobj, Stream &stream,
                                  const TypeSummaryOptions &options) {
  ValueObjectSP valobj_sp(valobj.GetNonSyntheticValue());
  if (!valobj_sp)
    return false;

  ValueObjectSP impl_sp = GetChildMemberWithName(
      *valobj_sp, {ConstString("__impl_"), ConstString("__impl")});

  if (!impl_sp)
    return false;

  LibcxxVariantIndexValidity validity = LibcxxVariantGetIndexValidity(impl_sp);

  if (validity == LibcxxVariantIndexValidity::Invalid)
    return false;

  if (validity == LibcxxVariantIndexValidity::NPos) {
    stream.Printf(" No Value");
    return true;
  }

  auto optional_index_value = LibcxxVariantIndexValue(impl_sp);

  if (!optional_index_value)
    return false;

  uint64_t index_value = *optional_index_value;

  ValueObjectSP nth_head = LibcxxVariantGetNthHead(impl_sp, index_value);

  if (!nth_head)
    return false;

  CompilerType head_type = nth_head->GetCompilerType();

  if (!head_type)
    return false;

  CompilerType template_type = head_type.GetTypeTemplateArgument(1);

  if (!template_type)
    return false;

  stream << " Active Type = " << template_type.GetDisplayTypeName() << " ";

  return true;
}
} // namespace formatters
} // namespace lldb_private

namespace {
class VariantFrontEnd : public SyntheticChildrenFrontEnd {
public:
  VariantFrontEnd(ValueObject &valobj) : SyntheticChildrenFrontEnd(valobj) {
    Update();
  }

  lldb::ChildCacheState Update() override;
  llvm::Expected<uint32_t> CalculateNumChildren() override { return m_size; }
  ValueObjectSP GetChildAtIndex(uint32_t idx) override;

private:
  size_t m_size = 0;
};
} // namespace

lldb::ChildCacheState VariantFrontEnd::Update() {
  m_size = 0;
  ValueObjectSP impl_sp = formatters::GetChildMemberWithName(
      m_backend, {ConstString("__impl_"), ConstString("__impl")});
  if (!impl_sp)
    return lldb::ChildCacheState::eRefetch;

  LibcxxVariantIndexValidity validity = LibcxxVariantGetIndexValidity(impl_sp);

  if (validity == LibcxxVariantIndexValidity::Invalid)
    return lldb::ChildCacheState::eRefetch;

  if (validity == LibcxxVariantIndexValidity::NPos)
    return lldb::ChildCacheState::eReuse;

  m_size = 1;

  return lldb::ChildCacheState::eRefetch;
}

ValueObjectSP VariantFrontEnd::GetChildAtIndex(uint32_t idx) {
  if (idx >= m_size)
    return {};

  ValueObjectSP impl_sp = formatters::GetChildMemberWithName(
      m_backend, {ConstString("__impl_"), ConstString("__impl")});
  if (!impl_sp)
    return {};

  auto optional_index_value = LibcxxVariantIndexValue(impl_sp);

  if (!optional_index_value)
    return {};

  uint64_t index_value = *optional_index_value;

  ValueObjectSP nth_head = LibcxxVariantGetNthHead(impl_sp, index_value);

  if (!nth_head)
    return {};

  CompilerType head_type = nth_head->GetCompilerType();

  if (!head_type)
    return {};

  CompilerType template_type = head_type.GetTypeTemplateArgument(1);

  if (!template_type)
    return {};

  ValueObjectSP head_value(nth_head->GetChildMemberWithName("__value"));

  if (!head_value)
    return {};

  return head_value->Clone("Value");
}

SyntheticChildrenFrontEnd *
formatters::LibcxxVariantFrontEndCreator(CXXSyntheticChildren *,
                                         lldb::ValueObjectSP valobj_sp) {
  if (valobj_sp)
    return new VariantFrontEnd(*valobj_sp);
  return nullptr;
}
