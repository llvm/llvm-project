//===-- GNUstepFormatters.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "GNUstepFormatters.h"

#include "Plugins/LanguageRuntime/ObjC/GNUstepObjCRuntime/GNUstepObjCRuntime.h"
#include "Plugins/LanguageRuntime/ObjC/ObjCLanguageRuntime.h"
#include "lldb/DataFormatters/FormattersHelpers.h"
#include "lldb/DataFormatters/TypeSummary.h"
#include "lldb/Target/Process.h"
#include "lldb/Utility/Stream.h"
#include "llvm/Support/Error.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::formatters;

/// The GNUstep runtime of the process \p valobj belongs to, if that is the
/// process's Objective-C runtime.
static GNUstepObjCRuntime *GetGNUstepRuntime(ValueObject &valobj) {
  ProcessSP process_sp = valobj.GetProcessSP();
  if (!process_sp)
    return nullptr;
  return llvm::dyn_cast_or_null<GNUstepObjCRuntime>(
      ObjCLanguageRuntime::Get(*process_sp));
}

bool lldb_private::formatters::IsGNUstepObjCRuntime(ValueObject &valobj) {
  return GetGNUstepRuntime(valobj) != nullptr;
}

ValueObjectSP lldb_private::formatters::GNUstepGetIvar(ValueObject &valobj,
                                                       llvm::StringRef name) {
  // Formatters usually receive the dynamic value already, but the static
  // value arrives when a provider registered under an abstract class name
  // (NSString) dispatches here; the ivars live on the concrete class, so ask
  // for the dynamic value in that case.
  ValueObjectSP object_sp = valobj.GetSP();
  if (!object_sp)
    return {};
  // A summary runs on the value the synthetic children were attached to,
  // whose "children" are the elements; the ivars are on the value beneath.
  if (ValueObjectSP non_synthetic_sp = object_sp->GetNonSyntheticValue())
    object_sp = non_synthetic_sp;
  if (ValueObjectSP dynamic_sp =
          object_sp->GetDynamicValue(lldb::eDynamicDontRunTarget))
    object_sp = dynamic_sp;
  return object_sp->GetChildMemberWithName(name);
}

// --- Small object decoding -------------------------------------------------

std::optional<std::string>
lldb_private::formatters::GNUstepDecodeTinyString(uint64_t ptr,
                                                  uint32_t pointer_size) {
  // A 32-bit pointer has one tag bit, so tag 4 cannot be encoded and there
  // are no tiny strings to find.
  if (pointer_size != 8)
    return std::nullopt;
  if ((ptr & g_gnustep_small_object_mask_64) != 4)
    return std::nullopt;
  // struct { uintptr_t char0..char7 : 7 each; length : 5; tag : 3; }: the
  // characters occupy the high bits, character i at bits [57-7i, 64-7i).
  const uint64_t length = (ptr >> 3) & 0x1f;
  // Nine means eight characters and an implicit terminator.
  if (length > 9)
    return std::nullopt;
  std::string result;
  for (uint64_t i = 0; i < length && i < 8; ++i)
    result.push_back(static_cast<char>((ptr >> (57 - 7 * i)) & 0x7f));
  return result;
}

template <bool is_sel_ptr>
bool lldb_private::formatters::GNUstepObjCSELSummaryProvider(
    ValueObject &valobj, Stream &stream, const TypeSummaryOptions &options) {
  ProcessSP process_sp = valobj.GetProcessSP();
  if (!process_sp)
    return false;
  auto *runtime = llvm::dyn_cast_or_null<GNUstepObjCRuntime>(
      ObjCLanguageRuntime::Get(*process_sp));
  if (!runtime)
    return false;

  // Apple's provider special-cases SEL* by loading through the pointer; a
  // plain SEL holds the selector's address as its value.
  lldb::addr_t sel_addr = LLDB_INVALID_ADDRESS;
  if (is_sel_ptr) {
    const lldb::addr_t ptr_addr =
        valobj.GetValueAsUnsigned(LLDB_INVALID_ADDRESS);
    if (ptr_addr == LLDB_INVALID_ADDRESS)
      return false;
    llvm::Expected<lldb::addr_t> pointee =
        process_sp->ReadPointerFromMemory(ptr_addr);
    if (!pointee) {
      llvm::consumeError(pointee.takeError());
      return false;
    }
    sel_addr = *pointee;
  } else {
    sel_addr = valobj.GetValueAsUnsigned(LLDB_INVALID_ADDRESS);
  }
  if (sel_addr == 0 || sel_addr == LLDB_INVALID_ADDRESS)
    return false;

  ConstString name = runtime->GetSelectorName(sel_addr);
  if (!name)
    return false;
  stream.Printf("\"%s\"", name.AsCString(""));
  return true;
}

template bool lldb_private::formatters::GNUstepObjCSELSummaryProvider<true>(
    ValueObject &, Stream &, const TypeSummaryOptions &);
template bool lldb_private::formatters::GNUstepObjCSELSummaryProvider<false>(
    ValueObject &, Stream &, const TypeSummaryOptions &);

// --- Registration ----------------------------------------------------------

void lldb_private::formatters::LoadGNUstepFormatters(
    TypeCategoryImplSP objc_category_sp) {
  if (!objc_category_sp)
    return;

  // A value's summary stands for it, as Apple's do for these classes. Its
  // ivars are gnustep-base's representation, not something to browse: a
  // string's storage union, for one, shows 8-bit contents as UTF-16 garbage.
  TypeSummaryImpl::Flags value_flags;
  value_flags.SetCascades(true)
      .SetSkipPointers(false)
      .SetSkipReferences(false)
      .SetDontShowChildren(true)
      .SetDontShowValue(false)
      .SetShowMembersOneLiner(false)
      .SetHideItemNames(false);

  // The names below are gnustep-base's concrete classes: the runtime reports
  // them for a value and ObjCLanguage offers them as formatter candidates.
  // Placeholder classes are omitted on purpose; they are what +alloc returns
  // before -init has run and carry no contents.

  // Strings (Source/GSString.m, Headers/Foundation/NSString.h).
  static constexpr const char *g_string_classes[] = {
      "GSTinyString",    "NSConstantString",   "GSString",
      "GSCString",       "GSUnicodeString",    "GSCInlineString",
      "GSUInlineString", "GSCBufferString",    "GSUnicodeBufferString",
      "GSCSubString",    "GSUnicodeSubString", "GSMutableString",
  };
  for (const char *name : g_string_classes)
    AddCXXSummary(objc_category_sp, GNUstepNSStringSummaryProvider,
                  "GNUstep NSString summary provider", name, value_flags);

  // Not covered: NSURL. gnustep-base declares its ivars behind
  // GS_EXPOSE(NSURL), so they are in neither the debug info nor the
  // __objc_ivar_offset symbols of a normal build; `po` still describes it.
}
