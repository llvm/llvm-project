//===-- GNUstepObjCClassDescriptor.cpp ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "GNUstepObjCClassDescriptor.h"
#include "GNUstepObjCRuntime.h"

#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Symbol/Symbol.h"
#include "lldb/Symbol/SymbolContext.h"
#include "lldb/Symbol/Variable.h"
#include "lldb/Symbol/VariableList.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/ConstString.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/Status.h"
#include "lldb/ValueObject/ValueObjectVariable.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"

#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace lldb;
using namespace lldb_private;

// Flags from libobjc2's `enum objc_class_flags` (class.h).
static constexpr uint64_t g_class_flag_meta = 1ULL << 0;
static constexpr uint64_t g_class_flag_resolved = 1ULL << 9;
static constexpr uint64_t g_class_flag_hidden = 1ULL << 12;
// From libobjc2's objc_ivar_flags (ivar.h). clang's v2 metadata always sets
// it, and always records the ivar's exact size (CGObjCGNU.cpp).
static constexpr uint32_t g_ivar_flag_extended_type_encoding = 1U << 2;

// Bounds on what a well-formed ivar list can say about itself. These are not
// tuning knobs: the values come from inferior memory, so a corrupted or
// misidentified structure must not be able to drive an unbounded read.
static constexpr uint32_t g_max_ivars = 4096;
static constexpr size_t g_max_type_encoding_length = 1024;

// Element strides are read from the metadata rather than assumed, because
// that is how the runtime walks these arrays - but a stride this large is
// not something a compiler emitted.
static constexpr uint64_t g_max_element_stride = 1024;
static constexpr uint32_t g_max_methods = 8192;
static constexpr uint32_t g_max_method_lists = 512;

// An upper bound for plausible class names. A string that does not terminate
// within this many bytes is not a class name, and stopping there keeps a
// stray pointer from dragging in arbitrary amounts of inferior memory.
static constexpr size_t g_max_class_name_length = 256;

// clang computes an instance size in an `int` (CGObjCGNU.cpp) and libobjc2's
// ivar offsets are `int`s (ivar.h), so a larger size did not come from a class
// the runtime laid out. Rejecting it also keeps the size, which callers turn
// into a byte count for whole objects, from sizing allocations in LLDB.
static bool IsLaidOutInstanceSize(int64_t size) {
  return size > 0 && size <= std::numeric_limits<int32_t>::max();
}

namespace {
/// Offsets of the `struct objc_class` fields this descriptor reads. The first
/// three fields are pointers; the rest are `long`, which is not always the
/// same width (see the class documentation).
struct ClassLayout {
  uint32_t pointer_size;
  uint32_t long_size;
  uint64_t superclass_offset;
  uint64_t name_offset;
  uint64_t info_offset;
  uint64_t instance_size_offset;
  uint64_t ivars_offset;
  uint64_t methods_offset;
};

ClassLayout GetClassLayout(Process &process) {
  ClassLayout layout;
  layout.pointer_size = process.GetAddressByteSize();
  // Windows is LLP64, so `long` stays 32 bits there while pointers are 64 -
  // except under Cygwin, which is LP64.
  const llvm::Triple &triple =
      process.GetTarget().GetArchitecture().GetTriple();
  layout.long_size =
      (triple.isOSWindows() && !triple.isWindowsCygwinEnvironment() &&
       layout.pointer_size == 8)
          ? 4
          : layout.pointer_size;
  layout.superclass_offset = layout.pointer_size;
  layout.name_offset = 2 * layout.pointer_size;
  layout.info_offset = 3 * layout.pointer_size + layout.long_size;
  layout.instance_size_offset = 3 * layout.pointer_size + 2 * layout.long_size;
  // `ivars` is the first field after the three `long`s, so it picks up
  // whatever tail padding the target's alignment requires. Cross-check: two
  // pointers further on is `dtable`, which libobjc2 pins per data model in
  // asmconstants.h and asserts in dtable.c.
  layout.ivars_offset = llvm::alignTo(
      3 * layout.pointer_size + 3 * layout.long_size, layout.pointer_size);
  layout.methods_offset = layout.ivars_offset + layout.pointer_size;
  return layout;
}
} // namespace

GNUstepObjCClassDescriptor::GNUstepObjCClassDescriptor(
    ProcessSP process_sp, ObjCLanguageRuntime::ObjCISA isa)
    : m_process_wp(process_sp), m_isa(isa) {
  Read();
}

void GNUstepObjCClassDescriptor::Read() {
  ProcessSP process_sp = m_process_wp.lock();
  if (!process_sp || m_isa == 0 || m_isa == LLDB_INVALID_ADDRESS)
    return;

  const ClassLayout layout = GetClassLayout(*process_sp);
  // Class objects are at least pointer-aligned.
  if (m_isa % layout.pointer_size != 0)
    return;

  auto read_pointer = [&](uint64_t offset) -> addr_t {
    return llvm::expectedToOptional(
               process_sp->ReadPointerFromMemory(m_isa + offset))
        .value_or(LLDB_INVALID_ADDRESS);
  };

  Status error;
  const addr_t metaclass = read_pointer(0);
  if (metaclass == 0 || metaclass == LLDB_INVALID_ADDRESS)
    return;
  const addr_t superclass = read_pointer(layout.superclass_offset);
  if (superclass == LLDB_INVALID_ADDRESS)
    return;
  const addr_t name_ptr = read_pointer(layout.name_offset);
  if (name_ptr == 0 || name_ptr == LLDB_INVALID_ADDRESS)
    return;

  char name_buffer[g_max_class_name_length];
  const size_t name_length = process_sp->ReadCStringFromMemory(
      name_ptr, name_buffer, sizeof(name_buffer), error);
  // A string that fills the buffer was truncated, so it is not a class name.
  if (error.Fail() || name_length == 0 ||
      name_length >= sizeof(name_buffer) - 1)
    return;

  const uint64_t info = process_sp->ReadUnsignedIntegerFromMemory(
      m_isa + layout.info_offset, layout.long_size, 0, error);
  if (error.Fail())
    return;

  // An ordinary class must point to a metaclass, which helps rule out
  // arbitrary readable memory masquerading as a class.
  const bool is_meta = (info & g_class_flag_meta) != 0;
  m_is_hidden = (info & g_class_flag_hidden) != 0;
  if (!is_meta) {
    const uint64_t metaclass_info = process_sp->ReadUnsignedIntegerFromMemory(
        metaclass + layout.info_offset, layout.long_size, 0, error);
    if (error.Fail() || (metaclass_info & g_class_flag_meta) == 0)
      return;
  }

  // Only a resolved class has a real superclass pointer and instance size;
  // see the class documentation.
  if (info & g_class_flag_resolved) {
    const int64_t instance_size = process_sp->ReadSignedIntegerFromMemory(
        m_isa + layout.instance_size_offset, layout.long_size, 0, error);
    if (error.Fail())
      return;
    m_superclass_isa = superclass;
    // objc_resolve_class sets the flag before objc_compute_ivar_offsets runs,
    // and until that starts instance_size still holds minus the size of this
    // class's own ivars (ivar.c). Neither the size nor the ivar offsets mean
    // anything yet, so treat the class as unresolved until it is positive.
    // A positive size can still be part-way through the computation; see
    // RefreshInstanceSize.
    if (IsLaidOutInstanceSize(instance_size)) {
      m_instance_size = static_cast<uint64_t>(instance_size);
      m_resolved = true;
    }
  }

  m_metaclass_isa = metaclass;
  m_is_meta = is_meta;
  m_name = ConstString(name_buffer);
  m_valid = true;
}

bool GNUstepObjCClassDescriptor::Describe(
    std::function<void(ObjCLanguageRuntime::ObjCISA)> const &superclass_func,
    std::function<bool(const char *, const char *)> const &instance_method_func,
    std::function<bool(const char *, const char *)> const &class_method_func,
    std::function<bool(const char *, const char *, lldb::addr_t,
                       uint64_t)> const &ivar_func) const {
  if (!m_valid)
    return false;

  // A root class has no superclass to report; libobjc2 leaves the field null
  // once the class is resolved.
  if (superclass_func && m_superclass_isa != 0)
    superclass_func(m_superclass_isa);

  if (instance_method_func || class_method_func) {
    ProcessSP process_sp = m_process_wp.lock();
    auto *runtime = process_sp ? llvm::dyn_cast_or_null<GNUstepObjCRuntime>(
                                     ObjCLanguageRuntime::Get(*process_sp))
                               : nullptr;
    // A method list read off a class object is always that object's own
    // instance methods, whether or not the object happens to be a metaclass.
    // Which of the caller's two callbacks that corresponds to is the caller's
    // business - see the metaclass hop below.
    const auto &method_func = instance_method_func;
    if (runtime && method_func) {
      // The same selector legitimately appears more than once: categories
      // prepend their lists, and a category may override a method.
      llvm::DenseSet<ConstString> seen;
      for (const RawMethod &method : ReadMethodList()) {
        ConstString name = runtime->GetSelectorName(method.selector);
        if (!name || !seen.insert(name).second)
          continue;
        if (method_func(name.GetCString(), method.types.c_str()))
          break;
      }
    }

    // libobjc2 stores a class's *class* methods on its metaclass, as that
    // metaclass's instance methods, so they are collected by asking the
    // metaclass for its instance methods and reporting them as ours.
    if (!m_is_meta && class_method_func) {
      if (std::unique_ptr<ObjCLanguageRuntime::ClassDescriptor> metaclass =
              GetMetaclass())
        metaclass->Describe(nullptr, /*instance_method_func=*/class_method_func,
                            nullptr, nullptr);
    }
  }

  if (ivar_func) {
    uint64_t bitfield_run_end = 0;
    for (const RawIvar &ivar : ReadIvarList()) {
      // A run of bitfields shares one storage unit. Report the unit once,
      // under the first bitfield's name and with no type, so the consumer
      // stands in an opaque block of the unit's size rather than declaring
      // one full-width ivar per bitfield at the same offset.
      const char *type_encoding = ivar.type_encoding.c_str();
      if (ivar.in_bitfield_run) {
        if (static_cast<uint64_t>(ivar.offset) < bitfield_run_end)
          continue;
        bitfield_run_end = static_cast<uint64_t>(ivar.offset) + ivar.size;
        type_encoding = "";
      }
      // The third parameter is the *address* of the runtime's offset
      // variable, not the offset - that is what Apple's runtime reports here
      // and what its consumers read from. libobjc2 keeps a pointer for the
      // same reason, so it can rewrite the offset in place, and that pointer
      // is what we have.
      if (ivar_func(ivar.name.GetCString(), type_encoding, ivar.offset_ptr,
                    ivar.size))
        break;
    }
  }
  return true;
}

std::vector<GNUstepObjCClassDescriptor::RawMethod>
GNUstepObjCClassDescriptor::ReadMethodList() const {
  std::vector<RawMethod> methods;
  ProcessSP process_sp = m_process_wp.lock();
  if (!process_sp || !m_valid)
    return methods;

  const ClassLayout layout = GetClassLayout(*process_sp);
  const uint32_t ptr_size = layout.pointer_size;

  addr_t list_addr =
      llvm::expectedToOptional(
          process_sp->ReadPointerFromMemory(m_isa + layout.methods_offset))
          .value_or(LLDB_INVALID_ADDRESS);
  if (list_addr == LLDB_INVALID_ADDRESS)
    return methods;

  Status error;

  // struct objc_method_list { objc_method_list *next; int count; size_t size;
  //                           objc_method methods[]; }  (method.h)
  const uint64_t count_offset = ptr_size;
  const uint64_t size_offset =
      llvm::alignTo(ptr_size + sizeof(uint32_t), ptr_size);
  const uint64_t entries_offset = size_offset + ptr_size;
  const uint64_t min_stride = 3 * ptr_size;

  // A class's own methods are followed by one list per category. The chain
  // and its contents both come from inferior memory, so bound the number of
  // lists, the total number of methods, and revisiting: a `next` pointing
  // back into the chain would otherwise multiply out to millions of entries
  // even with each list individually bounded.
  llvm::SmallPtrSet<const void *, 16> visited;
  for (uint32_t list = 0; list < g_max_method_lists; ++list) {
    if (list_addr == 0 || list_addr == LLDB_INVALID_ADDRESS ||
        list_addr % ptr_size != 0)
      break;
    if (!visited.insert(reinterpret_cast<const void *>(list_addr)).second)
      break;
    if (methods.size() >= g_max_methods)
      break;

    const int64_t count = process_sp->ReadSignedIntegerFromMemory(
        list_addr + count_offset, sizeof(uint32_t), 0, error);
    if (error.Fail() || count < 0 || count > g_max_methods)
      break;
    const uint64_t stride = process_sp->ReadUnsignedIntegerFromMemory(
        list_addr + size_offset, ptr_size, 0, error);
    if (error.Fail() || stride < min_stride || stride > g_max_element_stride)
      break;

    for (int64_t i = 0; i < count && methods.size() < g_max_methods; ++i) {
      // struct objc_method { IMP imp; SEL selector; const char *types; }
      const addr_t entry = list_addr + entries_offset + i * stride;
      const addr_t selector =
          llvm::expectedToOptional(
              process_sp->ReadPointerFromMemory(entry + ptr_size))
              .value_or(LLDB_INVALID_ADDRESS);
      if (selector == 0 || selector == LLDB_INVALID_ADDRESS)
        continue;
      const addr_t types_ptr =
          llvm::expectedToOptional(
              process_sp->ReadPointerFromMemory(entry + 2 * ptr_size))
              .value_or(LLDB_INVALID_ADDRESS);
      if (types_ptr == LLDB_INVALID_ADDRESS)
        continue;

      RawMethod method;
      method.selector = selector;
      if (types_ptr != 0 && types_ptr != LLDB_INVALID_ADDRESS) {
        char buffer[g_max_type_encoding_length];
        const size_t length = process_sp->ReadCStringFromMemory(
            types_ptr, buffer, sizeof(buffer), error);
        if (error.Success() && length < sizeof(buffer) - 1)
          method.types.assign(buffer, length);
      }
      methods.push_back(std::move(method));
    }

    list_addr =
        llvm::expectedToOptional(process_sp->ReadPointerFromMemory(list_addr))
            .value_or(LLDB_INVALID_ADDRESS);
    if (list_addr == LLDB_INVALID_ADDRESS)
      break;
  }
  return methods;
}

std::vector<GNUstepObjCClassDescriptor::RawIvar>
GNUstepObjCClassDescriptor::ReadIvarList(uint64_t *instance_size_out) const {
  std::vector<RawIvar> ivars;
  ProcessSP process_sp = m_process_wp.lock();
  if (!process_sp || !m_valid || m_is_meta || !m_resolved)
    return ivars;

  const ClassLayout layout = GetClassLayout(*process_sp);
  const uint32_t ptr_size = layout.pointer_size;
  Status error;

  // The size as it is now, not as it was when this descriptor was built; see
  // the header.
  const int64_t live_size = process_sp->ReadSignedIntegerFromMemory(
      m_isa + layout.instance_size_offset, layout.long_size, 0, error);
  if (error.Fail() || !IsLaidOutInstanceSize(live_size))
    return ivars;
  const uint64_t instance_size = static_cast<uint64_t>(live_size);
  if (instance_size_out)
    *instance_size_out = instance_size;

  const addr_t list_addr =
      llvm::expectedToOptional(
          process_sp->ReadPointerFromMemory(m_isa + layout.ivars_offset))
          .value_or(LLDB_INVALID_ADDRESS);
  if (list_addr == 0 || list_addr == LLDB_INVALID_ADDRESS ||
      list_addr % ptr_size != 0)
    return ivars;

  // struct objc_ivar_list { int count; size_t size; struct objc_ivar[]; }
  // (ivar.h). `size` is the element stride and is read rather than assumed,
  // because the runtime uses it to walk the array.
  const uint64_t count_offset = 0;
  const uint64_t size_offset = llvm::alignTo(sizeof(uint32_t), ptr_size);
  const uint64_t entries_offset = size_offset + ptr_size;

  const int64_t count = process_sp->ReadSignedIntegerFromMemory(
      list_addr + count_offset, sizeof(uint32_t), 0, error);
  if (error.Fail() || count <= 0 || count > g_max_ivars)
    return ivars;

  const uint64_t stride = process_sp->ReadUnsignedIntegerFromMemory(
      list_addr + size_offset, ptr_size, 0, error);
  // An element smaller than the struct this code knows how to read would make
  // every field after the first come from the wrong place.
  const uint64_t min_stride = 3 * ptr_size + 2 * sizeof(uint32_t);
  if (error.Fail() || stride < min_stride || stride > g_max_element_stride)
    return ivars;

  Log *log = GetLog(LLDBLog::Types);
  ivars.reserve(count);
  for (int64_t i = 0; i < count; ++i) {
    // struct objc_ivar { const char *name; const char *type; int *offset;
    //                    uint32_t size; uint32_t flags; }
    const addr_t entry = list_addr + entries_offset + i * stride;

    auto read_pointer = [&](addr_t addr) -> addr_t {
      return llvm::expectedToOptional(process_sp->ReadPointerFromMemory(addr))
          .value_or(LLDB_INVALID_ADDRESS);
    };
    const addr_t name_ptr = read_pointer(entry);
    if (name_ptr == 0 || name_ptr == LLDB_INVALID_ADDRESS)
      return {};
    const addr_t type_ptr = read_pointer(entry + ptr_size);
    if (type_ptr == 0 || type_ptr == LLDB_INVALID_ADDRESS)
      return {};
    const addr_t offset_ptr = read_pointer(entry + 2 * ptr_size);
    // libobjc2 stores a pointer to the offset, not the offset itself, so that
    // the runtime can rewrite it in place. Between class_addIvar and
    // objc_registerClassPair (runtime.c) the field holds the offset itself,
    // cast to a pointer; such a class is not yet resolved, which is what
    // keeps that from being read here.
    if (offset_ptr == 0 || offset_ptr == LLDB_INVALID_ADDRESS ||
        offset_ptr % sizeof(int32_t) != 0)
      return {};
    const uint32_t ivar_size = process_sp->ReadUnsignedIntegerFromMemory(
        entry + 3 * ptr_size, sizeof(uint32_t), 0, error);
    if (error.Fail())
      return {};
    const uint32_t ivar_flags = process_sp->ReadUnsignedIntegerFromMemory(
        entry + 3 * ptr_size + sizeof(uint32_t), sizeof(uint32_t), 0, error);
    if (error.Fail())
      return {};

    // The offset is a 32-bit signed int wherever libobjc2 runs.
    const int64_t offset = process_sp->ReadSignedIntegerFromMemory(
        offset_ptr, sizeof(int32_t), 0, error);
    if (error.Fail())
      return {};

    char name_buffer[g_max_class_name_length];
    const size_t name_length = process_sp->ReadCStringFromMemory(
        name_ptr, name_buffer, sizeof(name_buffer), error);
    if (error.Fail() || name_length == 0 ||
        name_length >= sizeof(name_buffer) - 1)
      return {};

    char type_buffer[g_max_type_encoding_length];
    size_t type_length = process_sp->ReadCStringFromMemory(
        type_ptr, type_buffer, sizeof(type_buffer), error);
    if (error.Fail())
      return {};
    // A deeply nested struct can legitimately have a longer encoding. Keep
    // the ivar with no type rather than dropping it, so it still has a name,
    // an offset and a size.
    if (type_length >= sizeof(type_buffer) - 1)
      type_length = 0;

    // An ivar that does not fit inside the object is evidence that this is
    // not really an ivar list, so discard the whole thing rather than
    // reporting a plausible-looking subset.
    if (offset < 0 ||
        static_cast<uint64_t>(offset) + ivar_size > instance_size) {
      LLDB_LOG(log,
               "GNUstep ivar {0} of {1} lies outside the object "
               "(offset {2}, size {3}, instance size {4}); ignoring the list",
               name_buffer, m_name, offset, ivar_size, instance_size);
      return {};
    }

    RawIvar ivar;
    ivar.name = ConstString(name_buffer);
    ivar.type_encoding.assign(type_buffer, type_length);
    ivar.offset = static_cast<int32_t>(offset);
    ivar.offset_ptr = offset_ptr;
    ivar.size = ivar_size;
    ivar.flags = ivar_flags;
    ivars.push_back(std::move(ivar));
  }

  // Bitfields share the offset and size of the unit holding them, so an ivar
  // that starts inside the previous one's storage is part of a run with it.
  // This is libobjc2's own test (ivar.c).
  for (size_t i = 1, run_start = 0; i < ivars.size(); ++i) {
    const RawIvar &start = ivars[run_start];
    if (ivars[i].offset >= start.offset &&
        static_cast<uint64_t>(ivars[i].offset) <
            static_cast<uint64_t>(start.offset) + start.size) {
      ivars[run_start].in_bitfield_run = true;
      ivars[i].in_bitfield_run = true;
    } else {
      run_start = i;
    }
  }
  return ivars;
}

bool GNUstepObjCClassDescriptor::RealizedTypeFitsIvar(const CompilerType &type,
                                                      uint64_t ivar_size,
                                                      bool size_is_exact) {
  if (ivar_size == 0)
    return true;
  std::optional<uint64_t> realized =
      llvm::expectedToOptional(type.GetByteSize(nullptr));
  if (!realized || *realized > ivar_size)
    return false;
  return !size_is_exact || *realized == ivar_size;
}

std::optional<ObjCLanguageRuntime::ClassDescriptor::iVarDescriptor>
GNUstepObjCClassDescriptor::FindIvar(
    ObjCLanguageRuntime::ClassDescriptorSP class_sp, ConstString name) {
  for (uint32_t depth = 0; class_sp && depth < g_max_superclass_depth;
       ++depth, class_sp = class_sp->GetSuperclass()) {
    const size_t num_ivars = class_sp->GetNumIVars();
    for (size_t i = 0; i < num_ivars; ++i) {
      iVarDescriptor ivar = class_sp->GetIVarAtIndex(i);
      if (ivar.m_name == name)
        return ivar;
    }
  }
  return std::nullopt;
}

void GNUstepObjCClassDescriptor::GetIVarInformation() {
  if (m_ivars_filled)
    return;

  uint64_t instance_size = 0;
  std::vector<RawIvar> raw = ReadIvarList(&instance_size);

  // A descriptor is kept in the runtime's ISA map for the life of the
  // process, so an answer latched here is permanent. Latch only a positive
  // one: every failure inside ReadIvarList - a class caught mid-resolution,
  // a list briefly dangling while another thread grows it - also yields an
  // empty vector, and caching that would report "this class has no ivars"
  // for the rest of the session. A class that genuinely declares none is
  // cheap to re-read.
  if (raw.empty())
    return;

  ProcessSP process_sp = m_process_wp.lock();
  ObjCLanguageRuntime::EncodingToTypeSP encoding_to_type_sp;
  if (process_sp) {
    if (ObjCLanguageRuntime *runtime = ObjCLanguageRuntime::Get(*process_sp))
      encoding_to_type_sp = runtime->GetEncodingToType();
  }

  std::vector<iVarDescriptor> ivars;
  std::vector<lldb::addr_t> offset_addrs;
  ivars.reserve(raw.size());
  offset_addrs.reserve(raw.size());
  for (const RawIvar &ivar : raw) {
    iVarDescriptor descriptor;
    descriptor.m_name = ivar.name;
    descriptor.m_size = ivar.size;
    descriptor.m_offset = ivar.offset;
    offset_addrs.push_back(ivar.offset_ptr);
    // The name, offset and size are useful on their own, so an encoding that
    // does not realize, or realizes to something the ivar cannot be, leaves
    // the ivar in place with an empty type rather than dropping it.
    if (encoding_to_type_sp && !ivar.in_bitfield_run) {
      CompilerType type = encoding_to_type_sp->RealizeType(
          ivar.type_encoding.c_str(), /*for_expression=*/false);
      if (type && RealizedTypeFitsIvar(
                      type, ivar.size,
                      (ivar.flags & g_ivar_flag_extended_type_encoding) != 0))
        descriptor.m_type = type;
    }
    ivars.push_back(std::move(descriptor));
  }
  // Publish only once complete, so that nothing reached from the loop above
  // can observe a partial list.
  m_ivars = std::move(ivars);
  m_ivar_offset_addrs = std::move(offset_addrs);
  m_instance_size = instance_size;
  m_ivars_filled = true;
}

uint64_t GNUstepObjCClassDescriptor::GetInstanceSize() {
  std::lock_guard<std::recursive_mutex> guard(m_ivars_mutex);
  RefreshInstanceSize();
  return m_instance_size;
}

void GNUstepObjCClassDescriptor::RefreshInstanceSize() {
  // Once a consistent ivar list has been read, the size it was checked
  // against is the final one.
  if (!m_resolved || m_ivars_filled)
    return;
  ProcessSP process_sp = m_process_wp.lock();
  if (!process_sp)
    return;
  const ClassLayout layout = GetClassLayout(*process_sp);
  Status error;
  const int64_t size = process_sp->ReadSignedIntegerFromMemory(
      m_isa + layout.instance_size_offset, layout.long_size, 0, error);
  if (error.Success() && IsLaidOutInstanceSize(size))
    m_instance_size = static_cast<uint64_t>(size);
}

size_t GNUstepObjCClassDescriptor::GetNumIVars() {
  std::lock_guard<std::recursive_mutex> guard(m_ivars_mutex);
  GetIVarInformation();
  return m_ivars.size();
}

ObjCLanguageRuntime::ClassDescriptor::iVarDescriptor
GNUstepObjCClassDescriptor::GetIVarAtIndex(size_t idx) {
  std::lock_guard<std::recursive_mutex> guard(m_ivars_mutex);
  if (idx >= GetNumIVars())
    return iVarDescriptor();
  return m_ivars[idx];
}

addr_t GNUstepObjCClassDescriptor::GetIVarOffsetAddress(ConstString ivar_name) {
  std::lock_guard<std::recursive_mutex> guard(m_ivars_mutex);
  const size_t num_ivars = GetNumIVars();
  if (m_ivar_offset_addrs.size() != num_ivars)
    return LLDB_INVALID_ADDRESS;
  for (size_t i = 0; i < num_ivars; ++i)
    if (m_ivars[i].m_name == ivar_name)
      return m_ivar_offset_addrs[i];
  return LLDB_INVALID_ADDRESS;
}

ObjCLanguageRuntime::ClassDescriptorSP
GNUstepObjCClassDescriptor::GetSuperclass() {
  if (!m_valid || m_superclass_isa == 0)
    return ObjCLanguageRuntime::ClassDescriptorSP();
  // A class that is its own superclass would make any walk up the chain spin
  // forever. The chain comes from inferior memory, so refuse the edge here
  // rather than leaving every caller to remember. Longer cycles cannot be
  // seen from a single descriptor and still need the caller's depth bound.
  if (m_superclass_isa == m_isa)
    return ObjCLanguageRuntime::ClassDescriptorSP();
  ProcessSP process_sp = m_process_wp.lock();
  if (!process_sp)
    return ObjCLanguageRuntime::ClassDescriptorSP();
  // From the runtime's map where the superclass is in it, so that walking
  // the chain reuses the cached descriptors - and the ivars they have already
  // read - rather than parsing every superclass again. Only looked up,
  // though: this is reached while the map itself is being iterated (`language
  // objc class-table dump`), so adding to it here would invalidate that walk.
  if (ObjCLanguageRuntime *runtime = ObjCLanguageRuntime::Get(*process_sp))
    if (ObjCLanguageRuntime::ClassDescriptorSP cached =
            runtime->ObjCLanguageRuntime::GetClassDescriptorFromISA(
                m_superclass_isa))
      return cached;
  return std::make_shared<GNUstepObjCClassDescriptor>(process_sp,
                                                      m_superclass_isa);
}

std::unique_ptr<ObjCLanguageRuntime::ClassDescriptor>
GNUstepObjCClassDescriptor::GetMetaclass() const {
  if (!m_valid || m_metaclass_isa == 0)
    return nullptr;
  ProcessSP process_sp = m_process_wp.lock();
  if (!process_sp)
    return nullptr;
  return std::make_unique<GNUstepObjCClassDescriptor>(process_sp,
                                                      m_metaclass_isa);
}

bool GNUstepObjCTaggedPointerClassDescriptor::GetTaggedPointerInfo(
    uint64_t *info_bits, uint64_t *value_bits, uint64_t *payload) {
  if (info_bits)
    *info_bits = m_tag;
  if (value_bits)
    *value_bits = m_pointer_value >> m_payload_shift;
  if (payload)
    *payload = m_pointer_value;
  return true;
}

bool GNUstepObjCTaggedPointerClassDescriptor::GetTaggedPointerInfoSigned(
    uint64_t *info_bits, int64_t *value_bits, uint64_t *payload) {
  if (info_bits)
    *info_bits = m_tag;
  if (value_bits) {
    // Sign-extend from the target's pointer width before shifting, so that a
    // negative payload in a 32-bit pointer is not read as a large positive.
    // Done through SignExtend64 rather than by hand: shifting a signed value
    // into its own sign bit is undefined.
    const uint32_t pointer_bits = m_pointer_size * 8;
    *value_bits =
        llvm::SignExtend64(m_pointer_value, pointer_bits) >> m_payload_shift;
  }
  if (payload)
    *payload = m_pointer_value;
  return true;
}

bool GNUstepTaggedPointerVendor::IsPossibleTaggedPointer(lldb::addr_t ptr) {
  const uint64_t mask = m_process.GetAddressByteSize() == 8 ? 7 : 1;
  return (ptr & mask) != 0;
}

std::unique_ptr<ObjCLanguageRuntime::ClassDescriptor>
GNUstepTaggedPointerVendor::GetClassDescriptor(lldb::addr_t ptr) {
  const uint32_t pointer_size = m_process.GetAddressByteSize();
  const bool is_64_bit = pointer_size == 8;
  const uint64_t mask = is_64_bit ? 7 : 1;
  const uint32_t payload_shift = is_64_bit ? 3 : 1;
  const uint64_t tag = ptr & mask;
  if (tag == 0)
    return nullptr;

  // Mirror libobjc2's classForObject(): 32-bit targets have a single small
  // object class at index 0; 64-bit targets index the table by the tag.
  // `SmallObjectClasses` has 7 entries (class_table.c), so a tag of 7 has no
  // corresponding class.
  const uint64_t index = is_64_bit ? tag : 0;
  if (index > 6)
    return nullptr;

  if (!m_table_addr) {
    m_table_addr = LLDB_INVALID_ADDRESS;
    Target &target = m_process.GetTarget();
    SymbolContextList sc_list;
    target.GetImages().FindSymbolsWithNameAndType("SmallObjectClasses",
                                                  eSymbolTypeAny, sc_list);
    for (const SymbolContext &sc : sc_list) {
      if (!sc.symbol)
        continue;
      const addr_t table = sc.symbol->GetAddress().GetLoadAddress(&target);
      if (table != LLDB_INVALID_ADDRESS) {
        m_table_addr = table;
        break;
      }
    }
    // The table has hidden visibility, so a linked image carries no symbol
    // for it unless a PDB or an unstripped symtab is around; the debug info
    // still describes it as a global, which is enough to find its address.
    if (*m_table_addr == LLDB_INVALID_ADDRESS) {
      VariableList variables;
      target.GetImages().FindGlobalVariables("SmallObjectClasses", 1,
                                             variables);
      if (VariableSP variable_sp = variables.GetVariableAtIndex(0)) {
        ValueObjectSP valobj_sp =
            ValueObjectVariable::Create(&target, variable_sp);
        if (valobj_sp) {
          const addr_t table = valobj_sp->GetAddressOf(false).address;
          if (table != 0 && table != LLDB_INVALID_ADDRESS)
            m_table_addr = table;
        }
      }
    }
    if (*m_table_addr == LLDB_INVALID_ADDRESS)
      LLDB_LOG(GetLog(LLDBLog::Language),
               "GNUstepTaggedPointerVendor: SmallObjectClasses not found in "
               "any symbol table or debug info (stripped libobjc?); tagged "
               "pointer classes unknown");
  }
  if (*m_table_addr == LLDB_INVALID_ADDRESS)
    return nullptr;

  const addr_t isa =
      llvm::expectedToOptional(
          m_process.ReadPointerFromMemory(*m_table_addr + index * pointer_size))
          .value_or(LLDB_INVALID_ADDRESS);
  if (isa == 0 || isa == LLDB_INVALID_ADDRESS)
    return nullptr;

  auto descriptor_up =
      std::make_unique<GNUstepObjCTaggedPointerClassDescriptor>(
          m_process.shared_from_this(), isa, ptr, tag, payload_shift,
          pointer_size);
  if (!descriptor_up->IsValid())
    return nullptr;
  return descriptor_up;
}
