//===-- GNUstepObjCClassDescriptor.cpp ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "GNUstepObjCClassDescriptor.h"

#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/ConstString.h"
#include "lldb/Utility/Status.h"

using namespace lldb;
using namespace lldb_private;

// Flags from libobjc2's `enum objc_class_flags` (class.h).
static constexpr uint64_t g_class_flag_meta = 1ULL << 0;
static constexpr uint64_t g_class_flag_resolved = 1ULL << 9;
static constexpr uint64_t g_class_flag_hidden = 1ULL << 12;

// An upper bound for plausible class names. A string that does not terminate
// within this many bytes is not a class name, and stopping there keeps a
// stray pointer from dragging in arbitrary amounts of inferior memory.
static constexpr size_t g_max_class_name_length = 256;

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
  const bool resolved = (info & g_class_flag_resolved) != 0;
  if (resolved) {
    const int64_t instance_size = process_sp->ReadSignedIntegerFromMemory(
        m_isa + layout.instance_size_offset, layout.long_size, 0, error);
    if (error.Fail())
      return;
    // Until the class is laid out this is minus the size of its own ivars
    // (ivar.c), which is not the size of an instance, and no compiler emits a
    // size beyond an `int` (CGObjCGNU.cpp): both are reported as unknown.
    if (instance_size > 0 && instance_size <= INT32_MAX)
      m_instance_size = static_cast<uint64_t>(instance_size);
    m_superclass_isa = superclass;
    m_resolved = true;
  }

  m_metaclass_isa = metaclass;
  m_is_meta = is_meta;
  m_name = ConstString(name_buffer);
  m_valid = true;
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
