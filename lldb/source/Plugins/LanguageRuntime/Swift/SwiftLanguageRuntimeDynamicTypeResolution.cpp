//===-- SwiftLanguageRuntimeDynamicTypeResolution.cpp ---------------------===//
//
// This source file is part of the Swift.org open source project
//
// Copyright (c) 2014 - 2020 Apple Inc. and the Swift project authors
// Licensed under Apache License v2.0 with Runtime Library Exception
//
// See https://swift.org/LICENSE.txt for license information
// See https://swift.org/CONTRIBUTORS.txt for the list of Swift project authors
//
//===----------------------------------------------------------------------===//

#include "LLDBMemoryReader.h"
#include "Plugins/LanguageRuntime/ObjC/AppleObjCRuntime/AppleObjCRuntime.h"
#include "Plugins/TypeSystem/Swift/TypeSystemSwiftTypeRef.h"
#include "ReflectionContextInterface.h"
#include "SwiftLanguageRuntime.h"
#include "SwiftMetadataCache.h"

#include "Plugins/ExpressionParser/Clang/ClangUtil.h"
#include "Plugins/Language/Swift/LogChannelSwift.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "Plugins/TypeSystem/Swift/SwiftDemangle.h"
#include "lldb/Core/Debugger.h"
#include "lldb/DataFormatters/ValueObjectPrinter.h"
#include "lldb/Host/SafeMachO.h"
#include "lldb/Symbol/Variable.h"
#include "lldb/Symbol/VariableList.h"
#include "lldb/Target/ProcessStructReader.h"
#include "lldb/Target/SectionLoadList.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/Timer.h"
#include "lldb/ValueObject/ValueObjectCast.h"
#include "lldb/ValueObject/ValueObjectMemory.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"

#include "lldb/lldb-enumerations.h"
#include "lldb/lldb-forward.h"
#include "swift/AST/ASTContext.h"
#include "swift/AST/ASTMangler.h"
#include "swift/AST/ASTWalker.h"
#include "swift/Demangling/Demangle.h"
#include "swift/Demangling/ManglingFlavor.h"
#include "swift/RemoteInspection/DescriptorFinder.h"
#include "swift/RemoteInspection/ReflectionContext.h"
#include "swift/RemoteInspection/TypeLowering.h"
#include "swift/RemoteInspection/TypeRefBuilder.h"
#include "swift/Strings.h"

#include <memory>
#include <sstream>

#define HEALTH_LOG(FMT, ...)                                                   \
  do {                                                                         \
    LLDB_LOG(GetLog(LLDBLog::Types), FMT, ##__VA_ARGS__);                      \
    LLDB_LOG(lldb_private::GetSwiftHealthLog(), FMT, ##__VA_ARGS__);           \
  } while (0)

using namespace lldb;
using namespace lldb_private;

namespace lldb_private {

std::string toString(const swift::reflection::TypeRef *tr) {
  if (!tr)
    return "null typeref";
  std::stringstream s;
  tr->dump(s);
  return s.str();
}

static lldb::addr_t
MaskMaybeBridgedPointer(Process &process, lldb::addr_t addr,
                        lldb::addr_t *masked_bits = nullptr) {
  const ArchSpec &arch_spec(process.GetTarget().GetArchitecture());
  const llvm::Triple &triple = arch_spec.GetTriple();
  bool is_android = triple.isAndroid();
  bool is_arm = false;
  bool is_intel = false;
  bool is_s390x = false;
  bool is_32 = false;
  bool is_64 = false;
  if (triple.isAArch64() || triple.isARM())
    is_arm = true;
  else if (triple.isX86())
    is_intel = true;
  else if (triple.isSystemZ())
    is_s390x = true;
  else // this is a really random CPU core to be running on - just get out fast
    return addr;

  switch (arch_spec.GetAddressByteSize()) {
  case 4:
    is_32 = true;
    break;
  case 8:
    is_64 = true;
    break;
  default:
    // this is a really random pointer size to be running on - just get out fast
    return addr;
  }

  lldb::addr_t mask = 0;

  if (is_arm && is_64 && is_android)
    mask = SWIFT_ABI_ANDROID_ARM64_SWIFT_SPARE_BITS_MASK;
  else if (is_arm && is_64)
    mask = SWIFT_ABI_ARM64_SWIFT_SPARE_BITS_MASK;
  else if (is_arm && is_32)
    mask = SWIFT_ABI_ARM_SWIFT_SPARE_BITS_MASK;
  else if (is_intel && is_64)
    mask = SWIFT_ABI_X86_64_SWIFT_SPARE_BITS_MASK;
  else if (is_intel && is_32)
    mask = SWIFT_ABI_I386_SWIFT_SPARE_BITS_MASK;
  else if (is_s390x && is_64)
    mask = SWIFT_ABI_S390X_SWIFT_SPARE_BITS_MASK;

  if (masked_bits)
    *masked_bits = addr & mask;
  return addr & ~mask;
}

lldb::addr_t
SwiftLanguageRuntime::MaskMaybeBridgedPointer(lldb::addr_t addr,
                                              lldb::addr_t *masked_bits) {
  return m_process ? ::MaskMaybeBridgedPointer(*m_process, addr, masked_bits)
                   : addr;
}

/// Whether \p word has the bit that marks a Builtin.BridgeObject as a tagged
/// value. This mirrors heap_object_abi::BridgeObjectTagBitsMask.
static bool HasBridgeObjectTagBit(const ArchSpec &arch_spec,
                                  lldb::addr_t word) {
  lldb::addr_t mask = 0;
  switch (arch_spec.GetAddressByteSize()) {
  case 4:
    mask = SWIFT_ABI_DEFAULT_BRIDGEOBJECT_TAG_32;
    break;
  case 8:
    mask = SWIFT_ABI_DEFAULT_BRIDGEOBJECT_TAG_64;
    if (arch_spec.GetTriple().isAndroid() && arch_spec.GetTriple().isAArch64())
      mask >>= 8;
    break;
  }
  return word & mask;
}

bool SwiftLanguageRuntime::IsTaggedBridgeObject(ValueObject &in_value,
                                                CompilerType type) {
  if (!m_process || !TypeSystemSwiftTypeRef::IsBridgeObject(type))
    return false;
  lldb::addr_t word = in_value.GetPointerValue().address;
  return word != LLDB_INVALID_ADDRESS &&
         HasBridgeObjectTagBit(m_process->GetTarget().GetArchitecture(), word);
}

lldb::addr_t SwiftLanguageRuntime::MaybeMaskNonTrivialReferencePointer(
    lldb::addr_t addr, TypeSystemSwift::NonTriviallyManagedReferenceKind kind) {

  if (addr == 0)
    return addr;

  AppleObjCRuntime *objc_runtime = GetObjCRuntime();

  if (objc_runtime) {
    // tagged pointers don't perform any masking
    if (objc_runtime->IsTaggedPointer(addr))
      return addr;
  }

  if (!m_process)
    return addr;
  const ArchSpec &arch_spec(m_process->GetTarget().GetArchitecture());
  const llvm::Triple &triple = arch_spec.GetTriple();
  bool is_arm = false;
  bool is_intel = false;
  bool is_64 = false;
  if (triple.isAArch64() || triple.isARM())
    is_arm = true;
  else if (triple.isX86())
    is_intel = true;
  else // this is a really random CPU core to be running on - just get out fast
    return addr;

  switch (arch_spec.GetAddressByteSize()) {
  case 4:
    break;
  case 8:
    is_64 = true;
    break;
  default:
    // this is a really random pointer size to be running on - just get out fast
    return addr;
  }

  lldb::addr_t mask = 0;

  if (kind == TypeSystemSwift::NonTriviallyManagedReferenceKind::eWeak) {
    bool is_indirect = true;

    // On non-objc platforms, the weak reference pointer always pointed to a
    // runtime structure.
    // For ObjC platforms, the masked value determines whether it is indirect.

    uint32_t value = 0;

    if (objc_runtime) {

      if (is_intel) {
        if (is_64) {
          mask = SWIFT_ABI_X86_64_OBJC_WEAK_REFERENCE_MARKER_MASK;
          value = SWIFT_ABI_X86_64_OBJC_WEAK_REFERENCE_MARKER_VALUE;
        } else {
          mask = SWIFT_ABI_I386_OBJC_WEAK_REFERENCE_MARKER_MASK;
          value = SWIFT_ABI_I386_OBJC_WEAK_REFERENCE_MARKER_VALUE;
        }
      } else if (is_arm) {
        if (is_64) {
          mask = SWIFT_ABI_ARM64_OBJC_WEAK_REFERENCE_MARKER_MASK;
          value = SWIFT_ABI_ARM64_OBJC_WEAK_REFERENCE_MARKER_VALUE;
        } else {
          mask = SWIFT_ABI_ARM_OBJC_WEAK_REFERENCE_MARKER_MASK;
          value = SWIFT_ABI_ARM_OBJC_WEAK_REFERENCE_MARKER_VALUE;
        }
      }
    } else {
      // This name is a little confusing. The "DEFAULT" marking in System.h
      // is supposed to mean: the value for non-ObjC platforms.  So
      // DEFAULT_OBJC here actually means "non-ObjC".
      mask = SWIFT_ABI_DEFAULT_OBJC_WEAK_REFERENCE_MARKER_MASK;
      value = SWIFT_ABI_DEFAULT_OBJC_WEAK_REFERENCE_MARKER_VALUE;
    }

    is_indirect = ((addr & mask) == value);

    if (!is_indirect)
      return addr;

    // The masked value of address is a pointer to the runtime structure.
    // The first field of the structure is the actual pointer.
    lldb::addr_t masked_addr = addr & ~mask;
    llvm::Expected<lldb::addr_t> isa_addr =
        GetProcess().ReadPointerFromMemory(masked_addr);
    if (!isa_addr) {
      LLDB_LOG_ERROR(GetLog(LLDBLog::Expressions | LLDBLog::Types),
                     isa_addr.takeError(),
                     "Couldn't deref masked pointer: {0}");
      return addr;
    }
    return *isa_addr;
  }

  if (is_arm && is_64)
    mask = SWIFT_ABI_ARM64_OBJC_NUM_RESERVED_LOW_BITS;
  else if (is_intel && is_64)
    mask = SWIFT_ABI_X86_64_OBJC_NUM_RESERVED_LOW_BITS;
  else
    mask = SWIFT_ABI_DEFAULT_OBJC_NUM_RESERVED_LOW_BITS;

  mask = (1 << mask) | (1 << (mask + 1));

  return addr & ~mask;
}

const CompilerType &SwiftLanguageRuntime::GetBoxMetadataType() {
  if (m_box_metadata_type.IsValid())
    return m_box_metadata_type;

  static ConstString g_type_name("__lldb_autogen_boxmetadata");
  const bool is_packed = false;
  if (TypeSystemClangSP clang_ts_sp =
          ScratchTypeSystemClang::GetForTarget(GetProcess().GetTarget())) {
    CompilerType voidstar =
        clang_ts_sp->GetBasicType(lldb::eBasicTypeVoid).GetPointerType();
    CompilerType uint32 = clang_ts_sp->GetIntTypeFromBitSize(32, false);

    m_box_metadata_type = clang_ts_sp->GetOrCreateStructForIdentifier(
        g_type_name, {{"kind", voidstar}, {"offset", uint32}}, is_packed);
  }

  return m_box_metadata_type;
}

std::shared_ptr<LLDBMemoryReader> SwiftLanguageRuntime::GetMemoryReader() {
  if (!m_memory_reader_sp) {
    m_memory_reader_sp.reset(new LLDBMemoryReader(
        GetProcess(), [&](swift::remote::RemoteAbsolutePointer pointer) {
          ThreadSafeReflectionContext reflection_context =
              GetReflectionContext();
          if (!reflection_context)
            return pointer;
          return reflection_context->StripSignedPointer(pointer);
        }));
  }

  return m_memory_reader_sp;
}

MemoryReaderLocalBufferHolder SwiftLanguageRuntime::PushLocalBuffer(uint64_t local_buffer,
                                           uint64_t local_buffer_size) {
  return ((LLDBMemoryReader *)GetMemoryReader().get())
      ->pushLocalBuffer(local_buffer, local_buffer_size);
}


class LLDBTypeInfoProvider : public swift::remote::TypeInfoProvider {
  SwiftLanguageRuntime &m_runtime;
  TypeSystemSwiftTypeRef &m_ts;
  /// The mangling flavor of the program the type info is being read for.
  swift::Mangle::ManglingFlavor m_flavor;

public:
  LLDBTypeInfoProvider(SwiftLanguageRuntime &runtime,
                       TypeSystemSwiftTypeRef &ts,
                       swift::Mangle::ManglingFlavor flavor)
      : m_runtime(runtime), m_ts(ts), m_flavor(flavor) {}

  swift::remote::TypeInfoProvider::IdType getId() override {
    return (void *)((char *)&m_ts + m_runtime.GetGeneration());
  }

  const swift::reflection::TypeInfo *
  getTypeInfo(llvm::StringRef mangledName) override {
    // TODO: Should we cache the mangled name -> compiler type lookup, too?
    LLDB_LOG(GetLog(LLDBLog::Types),
             "[LLDBTypeInfoProvider] Looking up debug type info for {0}",
             mangledName);

    TypeSystemSwiftTypeRef &typesystem = m_ts;

    // Materialize a Clang type from the debug info.
    assert(swift::Demangle::getManglingPrefixLength(mangledName) == 0);
    // The mangled name passed in is bare. Add the global prefix of the
    // mangling flavor ($s or $e) and type (D).
    std::string wrapped = SwiftLanguageRuntime::MakeMangledName(
        (mangledName + "D").str(), m_flavor);
    swift::Demangle::Demangler dem;
    auto *node = dem.demangleSymbol(wrapped);
    bool is_objc_name = false;
    if (!node) {
      // Try `mangledName` as plain ObjC class name. Ex: NSObject, NSView, etc.
      // Since this looking up an ObjC type, the default mangling falvor should
      // be used.
      auto maybeMangled = swift_demangle::MangleClass(
          dem, swift::MANGLING_MODULE_OBJC, mangledName,
          swift::Mangle::ManglingFlavor::Default);
      if (!maybeMangled.isSuccess()) {
        LLDB_LOG(GetLog(LLDBLog::Types),
                 "[LLDBTypeInfoProvider] invalid mangled name: {0}",
                 mangledName);
        return nullptr;
      }
      wrapped = maybeMangled.result();
      is_objc_name = true;
      LLDB_LOG(GetLog(LLDBLog::Types),
               "[LLDBTypeInfoProvider] using mangled ObjC class name: {0}",
               wrapped);
    } else {
#ifndef NDEBUG
      // Check that our hardcoded mangling wrapper is still up-to-date.
      assert(node->getKind() == swift::Demangle::Node::Kind::Global);
      assert(node->getNumChildren() == 1);
      node = node->getChild(0);
      assert(node->getKind() == swift::Demangle::Node::Kind::TypeMangling);
      assert(node->getNumChildren() == 1);
      node = node->getChild(0);
      assert(node->getKind() == swift::Demangle::Node::Kind::Type);
      assert(node->getNumChildren() == 1);
      node = node->getChild(0);
      assert(node->getKind() != swift::Demangle::Node::Kind::Type);
#endif
    }

    ConstString mangled(wrapped);
    CompilerType swift_type = typesystem.GetTypeFromMangledTypename(mangled);
    auto ts = swift_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
    if (!ts)
      return nullptr;
    CompilerType clang_type =
        m_runtime.LookupAnonymousClangType(mangled.AsCString(nullptr));
    // If this is an objc type consult the ObjC runtime first, as it should be
    // cheaper than looking for the type in the module and work when the ObjC is
    // compiled without debug info.
    if (!clang_type && is_objc_name) {
      if (auto *process = &m_runtime.GetProcess())
        if (auto *objc_runtime = SwiftLanguageRuntime::GetObjCRuntime(*process))
          if (DeclVendor *decl_vendor = objc_runtime->GetDeclVendor()) {
            auto types = decl_vendor->FindTypes(ConstString(mangledName), 1);
            if (!types.empty()) {
              clang_type = types[0];
              LLDB_LOG_VERBOSE(GetLog(LLDBLog::Types),
                               "[LLDBTypeInfoProvider] using ObjC runtime decl "
                               "vendor type for {0}",
                               mangledName);
            } else {
              LLDB_LOG(
                  GetLog(LLDBLog::Types),
                  "[LLDBTypeInfoProvider] ObjC runtime failed to find type {0}",
                  mangledName);
            }
          }
    }

    bool is_imported = true;
    if (!clang_type)
      is_imported =
          ts->IsImportedType(swift_type.GetOpaqueQualType(), &clang_type);
    if (!is_imported || !clang_type) {
      HEALTH_LOG("[LLDBTypeInfoProvider] Could not find clang debug type info "
                 "for {0}",
                 mangledName);
      return nullptr;
    }

    // A value of foreign reference type is a pointer to the Clang object.
    if (ts->IsForeignReferenceType(swift_type.GetOpaqueQualType()))
      clang_type = clang_type.GetPointerType();

    return GetOrCreateTypeInfo(clang_type);
  }

  const swift::reflection::TypeInfo *
  GetOrCreateTypeInfo(CompilerType clang_type) {
    if (auto ti = m_runtime.lookupClangTypeInfo(clang_type))
      return *ti;

    auto &process = m_runtime.GetProcess();
    ExecutionContext exe_ctx;
    process.CalculateExecutionContext(exe_ctx);
    auto *exe_scope = exe_ctx.GetBestExecutionContextScope();
    TypeSystemSwiftTypeRef &typesystem = m_ts;
    // Build a TypeInfo for the Clang type.
    std::optional<uint64_t> size =
        llvm::expectedToOptional(clang_type.GetByteSize(exe_scope));
    auto bit_align = clang_type.GetTypeBitAlign(exe_scope);
    std::vector<swift::reflection::FieldInfo> fields;
    auto get_typeref =
        [&](CompilerType swift_type) -> const swift::reflection::TypeRef * {
      auto typeref_or_err = m_runtime.GetTypeRef(swift_type, &typesystem);
      if (!typeref_or_err) {
        LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), typeref_or_err.takeError(),
                        "{0}");
        return nullptr;
      }
      return &*typeref_or_err;
    };
    // Like IRGen (see ClangRecordLowering::collectUnionFields), describe a
    // union as opaque storage without spare bits.
    bool is_union =
        clang_type.GetCanonicalType().GetTypeClass() == eTypeClassUnion;
    if (clang_type.IsAggregateType() && !is_union) {
      // Recursively collect TypeInfo records for all fields.
      for (uint32_t i = 0, e = clang_type.GetNumFields(&exe_ctx); i != e; ++i) {
        std::string name;
        uint64_t bit_offset = 0;
        uint32_t bitfield_bit_size = 0;
        bool is_bitfield = false;
        CompilerType field_type = clang_type.GetFieldAtIndex(
            i, name, &bit_offset, &bitfield_bit_size, &is_bitfield);
        if (is_bitfield) {
          // RecordTypeInfo::getSpareBits skips fields without a TypeRef; the
          // bitfield's type serves as one and is otherwise unused.
          auto *typeref = get_typeref(
              typesystem.ConvertClangTypeToSwiftType(field_type, m_flavor));
          if (!typeref) {
            fields.clear();
            break;
          }
          i = AddBitfieldStorage(clang_type, i, e, *typeref, fields);
          continue;
        }
        CompilerType swift_type;
        if (field_type.IsAnonymousType()) {
          // Store anonymous tuples in a side table, to solve the
          // problem that they cannot be looked up by name.
          static unsigned m_num_anonymous_clang_types = 0;
          std::string unique_swift_name(field_type.GetTypeName());
          llvm::raw_string_ostream(unique_swift_name)
              << '#' << m_num_anonymous_clang_types++;
          swift_type =
              typesystem.CreateClangStructType(unique_swift_name, m_flavor);
          auto *key = swift_type.GetMangledTypeName().AsCString(nullptr);
          m_runtime.RegisterAnonymousClangType(key, field_type);
        } else {
          swift_type =
              typesystem.ConvertClangTypeToSwiftType(field_type, m_flavor);
        }
        const swift::reflection::TypeRef *typeref = get_typeref(swift_type);

        const swift::reflection::TypeInfo *field_ti =
            GetOrCreateTypeInfo(field_type);
        if (!field_ti) {
          LLDB_LOG(GetLog(LLDBLog::Types),
                   "[LLDBTypeInfoProvider] no TypeInfo for field {0} of {1}",
                   name, clang_type.GetTypeName());
          // Without a TypeInfo for every field, the record can't say which
          // of its bits are spare or where its extra inhabitants are, so
          // describe it opaquely like a Clang type without fields.
          fields.clear();
          break;
        }
        fields.push_back(
            {name, (unsigned)bit_offset / 8, 0, typeref, *field_ti});
      }
    }
    return m_runtime.emplaceClangTypeInfo(clang_type, size, bit_align, fields);
  }

  /// Append the storage of the run of bitfields that starts with field
  /// \p first of \p record to \p fields, and return the index of the last
  /// field in the run. Like IRGen (see
  /// ClangRecordLowering::collectStructFields), describe it as opaque bytes
  /// without spare bits, so multi-payload enums don't look for their tag in
  /// them.
  uint32_t
  AddBitfieldStorage(CompilerType record, uint32_t first, uint32_t num_fields,
                     const swift::reflection::TypeRef &typeref,
                     std::vector<swift::reflection::FieldInfo> &fields) {
    uint64_t bit_begin = 0;
    uint64_t bit_end = 0;
    auto add_storage = [&]() {
      uint64_t byte_begin = bit_begin / 8;
      uint64_t byte_end = llvm::divideCeil(bit_end, 8);
      if (byte_end > byte_begin)
        fields.push_back(
            {"", (unsigned)byte_begin, 0, &typeref,
             *m_runtime.getOpaqueStorageTypeInfo(byte_end - byte_begin)});
    };
    uint32_t i = first;
    for (; i != num_fields; ++i) {
      std::string name;
      uint64_t bit_offset = 0;
      uint32_t bit_size = 0;
      bool is_bitfield = false;
      record.GetFieldAtIndex(i, name, &bit_offset, &bit_size, &is_bitfield);
      if (!is_bitfield)
        break;
      if (i == first) {
        bit_begin = bit_offset;
      } else if (bit_offset % 32 == 0) {
        // Like IRGen, start a new storage unit at each 32-bit boundary.
        add_storage();
        bit_begin = bit_offset;
      }
      bit_end = bit_offset + bit_size;
    }
    add_storage();
    return i - 1;
  }
};

void SwiftLanguageRuntime::RegisterAnonymousClangType(const char *key,
                                                      CompilerType clang_type) {
  const std::lock_guard<std::recursive_mutex> locker(m_clang_type_info_mutex);
  m_anonymous_clang_types.insert({key, clang_type});
}

CompilerType SwiftLanguageRuntime::LookupAnonymousClangType(const char *key) {
  const std::lock_guard<std::recursive_mutex> locker(m_clang_type_info_mutex);
  return m_anonymous_clang_types.lookup(key);
}

std::optional<const swift::reflection::TypeInfo *>
SwiftLanguageRuntime::lookupClangTypeInfo(CompilerType clang_type) {
  std::lock_guard<std::recursive_mutex> locker(m_clang_type_info_mutex);
  lldb::opaque_compiler_type_t opaque_type = clang_type.GetOpaqueQualType();
  if (m_clang_type_info_negative_cache.contains(opaque_type))
    return nullptr;
  {
    auto it = m_clang_builtin_type_info.find(opaque_type);
    if (it != m_clang_builtin_type_info.end())
      return it->second.get();
  }
  {
    auto it = m_clang_record_type_info.find(opaque_type);
    if (it != m_clang_record_type_info.end())
      return it->second.get();
  }
  return {};
}

const swift::reflection::TypeInfo *SwiftLanguageRuntime::emplaceClangTypeInfo(
    CompilerType clang_type, std::optional<uint64_t> byte_size,
    std::optional<size_t> bit_align,
    llvm::ArrayRef<swift::reflection::FieldInfo> fields) {
  const std::lock_guard<std::recursive_mutex> locker(m_clang_type_info_mutex);
  if (!byte_size || !bit_align) {
    m_clang_type_info_negative_cache.insert(clang_type.GetOpaqueQualType());
    return nullptr;
  }
  assert(*bit_align % 8 == 0 && "Bit alignment no a multiple of 8!");
  auto byte_align = *bit_align / 8;
  // The stride is the size rounded up to alignment.
  const size_t byte_stride = llvm::alignTo(*byte_size, byte_align);
  unsigned extra_inhabitants = 0;
  if (clang_type.IsPointerType())
    extra_inhabitants = swift::swift_getHeapObjectExtraInhabitantCount();

  if (fields.empty()) {
    auto it_b = m_clang_builtin_type_info.insert(
        {clang_type.GetOpaqueQualType(),
         std::make_unique<swift::reflection::BuiltinTypeInfo>(
             *byte_size, byte_align, byte_stride, extra_inhabitants,
             swift::reflection::BitwiseBorrowability::TakableAndBorrowable,
             /*AFD=*/false)});
    return it_b.first->second.get();
  }
  auto it_b = m_clang_record_type_info.insert(
      {clang_type.GetOpaqueQualType(),
       std::make_unique<swift::reflection::RecordTypeInfo>(
           *byte_size, byte_align, byte_stride, extra_inhabitants,
           swift::reflection::BitwiseBorrowability::None,
           /*AFD=*/true, swift::reflection::RecordKind::Struct, fields)});
  return it_b.first->second.get();
}

const swift::reflection::TypeInfo *
SwiftLanguageRuntime::getOpaqueStorageTypeInfo(uint64_t byte_size) {
  const std::lock_guard<std::recursive_mutex> locker(m_clang_type_info_mutex);
  auto &ti = m_opaque_storage_type_info[byte_size];
  if (!ti)
    ti = std::make_unique<swift::reflection::BuiltinTypeInfo>(
        byte_size, /*Alignment=*/1, /*Stride=*/byte_size,
        /*NumExtraInhabitants=*/0,
        swift::reflection::BitwiseBorrowability::TakableAndBorrowable,
        /*AFD=*/false);
  return ti.get();
}

std::optional<uint64_t>
SwiftLanguageRuntime::GetMemberVariableOffsetRemoteMirrors(
    CompilerType instance_type, ValueObject *instance,
    llvm::StringRef member_name, Status *error) {
  LLDB_LOG(GetLog(LLDBLog::Types), "using remote mirrors");
  auto ts =
      instance_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwiftTypeRef>();
  if (!ts) {
    if (error)
      *error = Status::FromErrorString("not a Swift type");
    return {};
  }

  // Try the static type metadata.
  auto frame = instance ? instance->GetExecutionContextRef().GetFrameSP().get()
                        : nullptr;
  auto ti_or_err = GetSwiftRuntimeTypeInfo(instance_type, frame);
  if (!ti_or_err) {
    LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), ti_or_err.takeError(), "{0}");
    return {};
  }
  auto *ti = &*ti_or_err;
  if (auto *rti =
          llvm::dyn_cast_or_null<swift::reflection::RecordTypeInfo>(ti)) {
    auto fields = rti->getFields();

    // Handle tuples.
    if (rti->getRecordKind() == swift::reflection::RecordKind::Tuple) {
      unsigned tuple_idx;
      if (member_name.getAsInteger(10, tuple_idx) ||
          tuple_idx >= rti->getNumFields()) {
        if (error)
          *error = Status::FromErrorString("tuple index out of bounds");
        return {};
      }
      return fields[tuple_idx].Offset;
    }

    // Handle other record types.
   for (auto &field : fields)
      if (StringRef(field.Name) == member_name)
        return field.Offset;
  }

  // Try the instance type metadata.
  std::optional<uint64_t> result;
  if (!instance)
    return result;
  ForEachSuperClassType(*instance, [&](SuperClassType super_class) -> bool {
    auto *ti = super_class.get_record_type_info();
    if (!ti)
      return false;

    for (auto &field : ti->getFields())
      if (StringRef(field.Name) == member_name) {
        result = field.Offset;
        return true;
      }
    return false;
  });
  return result;
}

std::optional<uint64_t> SwiftLanguageRuntime::GetMemberVariableOffset(
    CompilerType instance_type, ValueObject *instance,
    llvm::StringRef member_name, Status *error) {
  std::optional<uint64_t> offset;

  if (!instance_type.IsValid())
    return {};

  LLDB_LOG(GetLog(LLDBLog::Types),
           "[GetMemberVariableOffset] asked to resolve offset for member {0}",
           member_name);

  // Using the module context for RemoteAST is cheaper but only safe
  // when there is no dynamic type resolution involved.
  // If this is already in the expression context, ask RemoteAST.
  if (instance_type.GetTypeSystem().isa_and_nonnull<SwiftASTContext>())
    offset =
        GetMemberVariableOffsetRemoteAST(instance_type, instance, member_name);
  if (!offset) {
    // Convert to a TypeRef-type, if necessary.
    if (auto module_ctx =
            instance_type.GetTypeSystem().dyn_cast_or_null<SwiftASTContext>())
      instance_type =
          module_ctx->GetTypeRefType(instance_type.GetOpaqueQualType());

    offset = GetMemberVariableOffsetRemoteMirrors(instance_type, instance,
                                                  member_name, error);
#ifndef NDEBUG
    if (ModuleList::GetGlobalModuleListProperties()
            .GetSwiftValidateTypeSystem()) {
      // Convert to an AST type, if necessary.
      if (auto ts = instance_type.GetTypeSystem()
                        .dyn_cast_or_null<TypeSystemSwiftTypeRef>()) {
        ExecutionContext exe_ctx = instance->GetExecutionContextRef().Lock(false);
        instance_type = ts->ReconstructType(instance_type, &exe_ctx);
      }
      auto reference = GetMemberVariableOffsetRemoteAST(instance_type, instance,
                                                        member_name);
      if (reference.has_value() && offset != reference) {
        instance_type.dump();
        llvm::dbgs() << "member_name = " << member_name << "\n";
        llvm::dbgs() << "remote mirrors: " << offset << "\n";
        llvm::dbgs() << "remote AST: " << reference << "\n";
        //      assert(offset == reference && "RemoteAST and Remote Mirrors
        //      diverge");
      }
    }
#endif
  }
  if (offset) {
    LLDB_LOG(GetLog(LLDBLog::Types),
             "[GetMemberVariableOffset] offset of {0} is {1}",
             member_name, *offset);
  } else {
    LLDB_LOG(GetLog(LLDBLog::Types), "[GetMemberVariableOffset] failed for {0}",
             member_name);
    if (error)
      *error = Status::FromErrorString("could not resolve member offset");
  }
  return offset;
}

namespace {

class ProgressRAII {
  Progress m_progress;
  LLDBMemoryReader &m_memory_reader;
public:
  ProgressRAII(std::string title, Debugger *debugger,
               LLDBMemoryReader &memory_reader)
      : m_progress(title, {}, {}, debugger,
                   Progress::kDefaultHighFrequencyReportTime),
        m_memory_reader(memory_reader) {
    m_memory_reader.SetProgressCallback([&](StringRef message) {
      m_progress.Increment(1, message.str());
    });
  }
  ~ProgressRAII() { m_memory_reader.SetProgressCallback(); };
};

CompilerType GetTypeFromTypeRef(TypeSystemSwiftTypeRef &ts,
                                const swift::reflection::TypeRef *type_ref,
                                swift::Mangle::ManglingFlavor flavor) {
  if (!type_ref)
    return {};
  swift::Demangle::Demangler dem;
  swift::Demangle::NodePointer node = type_ref->getDemangling(dem);
  // TODO: the mangling flavor should come from the TypeRef.
  return ts.RemangleAsType(dem, node, flavor);
}

struct ExistentialSyntheticChild {
  std::string name;
  std::function<CompilerType(void)> get_type;
};

/// Return the synthetic children of an Existential type.
/// The closure in get_type will depend on ts and tr.
/// Roughly corresponds to GetExistentialTypeChild() in SwiftASTContext.cpp
llvm::SmallVector<ExistentialSyntheticChild, 4>
GetExistentialSyntheticChildren(TypeSystemSwiftTypeRef &ts,
                                const swift::reflection::TypeRef *tr,
                                const swift::reflection::TypeInfo *ti,
                                swift::Mangle::ManglingFlavor flavor) {
  llvm::SmallVector<ExistentialSyntheticChild, 4> children;
  auto *protocol_composition_tr =
      llvm::dyn_cast<swift::reflection::ProtocolCompositionTypeRef>(tr);
  if (!protocol_composition_tr)
    return children;
  if (!ti)
    return children;
  auto *rti = llvm::dyn_cast<swift::reflection::RecordTypeInfo>(ti);
  if (rti || llvm::isa<swift::reflection::ReferenceTypeInfo>(ti)) {
    TypeSystemSwiftTypeRefSP ts_sp = ts.GetTypeSystemSwiftTypeRef();
    children.push_back({"object", [=]() {
                          if (auto *super_class_tr =
                                  protocol_composition_tr->getSuperclass())
                            return GetTypeFromTypeRef(*ts_sp, super_class_tr,
                                                      flavor);
                          else
                            return rti ? ts_sp->GetBuiltinUnknownObjectType(
                                             flavor)
                                       : ts_sp->GetBuiltinRawPointerType(
                                             flavor);
                        }});
    if (rti) {
      auto &fields = rti->getFields();
      // We replaced "object" with a more specific type.
      for (unsigned i = 1; i < fields.size(); ++i) {
        TypeSystemSwiftTypeRefSP ts_sp = ts.GetTypeSystemSwiftTypeRef();
        auto *type_ref = fields[i].TR;
        children.push_back(
            {fields[i].Name,
             [=]() { return GetTypeFromTypeRef(*ts_sp, type_ref, flavor); }});
      }
    }
  }
  assert(children.size());
  return children;
}

/// Log the fact that a type kind is not supported.
void LogUnimplementedTypeKind(const char *function, CompilerType type) {
  // When running the test suite assert that all cases are covered.
  HEALTH_LOG("{0}: unimplemented type info in {1}", type.GetMangledTypeName(),
             function);
#ifndef NDEBUG
  llvm::dbgs() << function << ": unimplemented type info in "
               << type.GetMangledTypeName() << "\n";
  if (ModuleList::GetGlobalModuleListProperties().GetSwiftValidateTypeSystem())
    assert(false && "not implemented");
#endif
}

/// Resolve a (chain of) typedefs.
CompilerType GetTypedefedTypeRecursive(CompilerType type) {
  // Guard against cycles.
  for (unsigned i = 0; i < 128; ++i) {
    if (!type.IsTypedefType())
      return type;
    type = type.GetTypedefedType();
  }
  return type;
}

/// Return \p valobj, whose Swift type \p swift_type was imported from
/// \p clang_type, as a value of \p clang_type.
ValueObjectSP GetAsClangValueObject(ValueObject &valobj,
                                    CompilerType swift_type,
                                    CompilerType clang_type,
                                    const ExecutionContext &exe_ctx) {
  // A value of foreign reference type is a pointer to the Clang object. Any
  // other imported value is laid out like the Clang object.
  if (TypeSystemSwift::IsForeignReferenceType(swift_type))
    return valobj.CreateChildValueObjectFromAddress(
        valobj.GetName().GetStringRef(), valobj.GetPointerValue().address,
        exe_ctx, clang_type);
  return valobj.Cast(clang_type);
}

} // namespace

CompilerType
SwiftLanguageRuntime::GetOriginalClangType(CompilerType type,
                                           TypeSystemSwiftTypeRef &ts) {
  // Anonymous Clang types are registered under made-up names that look
  // imported, so IsImportedType() would search the debug info for them in
  // vain.
  CompilerType clang_type =
      LookupAnonymousClangType(type.GetMangledTypeName().AsCString(nullptr));
  if (clang_type)
    return GetTypedefedTypeRecursive(clang_type);
  if (!ts.IsImportedType(type.GetOpaqueQualType(), &clang_type))
    return {};
  if (!clang_type) {
    LLDB_LOG_VERBOSE(GetLog(LLDBLog::Types),
                     "no Clang type found for imported type {0}",
                     type.GetMangledTypeName());
    return {};
  }
  return GetTypedefedTypeRecursive(clang_type);
}

/// This class exists to unify iteration over runtime type
/// information. The visitor callback has closure parameters that can
/// be called to make additional expensive queries on a child.
///
/// TODO: This is not the final evolution step.
///
/// - We probably should remove the "depth" parameter entirely and
///   implement the access path computation for
///   GetIndexOfChildMemberWithName at a different layer.
///
/// -  We could cache the results for the last execution context.
class SwiftRuntimeTypeVisitor {
  SwiftLanguageRuntime &m_runtime;
  ExecutionContext m_exe_ctx;
  swift::Mangle::ManglingFlavor m_flavor =
      swift::Mangle::ManglingFlavor::Default;
  CompilerType m_type;
  ValueObject *m_valobj = nullptr;
  bool m_hide_superclass = false;
  bool m_omit_empty_base_classes = true;
  bool m_visit_superclass = false;

  void SetFlavor() {
    auto mangled_name = m_type.GetMangledTypeName();
    m_flavor =
        SwiftLanguageRuntime::GetManglingFlavor(mangled_name.GetStringRef());
  }

public:
  struct ChildInfo {
    uint32_t byte_size = 0;
    int32_t byte_offset = 0;
    uint32_t bitfield_bit_size = 0;
    uint32_t bitfield_bit_offset = 0;
    bool is_base_class = false;
    bool is_deref_of_parent = false;
    bool is_enum = false;
    uint64_t language_flags = 0;
  };
  using GetChildInfoClosure = std::function<llvm::Expected<ChildInfo>(void)>;
  using GetChildNameClosure = std::function<std::string(void)>;

  /// If callback returns an error the visitor is cancelled and the
  /// error is returned. The \c type parameter is the type of the
  /// visited child, the \c depth parameter is the nesting depth.
  using VisitCallback = std::function<llvm::Error(
      CompilerType, unsigned, GetChildNameClosure, GetChildInfoClosure)>;
  SwiftRuntimeTypeVisitor(SwiftLanguageRuntime &runtime, CompilerType type,
                          ValueObject *valobj, bool omit_empty_base_classes)
      : m_runtime(runtime), m_type(type), m_valobj(valobj),
        m_omit_empty_base_classes(omit_empty_base_classes) {
    if (valobj)
      m_exe_ctx = valobj->GetExecutionContextRef();
    SetFlavor();
  }
  SwiftRuntimeTypeVisitor(SwiftLanguageRuntime &runtime, CompilerType type,
                          ExecutionContextScope *exe_scope,
                          bool hide_superclass, bool omit_empty_base_classes)
      : m_runtime(runtime), m_type(type), m_hide_superclass(hide_superclass),
        m_omit_empty_base_classes(omit_empty_base_classes) {
    if (exe_scope)
      exe_scope->CalculateExecutionContext(m_exe_ctx);
    SetFlavor();
  }
  SwiftRuntimeTypeVisitor(SwiftLanguageRuntime &runtime, CompilerType type,
                          ExecutionContext *exe_ctx, bool hide_superclass,
                          bool omit_empty_base_classes, bool visit_superclass)
      : m_runtime(runtime), m_type(type), m_hide_superclass(hide_superclass),
        m_omit_empty_base_classes(omit_empty_base_classes),
        m_visit_superclass(visit_superclass) {
    if (exe_ctx)
      m_exe_ctx = *exe_ctx;
    SetFlavor();
  }
  llvm::Error VisitAllChildren(VisitCallback callback) {
    return VisitImpl({}, callback).takeError();
  }
  llvm::Expected<unsigned> CountChildren() { return VisitImpl({}, {}); }
  llvm::Error VisitChildAtIndex(unsigned idx, VisitCallback callback) {
    return VisitImpl(idx, callback).takeError();
  }

private:
  /// Implements all three kinds of traversals in one function to
  /// centralize the logic. If not counting (= visit_callback exists)
  /// the function returns 0 on success.
  llvm::Expected<unsigned> VisitImpl(std::optional<unsigned> visit_only,
                                     VisitCallback visit_callback);
};

/// Augment generic reflection failures with LLDB-specific explanations.
static llvm::Error AugmentReflectionError(llvm::Error error) {
  std::string message;
  llvm::handleAllErrors(std::move(error), [&](const llvm::ErrorInfoBase &info) {
    message = info.message();
  });
  if (llvm::StringRef(message).contains("accessor function symbolic reference"))
    message += ": non-copyable fields in resilient types with "
               "a deployment target < 27.0 are not supported in LLDB";
  return llvm::createStringError(message);
}

llvm::Expected<unsigned>
SwiftRuntimeTypeVisitor::VisitImpl(std::optional<unsigned> visit_only,
                                   VisitCallback visit_callback) {
  if (!m_type)
    return llvm::createStringError("invalid type");

  const unsigned success = 0;
  bool count_only = !visit_callback;
  auto ts_or_err =
      SwiftLanguageRuntime::GetReflectionTypeSystem(m_type, m_exe_ctx);
  if (!ts_or_err)
    return ts_or_err.takeError();
  auto &ts = *ts_or_err->get();

  // Deal with the LLDB-only SILPackType variant.
  if (auto pack_type_info = ts.IsSILPackType(m_type)) {
    if (!pack_type_info->expanded)
      return llvm::createStringError("unimplemented kind of SIL pack type");
    if (count_only)
      return pack_type_info->count;

    auto visit_pack_element = [&](CompilerType pack_element_type,
                                  unsigned idx) {
      auto get_name = [&]() -> std::string {
        std::string name;
        llvm::raw_string_ostream os(name);
        os << '.' << idx;
        return name;
      };
      auto get_info = [&]() -> llvm::Expected<ChildInfo> {
        ChildInfo child;
        auto size_or_err = m_runtime.GetBitSize(
            pack_element_type, m_exe_ctx.GetBestExecutionContextScope());
        if (!size_or_err)
          return size_or_err.takeError();
        child.byte_size = *size_or_err;
        int stack_dir = -1;
        child.byte_offset = ts.GetPointerByteSize() * idx * stack_dir;
        child.bitfield_bit_size = 0;
        child.bitfield_bit_offset = 0;
        child.is_base_class = false;
        child.is_deref_of_parent = true;
        return child;
      };
      return visit_callback(pack_element_type, 0, get_name, get_info);
    };
    for (unsigned i = 0; i < pack_type_info->count; ++i)
      if (!visit_only || *visit_only == i)
        if (auto err =
                visit_pack_element(ts.GetSILPackElementAtIndex(m_type, i), i))
          return err;
    return success;
  }

  auto visit_clang_type =
      [&](CompilerType clang_type) -> llvm::Expected<unsigned> {
    auto swiftify = [&](CompilerType type) {
      if (!type.GetTypeSystem().isa_and_nonnull<TypeSystemClang>())
        return type;
      CompilerType swift_type = ts.ConvertClangTypeToSwiftType(type, m_flavor);
      return swift_type ? swift_type : type;
    };
    unsigned depth = 0;
    auto n_or_err =
        clang_type.GetNumChildren(m_omit_empty_base_classes, &m_exe_ctx);
    if (!n_or_err)
      return n_or_err.takeError();
    unsigned n = *n_or_err;
    bool is_signed, is_enum = clang_type.IsEnumerationType(is_signed);
    if (count_only)
      return is_enum ? 1 : n;
    if (is_enum) {
      auto get_name = [&]() -> std::string { return "rawValue"; };
      auto get_info = [&]() -> llvm::Expected<ChildInfo> {
        auto ts =
            clang_type.GetTypeSystem().dyn_cast_or_null<TypeSystemClang>();

        if (!ts)
          return llvm::createStringError("no clang type system");
        clang::EnumDecl *enum_decl = ts->GetAsEnumDecl(clang_type);
        if (!enum_decl)
          return llvm::createStringError("no enum decl");
        swift::Demangle::Demangler dem;
        CompilerType raw_value =
            CompilerType(ts, enum_decl->getIntegerType().getAsOpaquePtr());

        auto bit_size =
            raw_value.GetBitSize(m_exe_ctx.GetBestExecutionContextScope());
        if (!bit_size)
          return bit_size.takeError();
        ChildInfo child;
        child.byte_size = *bit_size / 8;
        child.byte_offset = 0;
        child.bitfield_bit_size = 0;
        child.bitfield_bit_offset = 0;
        child.is_base_class = false;
        child.is_deref_of_parent = false;
        child.language_flags = 0;
        return child;
      };
      return visit_callback(clang_type, depth, get_name, get_info);
    }
    // The offset of a virtual base depends on the dynamic type of the object,
    // so TypeSystemClang reads it from the vtable, which it can only do given
    // a value of the C++ class type.
    ValueObjectSP clang_valobj;
    if (m_valobj && clang_type.GetNumVirtualBaseClasses())
      clang_valobj =
          GetAsClangValueObject(*m_valobj, m_type, clang_type, m_exe_ctx);
    for (unsigned i = 0; i < n; ++i)
      if (!visit_only || *visit_only == i) {
        bool transparent_pointers = false;
        bool ignore_array_bounds = false;
        auto clang_child_or_err = clang_type.GetChildAtIndex(
            &m_exe_ctx, i, transparent_pointers, m_omit_empty_base_classes,
            ignore_array_bounds, clang_valobj.get());
        if (!clang_child_or_err)
          return clang_child_or_err.takeError();
        const ChildTypeInfo &clang_child = *clang_child_or_err;
        ChildInfo child;
        child.byte_size = clang_child.byte_size;
        child.byte_offset = clang_child.byte_offset;
        child.bitfield_bit_size = clang_child.bitfield_bit_size;
        child.bitfield_bit_offset = clang_child.bitfield_bit_offset;
        child.is_base_class = clang_child.is_base_class;
        child.is_deref_of_parent = clang_child.is_deref_of_parent;
        child.language_flags = clang_child.language_flags;
        // A base class of a foreign reference type is a subobject of the
        // same Clang object, not a reference of its own.
        bool is_subobject = child.is_base_class &&
                            TypeSystemSwift::IsForeignReferenceType(m_type);
        CompilerType type =
            is_subobject ? clang_child.type : swiftify(clang_child.type);
        auto get_name = [&]() -> std::string { return clang_child.name; };
        auto get_info = [&]() -> llvm::Expected<ChildInfo> { return child; };
        if (auto err = visit_callback(type, depth, get_name, get_info))
          return err;
      }
    return success;
  };

  {
    CompilerType clang_type = m_runtime.GetOriginalClangType(m_type, ts);
    if (clang_type) {
      auto result = visit_clang_type(clang_type);
      if (result)
        return result;
      // FIXME: It would be nice not to fall through here. CFStringRef
      // needs this path right now.
      LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), result.takeError(),
                      "could not resolve as clang type: {0}");
    }
    // Without a Clang definition, a foreign reference is an opaque pointer.
    // There is no Swift reflection metadata to fall back to.
    if (TypeSystemSwift::IsForeignReferenceType(m_type))
      return success;
  }

  // The actual conversion from the FieldInfo record.
  auto visit_field_info =
      [&](const swift::reflection::FieldInfo &field,
          std::optional<TypeSystemSwift::TupleElement> tuple,
          bool hide_existentials, bool is_enum,
          unsigned depth = 0) -> llvm::Expected<unsigned> {
    auto get_name = [&]() -> std::string {
      return tuple ? tuple->element_name.GetStringRef().str() : field.Name;
    };
    // SwiftASTContext hardcodes the members of protocols as raw
    // pointers. Remote Mirrors reports them as UnknownObject instead.
    if (hide_existentials &&
        ts.IsExistentialType(m_type.GetOpaqueQualType(), &m_exe_ctx)) {
      auto get_info = [&]() -> llvm::Expected<ChildInfo> {
        ChildInfo child;
        child.byte_size = field.TI.getSize();
        child.byte_offset = field.Offset;
        child.bitfield_bit_size = 0;
        child.bitfield_bit_offset = 0;
        child.is_base_class = false;
        child.is_deref_of_parent = false;
        child.language_flags = 0;
        return child;
      };
      CompilerType type = ts.GetRawPointerType(m_flavor);
      if (auto err = visit_callback(type, depth, get_name, get_info))
        return err;
      return success;
    }
    CompilerType field_type;
    if (tuple)
      field_type = tuple->element_type;
    else {
      if (!field_type)
        field_type = GetTypeFromTypeRef(ts, field.TR, m_flavor);
    }
    auto get_info = [&]() -> llvm::Expected<ChildInfo> {
      ChildInfo child;
      child.byte_size = field.TI.getSize();
      // Bug-for-bug compatibility. See comment in
      // SwiftASTContext::GetBitSize().
      if (field_type.IsFunctionType())
        child.byte_size = ts.GetPointerByteSize();
      child.byte_offset = field.Offset;
      child.bitfield_bit_size = 0;
      child.bitfield_bit_offset = 0;
      child.is_base_class = false;
      child.is_deref_of_parent = false;
      child.language_flags = 0;
      return child;
    };
    if (auto err = visit_callback(field_type, depth, get_name, get_info))
      return err;
    return success;
  };

  // Try the static type metadata.
  const swift::reflection::TypeRef *tr = nullptr;
  auto ti_or_err = m_runtime.GetSwiftRuntimeTypeInfo(
      m_type, m_exe_ctx.GetBestExecutionContextScope(), &tr);
  if (!ti_or_err) {
    // For class types with no field descriptor (e.g., forward
    // declarations in embedded Swift), fall back to reading the class
    // instance layout from the instance pointer in memory.
    if (m_valobj &&
        Flags(m_type.GetTypeInfo()).AllSet(eTypeIsClass | eTypeIsSwift)) {
      lldb::addr_t instance = ::MaskMaybeBridgedPointer(
          m_runtime.GetProcess(), m_valobj->GetPointerValue().address);
      if (instance != LLDB_INVALID_ADDRESS) {
        auto *desc_finder =
            ts.GetDescriptorFinder(m_exe_ctx.GetBestExecutionContextScope());
        LLDBTypeInfoProvider tip(m_runtime, ts, m_flavor);
        ThreadSafeReflectionContext reflection_ctx =
            m_runtime.GetReflectionContext();
        if (reflection_ctx) {
          llvm::consumeError(ti_or_err.takeError());
          ti_or_err = reflection_ctx->GetTypeInfoFromInstance(instance, &tip,
                                                              desc_finder);
        }
      }
    }
    if (!ti_or_err)
      return ti_or_err.takeError();
  }
  auto *ti = &*ti_or_err;

  // Structs and Tuples.
  if (auto *rti =
          llvm::dyn_cast_or_null<swift::reflection::RecordTypeInfo>(ti)) {
    auto fields = rti->getFields();

    // Handle tuples.
    std::optional<TypeSystemSwift::TupleElement> tuple;
    if (rti->getRecordKind() == swift::reflection::RecordKind::Tuple) {
      if (count_only)
        return fields.size();
      for (unsigned i = 0; i < fields.size(); ++i)
        if (!visit_only || *visit_only == i) {
          tuple = ts.GetTupleElement(m_type.GetOpaqueQualType(), i, &m_exe_ctx);
          auto result = visit_field_info(fields[i], tuple,
                                         /*hide_existentials=*/true,
                                         /*is_enum=*/false);
          if (!result)
            return result.takeError();
        }
      return success;
    }

    if (rti->getRecordKind() ==
        swift::reflection::RecordKind::OpaqueExistential) {
      auto visit_existential = [&](unsigned idx) -> llvm::Expected<unsigned> {
        // Compatibility with SwiftASTContext.
        if (idx < 3) {
          auto get_name = [&]() -> std::string {
            std::string child_name = "payload_data_";
            child_name += ('0' + idx);
            return child_name;
          };
          auto get_info = [&]() -> llvm::Expected<ChildInfo> {
            ChildInfo child;
            child.byte_size = ts.GetPointerByteSize();
            child.byte_offset = ts.GetPointerByteSize() * idx;
            child.bitfield_bit_size = 0;
            child.bitfield_bit_offset = 0;
            child.is_base_class = false;
            child.is_deref_of_parent = false;
            child.language_flags = 0;
            return child;
          };
          if (auto err = visit_callback(ts.GetRawPointerType(m_flavor), 0,
                                        get_name, get_info))
            return err;
          return success;
        }
        return visit_field_info(fields[idx - 3], tuple,
                                /*hide_existentials=*/false,
                                /*is_enum=*/false);
      };
      if (count_only)
        return fields.size() + 3;

      for (unsigned i = 0; i < fields.size() + 3; ++i)
        if (!visit_only || *visit_only == i) {
          auto result = visit_existential(i);
          if (!result)
            return result.takeError();
        }
      return success;
    }

    if (rti->getRecordKind() ==
        swift::reflection::RecordKind::ClassExistential) {
      // Compatibility with SwiftASTContext.
      auto children = GetExistentialSyntheticChildren(ts, tr, ti, m_flavor);
      if (count_only)
        return children.size();
      auto visit_existential = [&](ExistentialSyntheticChild c, unsigned idx) {
        auto get_name = [&]() -> std::string { return c.name; };
        auto get_info = [&]() -> llvm::Expected<ChildInfo> {
          ChildInfo child;
          child.byte_size = ts.GetPointerByteSize();
          child.byte_offset = ts.GetPointerByteSize() * idx;
          child.bitfield_bit_size = 0;
          child.bitfield_bit_offset = 0;
          child.is_base_class = false;
          child.is_deref_of_parent = false;
          child.language_flags = 0;
          return child;
        };
        return visit_callback(c.get_type(), 0, get_name, get_info);
      };
      for (unsigned i = 0; i < children.size(); ++i)
        if (!visit_only || *visit_only == i)
          if (auto err = visit_existential(children[i], i))
            return err;
      return success;
    }

    // Structs.
    if (count_only)
      return fields.size();
    for (unsigned i = 0; i < fields.size(); ++i)
      if (!visit_only || *visit_only == i) {
        auto result = visit_field_info(fields[i], tuple,
                                       /*hide_existentials=*/true,
                                       /*is_enum=*/false);
        if (!result)
          return result.takeError();
      }
    return success;
  }

  // Enums.
  if (llvm::dyn_cast_or_null<swift::reflection::EnumTypeInfo>(ti)) {
    // The dynamic "child" of a payload-carrying enum is provided by
    // the Enum synthetic child provider.
    return success;
  }

  // Objects.
  if (auto *rti =
          llvm::dyn_cast_or_null<swift::reflection::ReferenceTypeInfo>(ti)) {
    // Is this an Existential?
    unsigned i = 0;
    auto children = GetExistentialSyntheticChildren(ts, tr, ti, m_flavor);
    if (children.size()) {
      if (count_only)
        return children.size();
      auto visit_existential = [&](ExistentialSyntheticChild c, unsigned idx) {
        auto get_name = [&]() -> std::string { return c.name; };
        auto get_info = [&]() -> llvm::Expected<ChildInfo> {
          ChildInfo child;
          child.byte_size = ts.GetPointerByteSize();
          child.byte_offset = ts.GetPointerByteSize() * idx;
          child.bitfield_bit_size = 0;
          child.bitfield_bit_offset = 0;
          child.is_base_class = false;
          child.is_deref_of_parent = false;
          child.language_flags = 0;
          return child;
        };
        return visit_callback(c.get_type(), 0, get_name, get_info);
      };
      for (unsigned i = 0; i < children.size(); ++i)
        if (!visit_only || *visit_only == i)
          if (auto err = visit_existential(children[i], i))
            return err;
      return success;
    }

    // Objects.
    switch (rti->getReferenceKind()) {
    case swift::reflection::ReferenceKind::Weak:
    case swift::reflection::ReferenceKind::Unowned:
    case swift::reflection::ReferenceKind::Unmanaged:
      // Weak references are implicitly Optionals, optionals have only synthetic
      // children.
      if (count_only)
        return 0;
      if (!visit_only || *visit_only == 0) {
        return success;
      }
      break;
    default:
      break;
    }

    // If this is a function type ref and a reference type info this is an objc
    // block. Blocks have no children.
    if (const auto *func_tr =
            llvm::dyn_cast_or_null<swift::reflection::FunctionTypeRef>(tr)) {
      assert(func_tr->getFlags().getConvention() ==
                 swift::FunctionMetadataConvention::Block &&
             "Unexpected convention for reference function typeref!");
      if (count_only)
        return 0;
      return success;
    }

    bool found_start = false;
    using namespace swift::Demangle;
    Demangler dem;
    auto mangled = m_type.GetMangledTypeName().GetStringRef();
    NodePointer type_node = dem.demangleSymbol(mangled);
    llvm::StringRef type_name = TypeSystemSwiftTypeRef::GetBaseName(
        ts.CanonicalizeSugar(dem, type_node));

    ThreadSafeReflectionContext reflection_ctx =
        m_runtime.GetReflectionContext();
    if (!reflection_ctx)
      return llvm::createStringError("no reflection context");

    // Try the instance type metadata.
    if (!m_valobj) {
      // Static builtin types have no children.
      if (ts.IsBuiltinType(m_type))
        return 0;

      // Resolve ObjC references via the ObjC runtime.
      auto visit_objcclass = [&](const swift::reflection::ObjCClassTypeRef &tr)
          -> llvm::Expected<unsigned> {
        const std::string &name = tr.getName();
        auto *process = m_exe_ctx.GetProcessPtr();
        if (!process)
          return llvm::createStringError(
              "cannot resolve objc type without process");
        auto objc_runtime = SwiftLanguageRuntime::GetObjCRuntime(*process);
        if (!objc_runtime)
          return llvm::createStringError("no Objective-C runtime");
        AppleObjCRuntime::ObjCISA isa = objc_runtime->GetISA(ConstString(name));
        if (!isa)
          return llvm::createStringError("no Objective-C class " + name);
        AppleObjCRuntime::ClassDescriptorSP desc_sp =
            objc_runtime->GetClassDescriptorFromISA(isa);
        if (!desc_sp)
          return llvm::createStringError("no class descriptor for " + name);
        bool has_super = !m_hide_superclass && desc_sp->GetSuperclass();
        unsigned n = 0;
        if (count_only)
          return has_super ? n + 1 : n;

        unsigned depth = 0;
        if (has_super)
          if (!visit_only || *visit_only == i) {
            if (AppleObjCRuntime::ClassDescriptorSP superclass_desc_sp =
                    desc_sp->GetSuperclass()) {
              auto get_name = [&]() -> std::string {
                return superclass_desc_sp->GetClassName().GetString();
              };
              auto get_info = [&]() -> llvm::Expected<ChildInfo> {
                return ChildInfo();
              };
              CompilerType type;
              if (TypeSP type_sp = superclass_desc_sp->GetType())
                type = type_sp->GetForwardCompilerType();
              if (auto err = visit_callback(type, depth, get_name, get_info))
                return err;
              if (visit_only)
                return success;
            }
          }
        // We could query the runtime for the children here but that
        // would be inconsistent with SwiftASTContext.
        return success;
      };
      if (auto *obj_tr =
              llvm::dyn_cast_or_null<swift::reflection::ObjCClassTypeRef>(tr))
        return visit_objcclass(*obj_tr);

      LLDBTypeInfoProvider tip(m_runtime, ts, m_flavor);
      auto cti_or_err = reflection_ctx->GetClassInstanceTypeInfo(
          *tr, &tip, m_flavor,
          ts.GetDescriptorFinder(m_exe_ctx.GetBestExecutionContextScope()));
      if (!cti_or_err)
        return AugmentReflectionError(cti_or_err.takeError());
      if (auto *rti = llvm::dyn_cast_or_null<swift::reflection::RecordTypeInfo>(
              &*cti_or_err)) {
        LLDB_LOG(GetLog(LLDBLog::Types),
                 "{0}: class RecordTypeInfo(num_fields={1})",
                 m_type.GetMangledTypeName(), rti->getNumFields());

        if (count_only) {
          // The superclass, if any, is an extra child.
          if (!m_hide_superclass &&
              reflection_ctx->LookupSuperclass(
                  *tr, m_flavor,
                  ts.GetDescriptorFinder(
                      m_exe_ctx.GetBestExecutionContextScope())))
            return rti->getNumFields() + 1;
          return rti->getNumFields();
        }
        if (m_visit_superclass) {
          unsigned depth = 0;
          reflection_ctx->ForEachSuperClassType(
              &tip, m_flavor,
              ts.GetDescriptorFinder(m_exe_ctx.GetBestExecutionContextScope()),
              tr, [&](SuperClassType sc) {
                auto *tr = sc.get_typeref();
                if (!tr || llvm::isa<swift::reflection::ObjCClassTypeRef>(tr))
                  return true;
                auto *cti = sc.get_record_type_info();
                if (!cti)
                  return true;

                if (auto *super_tr = reflection_ctx->LookupSuperclass(
                        *tr, m_flavor,
                        ts.GetDescriptorFinder(
                            m_exe_ctx.GetBestExecutionContextScope())))
                  if (auto error = visit_callback(
                          GetTypeFromTypeRef(ts, super_tr, m_flavor), depth,
                          []() -> std::string { return "<base class>"; },
                          []() -> llvm::Expected<ChildInfo> {
                            return ChildInfo();
                          })) {
                    LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), std::move(error),
                                    "{0}");
                    return true;
                  }

                auto &fields = cti->getFields();
                for (unsigned i = 0; i < fields.size(); ++i)
                  if (!visit_only || *visit_only == i) {
                    auto result = visit_field_info(fields[i], {},
                                                   /*hide_existentials=*/true,
                                                   /*is_enum=*/false, depth);
                    if (!result) {
                      LLDB_LOG_ERRORV(GetLog(LLDBLog::Types),
                                      result.takeError(), "{0}");
                      return true;
                    }
                  }
                ++depth;
                return false;
              });
          return success;
        }
        if (auto *super_tr = reflection_ctx->LookupSuperclass(
                *tr, m_flavor,
                ts.GetDescriptorFinder(
                    m_exe_ctx.GetBestExecutionContextScope()))) {
          auto get_name = []() -> std::string { return "<base class>"; };
          auto get_info = []() -> llvm::Expected<ChildInfo> {
            return ChildInfo();
          };

          if (auto error =
                  visit_callback(GetTypeFromTypeRef(ts, super_tr, m_flavor), 0,
                                 get_name, get_info))
            return error;
        }

        auto &fields = rti->getFields();
        for (unsigned i = 0; i < fields.size(); ++i)
          if (!visit_only || *visit_only == i) {
            auto result = visit_field_info(fields[i], {},
                                           /*hide_existentials=*/true,
                                           /*is_enum=*/false);
            if (!result)
              return result.takeError();
          }
        return success;
      }
      return llvm::createStringError("class instance is not a record: " +
                                     m_type.GetMangledTypeName().GetString());
    }

    CompilerType instance_type = m_valobj->GetCompilerType();
    auto instance_ts =
        instance_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
    if (!instance_ts)
      return llvm::createStringError("no typesystem");

    // LLDBTypeInfoProvider needs to be kept alive while supers gets accessed.
    llvm::SmallVector<SuperClassType, 2> supers;
    auto superclass_finder = [&](SuperClassType sc) -> bool {
      // If the typeref is invalid, we don't want to process it (for
      // example, this could be an artifical ObjC class).
      if (!sc.get_typeref())
        return false;

      if (!found_start) {
        // The ValueObject always points to the same class instance,
        // even when querying base classes. Drop base classes until we
        // reach the requested type.
        if (auto *tr = sc.get_typeref()) {
          NodePointer base_class = tr->getDemangling(dem);
          if (TypeSystemSwiftTypeRef::GetBaseName(base_class) != type_name)
            return false;
          found_start = true;
        }
      }
      supers.push_back(sc);
      return supers.size() >= 2;
    };

    LLDBTypeInfoProvider tip(m_runtime, ts, m_flavor);
    lldb::addr_t instance = ::MaskMaybeBridgedPointer(
        m_runtime.GetProcess(), m_valobj->GetPointerValue().address);

    auto *desc_finder =
        ts.GetDescriptorFinder(m_exe_ctx.GetBestExecutionContextScope());

    // Try out the instance pointer based super class traversal first, as its
    // usually faster.
    reflection_ctx->ForEachSuperClassType(&tip, desc_finder, instance,
                                          superclass_finder);

    if (supers.empty())
      // If the pointer based super class traversal failed (this may happen
      // when metadata is not present in the binary, for example: embedded
      // Swift), try the typeref based one next.
      reflection_ctx->ForEachSuperClassType(&tip, m_flavor, desc_finder, tr,
                                            superclass_finder);

    if (supers.empty() && tr) {
      LLDB_LOG(GetLog(LLDBLog::Types),
               "Couldn't find the type metadata for {0} in instance",
               m_type.GetTypeName());

      auto cti_or_err = reflection_ctx->GetClassInstanceTypeInfo(
          *tr, &tip, m_flavor, desc_finder);
      if (!cti_or_err)
        return AugmentReflectionError(cti_or_err.takeError());
      const swift::reflection::TypeInfo *cti = &*cti_or_err;
      if (auto *rti =
              llvm::dyn_cast_or_null<swift::reflection::RecordTypeInfo>(cti)) {
        auto fields = rti->getFields();

        if (count_only)
          return fields.size();

        for (unsigned i = 0; i < fields.size(); ++i)
          if (!visit_only || *visit_only == i) {
            auto result = visit_field_info(fields[i], {},
                                           /*hide_existentials=*/true,
                                           /*is_enum=*/false);
            if (!result)
              return result.takeError();
            return success;
          }
      }
    }

    // Handle the artificial base class fields.
    if (supers.size() > 1) {
      auto *type_ref = supers[1].get_typeref();
      auto *objc_tr =
          llvm::dyn_cast_or_null<swift::reflection::ObjCClassTypeRef>(type_ref);
      // SwiftASTContext hides the ObjC base class for Swift classes.
      if (!m_hide_superclass &&
          (!objc_tr || objc_tr->getName() != "_TtCs12_SwiftObject")) {
        if (!visit_only || *visit_only == i) {
          // A synthetic field for the base class itself.  Only the direct
          // base class gets injected. Its parent will be a nested
          // field in the base class.
          if (!type_ref) {
            auto get_name = [&]() -> std::string { return "<base class>"; };
            auto get_info = [&]() -> llvm::Expected<ChildInfo> {
              return ChildInfo();
            };
            if (auto err =
                    visit_callback(CompilerType(), 0, get_name, get_info))
              return err;
            if (visit_only)
              return success;
          }

          CompilerType super_type = GetTypeFromTypeRef(ts, type_ref, m_flavor);
          auto get_name = [&]() -> std::string {
            auto child_name = super_type.GetTypeName().GetStringRef().str();
            // FIXME: This should be fixed in GetDisplayTypeName instead!
            if (child_name == "__C.NSObject")
              child_name = "ObjectiveC.NSObject";
            return child_name;
          };
          auto get_info = [&]() -> llvm::Expected<ChildInfo> {
            ChildInfo child;
            if (auto *rti = supers[1].get_record_type_info())
              child.byte_size = rti->getSize();
            // FIXME: This seems wrong in SwiftASTContext.
            child.byte_size = ts.GetPointerByteSize();
            child.byte_offset = 0;
            child.bitfield_bit_size = 0;
            child.bitfield_bit_offset = 0;
            child.is_base_class = true;
            child.is_deref_of_parent = false;
            child.language_flags = 0;
            return child;
          };
          if (auto err = visit_callback(super_type, 0, get_name, get_info))
            return err;
          if (visit_only)
            return success;
        }
        ++i;
      }
    }
    if (supers.empty())
      return llvm::createStringError("could not get instance type info");

    // Handle the "real" fields.
    auto *object = supers[0].get_record_type_info();
    if (!object)
      return llvm::createStringError("no record type info");
    auto &fields = object->getFields();
    if (count_only)
      return i + fields.size();
    for (unsigned j = 0; j < fields.size(); ++j)
      if (!visit_only || *visit_only == i + j) {
        auto result = visit_field_info(fields[j], {},
                                       /*hide_existentials=*/true,
                                       /*is_enum=*/false);
        if (!result)
          return result.takeError();
      }
    return success;
  }

  // Fixed array.
  if (auto *ati = llvm::dyn_cast<swift::reflection::ArrayTypeInfo>(ti)) {
    LLDB_LOG(GetLog(LLDBLog::Types), "{0}: ArrayTypeInfo()",
             m_type.GetMangledTypeName().GetCString());
    auto *el_ti = ati->getElementTypeInfo();
    if (!el_ti)
      return llvm::createStringError("array without element type info: " +
                                     m_type.GetMangledTypeName().GetString());
    // We could also get the value out of the mangled type name, but
    // this is cheaper.
    unsigned stride = el_ti->getStride();
    if (!stride)
      return llvm::createStringError("Array without element stride: " +
                                     m_type.GetMangledTypeName().GetString());
    unsigned count = ati->getSize() / stride;
    if (count_only)
      return count;

    swift::Demangle::Demangler dem;
    swift::Demangle::NodePointer global =
        dem.demangleSymbol(m_type.GetMangledTypeName().GetStringRef());
    using Kind = Node::Kind;
    auto *dem_array_type = swift_demangle::ChildAtPath(
        global, {Kind::TypeMangling, Kind::Type, Kind::BuiltinFixedArray});
    if (!dem_array_type || dem_array_type->getNumChildren() != 2)
      return llvm::createStringError("Expected fixed array, but found: " +
                                     m_type.GetMangledTypeName().GetString());
    auto flavor = SwiftLanguageRuntime::GetManglingFlavor(
        m_type.GetMangledTypeName().GetStringRef());
    CompilerType type =
        ts.RemangleAsType(dem, dem_array_type->getChild(1), flavor);

    auto visit_element = [&](unsigned idx) -> llvm::Error {
      auto get_name = [&]() -> std::string {
        std::string child_name;
        llvm::raw_string_ostream(child_name) << idx;
        return child_name;
      };
      auto get_info = [&]() -> llvm::Expected<ChildInfo> {
        ChildInfo child;
        child.byte_size = el_ti->getSize();
        child.byte_offset = el_ti->getStride() * idx;
        // FIXME:
        // if (!ignore_array_bounds &&
        //     (int64_t)child_byte_offset > (int64_t)ati->getSize())
        //   return llvm::createStringError("array index out of bounds");

        child.bitfield_bit_size = 0;
        child.bitfield_bit_offset = 0;
        child.is_base_class = false;
        child.is_deref_of_parent = false;
        child.language_flags = 0;
        return child;
      };
      return visit_callback(type, 0, get_name, get_info);
    };
    for (unsigned i = 0; i < count; ++i)
      if (!visit_only || *visit_only == i)
        if (auto err = visit_element(i))
          return err;
    return success;
  }

  if (auto *bti = llvm::dyn_cast_or_null<swift::reflection::BorrowTypeInfo>(ti)) {
    if (count_only)
      return 1;
    
    CompilerType rep_type;
    const char *child_name;
    

    auto flavor = SwiftLanguageRuntime::GetManglingFlavor(
        m_type.GetMangledTypeName().GetStringRef());

    if (bti->usesValueRepresentation()) {
      swift::Demangle::Demangler dem;
      swift::Demangle::NodePointer global =
          dem.demangleSymbol(m_type.GetMangledTypeName().GetStringRef());
      using Kind = Node::Kind;
      auto *dem_target_type = swift_demangle::ChildAtPath(
          global, {Kind::TypeMangling, Kind::Type, Kind::BuiltinBorrow});
      if (!dem_target_type || dem_target_type->getNumChildren() != 1)
        return llvm::createStringError("Expected borrow, but found: " +
                                       m_type.GetMangledTypeName().GetString());
      rep_type =
          ts.RemangleAsType(dem, dem_target_type->getChild(0), flavor);
      child_name = "targetValue";
    } else {
      auto ts =
          m_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwiftTypeRef>();
      if (!ts)
        return llvm::createStringError("no type system");
      rep_type = ts->GetRawPointerType(flavor);
      child_name = "targetPointer";
    }

    auto get_name = [&]() -> std::string { return child_name; };
    auto get_info = [&]() -> llvm::Expected<ChildInfo> {
      ChildInfo child;
      child.byte_size = bti->getSize();
      child.byte_offset = 0;

      child.bitfield_bit_size = 0;
      child.bitfield_bit_offset = 0;
      child.is_base_class = false;
      child.is_deref_of_parent = false;
      child.language_flags = 0;
      return child;
    };

    if (!visit_only || *visit_only == 0) {
      if (auto err = visit_callback(rep_type, 0, get_name, get_info)) {
        return err;
      }
    }

    return success;
  }

  if (llvm::dyn_cast_or_null<swift::reflection::BuiltinTypeInfo>(ti)) {
    Flags type_flags(m_type.GetTypeInfo());
    // This might be an enum declared with @objc or @c. They cannot carry
    // a payload so have no children.
    if (type_flags.AnySet(eTypeIsEnumeration)) {
      if (count_only)
        return 0;
      return success;
    }

    // Clang enums have an artificial rawValue property. It could be handled
    // here, but TypeSystemSwiftTypeRef::GetChildAtIndex can also handle it
    // without a Process.
    if (!TypeSystemSwiftTypeRef::IsBuiltinType(m_type) &&
        !type_flags.AnySet(eTypeIsMetatype) && !m_type.IsFunctionType()) {
      LLDB_LOG(GetLog(LLDBLog::Types),
               "{0}: unrecognized builtin type info or this is a Clang type "
               "without DWARF debug info",
               m_type.GetMangledTypeName());
      return llvm::createStringError("missing debug info for Clang type \"" +
                                     m_type.GetDisplayTypeName().GetString() +
                                     "\"");
    }
    if (count_only)
      return 0;
    if (auto err = visit_callback(
            CompilerType(), 0, []() -> std::string { return ""; },
            []() -> llvm::Expected<ChildInfo> { return ChildInfo(); }))
      return err;
    return success;
  }
  LogUnimplementedTypeKind(__FUNCTION__, m_type);
  return llvm::createStringError("not implemented");
}

llvm::Expected<uint32_t>
SwiftLanguageRuntime::GetNumFields(CompilerType type,
                                   ExecutionContext *exe_ctx) {
  if (exe_ctx)
    return GetNumChildren(type, exe_ctx->GetBestExecutionContextScope(), false,
                          false);
  return llvm::createStringError("no execution context");
}

llvm::Expected<uint32_t> SwiftLanguageRuntime::GetNumChildren(
    CompilerType type, ExecutionContextScope *exe_scope,
    bool include_superclass, bool omit_empty_base_classes) {
  SwiftRuntimeTypeVisitor visitor(*this, type, exe_scope, !include_superclass,
                                  omit_empty_base_classes);
  return visitor.CountChildren();
}

llvm::Expected<std::string> SwiftLanguageRuntime::GetEnumCaseName(
    CompilerType type, const DataExtractor &data, ExecutionContext *exe_ctx) {
  using namespace swift::reflection;
  using namespace swift::remote;
  auto ti_or_err = GetSwiftRuntimeTypeInfo(type, exe_ctx->GetFramePtr());
  if (!ti_or_err)
    return ti_or_err.takeError();
  auto *ti = &*ti_or_err;

  // FIXME: Not reported as an error. There seems to be an odd
  // compiler optimization happening with single-case payload carrying
  // enums, which report their type as the inner type.
  if (ti->getKind() != TypeInfoKind::Enum)
    return "";

  auto *eti = llvm::cast<EnumTypeInfo>(ti);
  auto buffer_holder = PushLocalBuffer((int64_t)data.GetDataStart(), data.GetByteSize());
  RemoteAddress addr = RemoteAddress((uint64_t)data.GetDataStart(), swift::reflection::RemoteAddress::DefaultAddressSpace);
  int case_index;
  if (eti->projectEnumValue(*GetMemoryReader(), addr, &case_index))
    return eti->getCases()[case_index].Name;

  // TODO: uncomment this after fixing projection for every type:
  // rdar://138424904
  LogUnimplementedTypeKind(__FUNCTION__, type);
  return llvm::createStringError("unimplemented enum kind");
}

llvm::Expected<ValueObjectSP>
SwiftLanguageRuntime::ProjectEnum(ValueObject &valobj) {
  auto exe_ctx = valobj.GetExecutionContextRef().Lock(true);
  CompilerType enum_type = valobj.GetCompilerType();

  // The enum may live in either the per-module typesystem (e.g. a static
  // ValueObject, or an Embedded Swift type) or the scratch typesystem (a
  // hoisted dynamic value). Either one works here: everything below only
  // needs a TypeSystemSwiftTypeRef to build payload types and to reach the
  // descriptor finder.
  auto ts_sp = enum_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!ts_sp)
    return llvm::createStringError("not a Swift type");
  auto tr_ts_sp = ts_sp->GetTypeSystemSwiftTypeRef();
  if (!tr_ts_sp)
    return llvm::createStringError("no Swift typeref typesystem");
  auto &ts = *tr_ts_sp;

  auto ti_or_err = GetSwiftRuntimeTypeInfo(
      enum_type, exe_ctx.GetBestExecutionContextScope());
  if (!ti_or_err)
    return ti_or_err.takeError();
  auto *ti = &*ti_or_err;
  auto flavor =
      SwiftLanguageRuntime::GetManglingFlavor(enum_type.GetMangledTypeName());

  auto project_indirect_enum =
      [&](const swift::reflection::FieldInfo &field_info)
      -> llvm::Expected<ValueObjectSP> {
    // Get the pointer to the box.
    lldb::addr_t pointer = ::MaskMaybeBridgedPointer(
        GetProcess(), valobj.GetPointerValue().address);

    // Skip heap object header to get to payload.
    unsigned pointer_size = GetProcess().GetAddressByteSize();
    uint64_t heap_header_size = 2 * pointer_size;
    lldb::addr_t payload_addr = pointer + heap_header_size;

    // Get payload type from the preserved indirect payload TypeRef.
    const swift::reflection::TypeRef *payload_tr = field_info.IndirectPayloadTR;
    if (!payload_tr)
      return llvm::createStringError("no payload type for indirect case");

    CompilerType payload_type = GetTypeFromTypeRef(ts, payload_tr, flavor);
    if (!payload_type)
      return llvm::createStringError("could not get payload type");

    return ValueObjectMemory::Create(exe_ctx.GetBestExecutionContextScope(),
                                     "$indirect." + field_info.Name,
                                     Address(payload_addr), payload_type, &valobj);
  };

  // Type infos of single case enums simply are the payload's type's type info,
  // in the case of an indirect enum this is just Builtin.NativeObject, so we
  // still have to read metadata to figure out the real type.
  // TODO: this won't work for embedded swift, perhaps we can change
  // TypeLowering.cpp to store the payload type in this case as well.
  auto project_single_case_indirect_enum =
      [&]() -> llvm::Expected<ValueObjectSP> {
    lldb::addr_t pointer = ::MaskMaybeBridgedPointer(
        GetProcess(), valobj.GetPointerValue().address);

    ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
    // The indirect enum field should point to a closure context.
    LLDBTypeInfoProvider tip(*this, ts, flavor);
    auto ti_or_err = reflection_ctx->GetTypeInfoFromInstance(
        pointer, &tip, ts.GetDescriptorFinder());
    if (!ti_or_err)
      return ti_or_err.takeError();

    CompilerType payload_type;
    lldb::addr_t payload = pointer;
    auto *ti = &*ti_or_err;
    if (auto *rti = llvm::dyn_cast<swift::reflection::RecordTypeInfo>(ti)) {
      switch (rti->getRecordKind()) {
      case swift::reflection::RecordKind::ClosureContext: {
        if (!rti->getFields().size())
          return llvm::createStringError("closure context has no fields");
        auto &field = rti->getFields()[0];
        auto *type_ref = field.TR;
        payload += field.Offset;
        payload_type = GetTypeFromTypeRef(ts, type_ref, flavor);
        break;
      }
      case swift::reflection::RecordKind::Tuple: {
        std::vector<TypeSystemSwift::TupleElement> elts;
        for (auto &field : rti->getFields())
          elts.emplace_back(ConstString(),
                            GetTypeFromTypeRef(ts, field.TR, flavor));
        payload_type = ts.CreateTupleType(elts, flavor);
        break;
      }
      default:
        return llvm::createStringError(
            "unexpected kind of indirect record enum");
      }
    } else {
      payload_type = ts.GetBuiltinRawPointerType(flavor);
    }
    
    return ValueObjectMemory::Create(exe_ctx.GetBestExecutionContextScope(),
                                     "$indirect.$single_case", Address(payload),
                                     payload_type, &valobj);
  };

  // Is this single-case indirect enum? These get lowered into their payload
  // type.
  if (ti->getKind() != swift::reflection::TypeInfoKind::Enum)
    return project_single_case_indirect_enum();

  // Prepare to project the enum to get the active case.
  MemoryReaderLocalBufferHolder holder;
  // Storage for the Scalar case below.
  uint64_t scalar_storage = 0;
  auto [addr, address_type] =
      valobj.GetAddressOf(/*scalar_is_load_address=*/false);
  if (addr == LLDB_INVALID_ADDRESS || addr == 0) {
    Value &value = valobj.GetValue();
    switch (value.GetValueType()) {
    default:
      return llvm::createStringError("unexpected address space");
    case Value::ValueType::HostAddress: {
      addr = value.GetScalar().ULongLong(LLDB_INVALID_ADDRESS);
      if (addr == LLDB_INVALID_ADDRESS)
        return llvm::createStringError("could not get address");
      auto size = valobj.GetByteSize();
      if (!size)
        return size.takeError();
      holder = PushLocalBuffer(addr, *size);
      break;
    }
    case Value::ValueType::Scalar: {
      scalar_storage = value.GetScalar().ULongLong(LLDB_INVALID_ADDRESS);
      addr = (uint64_t)&scalar_storage;
      holder = PushLocalBuffer(addr, sizeof(scalar_storage));
      break;
    }
    }
  }

  auto remote_addr = swift::reflection::RemoteAddress(addr, 0);
  int case_index;
  auto *eti = llvm::cast<swift::reflection::EnumTypeInfo>(ti);
  if (!eti->projectEnumValue(*GetMemoryReader(), remote_addr, &case_index))
    return llvm::createStringError("could not project enum case");
  const swift::reflection::FieldInfo &field_info = eti->getCases()[case_index];

  // Is there a payload?
  if (!field_info.TR)
    return ValueObjectSP();

  bool is_indirect_enum = field_info.IndirectPayloadTR != nullptr;
  if (is_indirect_enum)
    return project_indirect_enum(field_info);

  CompilerType projected_type = GetTypeFromTypeRef(ts, field_info.TR, flavor);
  if (field_info.Offset != 0) {
    assert(false);
    return llvm::createStringError("enum with unexpected offset");
  }
  ValueObjectSP projected_sp = valobj.GetSyntheticChildAtOffset(
      0, projected_type, /*can_create=*/true, ConstString(field_info.Name));
  // Children inherit this flag, and it makes GetExpressionPath() emit a raw
  // address instead of a path.
  if (projected_sp)
    projected_sp->SetSyntheticChildrenGenerated(false);
  return projected_sp;
}

std::pair<SwiftLanguageRuntime::LookupResult, std::optional<size_t>>
SwiftLanguageRuntime::GetIndexOfChildMemberWithName(
    CompilerType type, llvm::StringRef name, ExecutionContext *exe_ctx,
    bool omit_empty_base_classes, std::vector<uint32_t> &child_indexes) {
  SwiftRuntimeTypeVisitor visitor(*this, type, exe_ctx, false,
                                  omit_empty_base_classes, true);
  bool found = false;
  unsigned i = 0, last_depth = 0;
  llvm::Error error = visitor.VisitAllChildren(
      [&](CompilerType type, unsigned depth, auto get_child_name,
          auto get_child_info) -> llvm::Error {
        if (depth != last_depth) {
          i = 0;
          last_depth = depth;
        }
        if (found)
          return llvm::Error::success();
        auto info_or_err = get_child_info();
        if (!info_or_err)
          return info_or_err.takeError();
        // All enum children are index 0.
        if (info_or_err->is_enum || name == get_child_name()) {
          // The only access paths supported are into base classes,
          // which are always at index 0.
          for (unsigned j = 0; j < depth; ++j)
            child_indexes.push_back(0);
          child_indexes.push_back(i);
          found = true;
        }
        ++i;
        return llvm::Error::success();
      });
  if (error) {
    llvm::consumeError(std::move(error));
    return {SwiftLanguageRuntime::eError, {}};
  }

  if (!found) {
    // The visitor only sees the direct children of a C++ record. Members
    // inherited from its base classes need Clang's own name lookup.
    auto ts_or_err =
        GetReflectionTypeSystem(type, exe_ctx ? *exe_ctx : ExecutionContext());
    if (!ts_or_err) {
      LLDB_LOG_ERROR(GetLog(LLDBLog::Types), ts_or_err.takeError(),
                     "no type system to look up {1} in Clang: {0}", name);
      return {SwiftLanguageRuntime::eNotFound, {}};
    }
    CompilerType clang_type = GetOriginalClangType(type, *ts_or_err->get());
    const uint32_t record_class =
        eTypeClassClass | eTypeClassStruct | eTypeClassUnion;
    if (clang_type && (clang_type.GetTypeClass() & record_class) &&
        clang_type.GetIndexOfChildMemberWithName(
            name, exe_ctx, omit_empty_base_classes, child_indexes))
      return {SwiftLanguageRuntime::eFound, child_indexes.size()};
    return {SwiftLanguageRuntime::eNotFound, {}};
  }
  return {SwiftLanguageRuntime::eFound, child_indexes.size()};
}

llvm::Expected<ChildTypeInfo> SwiftLanguageRuntime::GetChildAtIndex(
    CompilerType type, size_t idx, bool transparent_pointers,
    bool omit_empty_base_classes, bool ignore_array_bounds,
    ValueObject *valobj) {
  ChildTypeInfo child;
  bool found = false;
  SwiftRuntimeTypeVisitor visitor(*this, type, valobj, omit_empty_base_classes);
  llvm::Error error = visitor.VisitChildAtIndex(
      idx,
      [&](CompilerType type, unsigned depth, auto get_child_name,
          auto get_child_info) -> llvm::Error {
        auto info_or_err = get_child_info();
        if (!info_or_err)
          return info_or_err.takeError();
        const SwiftRuntimeTypeVisitor::ChildInfo &info = *info_or_err;
        found = true;
        child.type = type;
        child.name = get_child_name();
        child.byte_size = info.byte_size;
        child.byte_offset = info.byte_offset;
        child.bitfield_bit_size = info.bitfield_bit_size;
        child.bitfield_bit_offset = info.bitfield_bit_offset;
        child.is_base_class = info.is_base_class;
        child.is_deref_of_parent = info.is_deref_of_parent;
        child.language_flags = info.language_flags;
        return llvm::Error::success();
      });
  if (error)
    return error;
  if (!found)
    return llvm::createStringError("index out of bounds");
  return child;
}

CompilerType SwiftLanguageRuntime::GetBaseClass(CompilerType class_ty) {
  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return {};
  auto ts_sp = class_ty.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!ts_sp)
    return {};
  auto tr_ts = ts_sp->GetTypeSystemSwiftTypeRef();
  if (!tr_ts)
    return {};
  auto flavor =
      SwiftLanguageRuntime::GetManglingFlavor(class_ty.GetMangledTypeName());
  auto type_ref_or_err =
      reflection_ctx->GetTypeRef(class_ty.GetMangledTypeName().GetStringRef());
  if (!type_ref_or_err) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Expressions | LLDBLog::Types),
                   type_ref_or_err.takeError(), "{0}");
    return {};
  }
  auto *super_tr = reflection_ctx->LookupSuperclass(
      *type_ref_or_err, flavor, tr_ts->GetDescriptorFinder());
  return GetTypeFromTypeRef(*tr_ts, super_tr, flavor);
}

bool SwiftLanguageRuntime::ForEachSuperClassType(
    ValueObject &instance, std::function<bool(SuperClassType)> fn) {
  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return false;
  CompilerType instance_type = instance.GetCompilerType();
  auto ts_sp = instance_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!ts_sp)
    return false;
  auto tr_ts = ts_sp->GetTypeSystemSwiftTypeRef();
  if (!tr_ts)
    return false;
  auto &ts = *tr_ts;

  ExecutionContext exe_ctx(instance.GetExecutionContextRef());
  auto flavor = GetManglingFlavor(instance_type.GetMangledTypeName());
  LLDBTypeInfoProvider tip(*this, ts, flavor);
  lldb::addr_t pointer = instance.GetPointerValue().address;
  return reflection_ctx->ForEachSuperClassType(&tip, ts.GetDescriptorFinder(),
                                               pointer, fn);
}

bool SwiftLanguageRuntime::IsSelf(Variable &variable) {
  // A variable is self if its name if "self", and it's either a
  // function argument or a local variable and it's scope is a
  // constructor. These checks are sorted from cheap to expensive.
  if (variable.GetUnqualifiedName().GetStringRef() != "self")
    return false;

  if (variable.GetScope() == lldb::eValueTypeVariableArgument)
    return true;

  if (variable.GetScope() != lldb::eValueTypeVariableLocal)
    return false;

  SymbolContextScope *sym_ctx_scope = variable.GetSymbolContextScope();
  if (!sym_ctx_scope)
    return false;
  Function *function = sym_ctx_scope->CalculateSymbolContextFunction();
  if (!function)
    return false;
  StringRef func_name = function->GetMangled().GetMangledName().GetStringRef();
  Context ctx;
  auto *node_ptr = SwiftLanguageRuntime::DemangleSymbolAsNode(func_name, ctx);
  if (!node_ptr)
    return false;
  if (node_ptr->getKind() != swift::Demangle::Node::Kind::Global)
    return false;
  if (node_ptr->getNumChildren() != 1)
    return false;
  node_ptr = node_ptr->getFirstChild();
  return node_ptr->getKind() == swift::Demangle::Node::Kind::Constructor ||
         node_ptr->getKind() == swift::Demangle::Node::Kind::Allocator ||
         node_ptr->getKind() == swift::Demangle::Node::Kind::ExplicitClosure;
}

static swift::Demangle::NodePointer
CreatePackType(swift::Demangle::Demangler &dem, TypeSystemSwiftTypeRef &ts,
               llvm::ArrayRef<TypeSystemSwift::TupleElement> elements) {
  auto *pack = dem.createNode(Node::Kind::Pack);
  for (const auto &element : elements) {
    auto *type = dem.createNode(Node::Kind::Type);
    auto *element_type = swift_demangle::GetDemangledType(
        dem, element.element_type.GetMangledTypeName().GetStringRef());
    if (!element_type)
      return {};
    type->addChild(element_type, dem);
    pack->addChild(type, dem);
  }
  return pack;
}

llvm::Expected<CompilerType>
SwiftLanguageRuntime::BindGenericPackType(StackFrame &frame,
                                          CompilerType pack_type, bool *is_indirect) {
  // This mode is used only by GetDynamicTypeAndAddress_Pack(). It would be
  // cleaner if we could get rid of it.
  bool rewrite_indirect_packs = (is_indirect != nullptr);
  swift::Demangle::Demangler dem;
  Target &target = GetProcess().GetTarget();
  size_t ptr_size = GetProcess().GetAddressByteSize();
  ConstString func_name = frame.GetSymbolContext(eSymbolContextFunction)
                              .GetFunctionName(Mangled::ePreferMangled);
  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");

  // Extract the generic signature from the function symbol.
  auto ts =
      pack_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwiftTypeRef>();
  if (!ts)
    return llvm::createStringError("no type system");
  auto signature =
      SwiftLanguageRuntime::GetGenericSignature(func_name.GetStringRef(), *ts);
  if (!signature)
    return llvm::createStringError(
        "cannot decode pack_expansion type: failed to decode generic signature "
        "from function name");

  auto expand_pack_type = [&](ConstString mangled_pack_type,
                              bool rewrite_indirect,
                              swift::Mangle::ManglingFlavor flavor)
      -> llvm::Expected<swift::Demangle::NodePointer> {
    // Find pack_type in the pack_expansions.
    //
    // Try comparing the full mangled pattern string first. It's fast
    // and can also match when the pack expansion has been substituted
    // to a concrete pattern with no remaining generic parameter to
    // derive a shape from.
    unsigned pack_count_index = 0;
    SwiftLanguageRuntime::GenericSignature::PackExpansion *pack_expansion =
        nullptr;
    for (auto [idx, pe] : llvm::enumerate(signature->pack_expansions)) {
      if (pe.mangled_type == mangled_pack_type) {
        pack_expansion = &pe;
        pack_count_index = idx;
        break;
      }
    }
    // Now match by shape. The pattern of a pack expansion in the
    // variable's type can differ from its pattern in the function
    // signature (for example, the function takes `repeat (each
    // T).Type` while the variable uses `Pack{repeat each T}`).
    swift::Demangle::NodePointer dem_pack_type =
        dem.demangleSymbol(mangled_pack_type.GetStringRef());
    if (!dem_pack_type)
      return llvm::createStringError(
          "cannot decode pack_expansion type: failed to demangle \"%s\"",
          mangled_pack_type.GetCString());
    if (!pack_expansion) {
      std::optional<std::pair<unsigned, unsigned>> shape;

      // Descend to the first pack expansion and read its shape from the
      // generic parameters in its pattern (the last child).
      auto find_shape = [&](swift::Demangle::NodePointer n) {
        if (shape)
          return false;
        if (n->getKind() != swift::Demangle::Node::Kind::PackExpansion)
          return true;
        if (n->getNumChildren() != 2)
          return false;
        ForEachGenericParameter(n->getLastChild(),
                                [&](unsigned depth, unsigned index) {
                                  if (!shape)
                                    shape = {depth, index};
                                });
        return false;
      };

      llvm::cantFail(
          TypeSystemSwiftTypeRef::PreOrderTraversal(dem_pack_type, find_shape));
      if (shape) {
        auto [shape_depth, shape_index] = *shape;
        for (auto [idx, pe] : llvm::enumerate(signature->pack_expansions)) {
          assert(pe.shape < signature->generic_params.size() &&
                 "pack expansion shape index out of range");
          const auto &shape_param = signature->generic_params[pe.shape];
          if (shape_param.depth == shape_depth &&
              shape_param.index == shape_index) {
            pack_expansion = &pe;
            pack_count_index = idx;
            break;
          }
          // Honor same-shape requirements: a pack expansion whose shape
          // parameter shares its same_shape group with the requested
          // (depth, index) describes the same count and type-pack metadata.
          for (unsigned p : shape_param.same_shape.set_bits()) {
            assert(p < signature->generic_params.size() &&
                   "same_shape bit out of range");
            const auto &sib = signature->generic_params[p];
            if (sib.depth == shape_depth && sib.index == shape_index) {
              pack_expansion = &pe;
              pack_count_index = idx;
              break;
            }
          }
          if (pack_expansion)
            break;
        }
      }
    }
    if (!pack_expansion)
      return llvm::createStringError(
          "cannot decode pack_expansion type: failed to find a matching type "
          "in the function signature");

    // Extract the count.
    llvm::SmallString<16> buf;
    llvm::raw_svector_ostream os(buf);
    os << "$pack_count_" << signature->GetCountForValuePack(pack_count_index);
    StringRef count_var = os.str();
    std::optional<lldb::addr_t> count =
        GetTypeMetadataForTypeNameAndFrame(count_var, frame);
    if (!count)
      return llvm::createStringError(
          "cannot decode pack_expansion type: failed to find count argument "
          "\"%s\" in frame",
          count_var.str().c_str());

    // Extract the metadata for the type packs in this value pack.
    llvm::SmallDenseMap<std::pair<unsigned, unsigned>, lldb::addr_t> type_packs;
    auto shape = signature->generic_params[pack_expansion->shape];
    // Filter out all type packs in this value pack.
    bool error = false;
    ForEachGenericParameter(dem_pack_type, [&](unsigned depth, unsigned index) {
      if (type_packs.count({depth, index}))
        return;
      for (auto p : shape.same_shape.set_bits()) {
        // If a generic parameter that shows up in the
        // pack_expansion has the same shape as the pack expansion
        // it's a type pack.
        auto &generic_param = signature->generic_params[p];
        if (generic_param.depth == depth && generic_param.index == index) {
          llvm::SmallString<16> buf;
          llvm::raw_svector_ostream os(buf);
          os << u8"$\u03C4_" << depth << '_' << index;
          StringRef mds_var = os.str();
          std::optional<lldb::addr_t> mds_ptr =
              GetTypeMetadataForTypeNameAndFrame(mds_var, frame);
          if (!mds_ptr) {
            LLDB_LOG(GetLog(LLDBLog::Types),
                     "cannot decode pack_expansion type: failed to find "
                     "metadata "
                     "for \"{0}\" in frame",
                     mds_var.str());
            error = true;
            return;
          }
          type_packs.insert({{depth, index}, *mds_ptr});
        }
      }
    });
    if (error)
      return llvm::createStringError("cannot decode pack_expansion type");

    // Walk the type packs.
    std::vector<TypeSystemSwift::TupleElement> elements;
    for (unsigned j = 0; j < *count; ++j) {

      // Build the list of type substitutions.
      swift::reflection::GenericArgumentMap substitutions;
      for (auto it : type_packs) {
        unsigned depth = it.first.first;
        unsigned index = it.first.second;
        lldb::addr_t md_ptr = it.second + j * ptr_size;

        // Read the type metadata pointer.
        Status status;
        lldb::addr_t md = LLDB_INVALID_ADDRESS;
        target.ReadMemory(Address(md_ptr), &md, ptr_size, status, true);
        if (!status.Success())
          return llvm::createStringError(
                    "cannot decode pack_expansion type: failed to read type "
                    "pack for type %d/%d of type pack with shape %d %d",
                    j, (unsigned)*count, depth, index);

        auto type_ref_or_err =
            reflection_ctx->ReadTypeFromMetadata(md, ts->GetDescriptorFinder());
        if (!type_ref_or_err)
          return llvm::joinErrors(
              llvm::createStringError(
                  "cannot decode pack_expansion type: failed to decode type "
                  "metadata for type %d/%d of type pack with shape %d %d",
                  j, (unsigned)*count, depth, index),
              type_ref_or_err.takeError());
        substitutions.insert({{depth, index}, &*type_ref_or_err});
      }
      if (substitutions.empty())
        return llvm::createStringError("found no substitutions");

      // Replace all pack expansions with a singular type. Otherwise the
      // reflection context won't accept them.
      NodePointer pack_element = TypeSystemSwiftTypeRef::Transform(
          dem, dem_pack_type, [](NodePointer node) {
            if (node->getKind() != Node::Kind::PackExpansion)
              return node;
            assert(node->getNumChildren() == 2);
            if (node->getNumChildren() != 2)
              return node;
            return node->getChild(0);
          });

      // Build a TypeRef from the demangle tree.
      auto type_ref_or_err =
          reflection_ctx->GetTypeRef(dem, pack_element, flavor);
      if (!type_ref_or_err)
        return type_ref_or_err.takeError();
      auto &type_ref = *type_ref_or_err;

      // Apply the substitutions.
      auto bound_typeref_or_err = reflection_ctx->ApplySubstitutions(
          type_ref, substitutions, flavor, ts->GetDescriptorFinder());
      if (!bound_typeref_or_err)
        return bound_typeref_or_err.takeError();
      swift::Demangle::NodePointer node = bound_typeref_or_err->getDemangling(dem);
      CompilerType type = ts->RemangleAsType(dem, node, flavor);

      // Add the substituted type to the tuple.
      elements.push_back({{}, type});
    }

    // TODO: Could we get rid of this code path?
    if (rewrite_indirect) {
      // Create a tuple type with all the concrete types in the pack.
      CompilerType tuple = ts->CreateTupleType(elements, flavor);
      // TODO: Remove unnecessary mangling roundtrip.
      // Wrap the type inside a SILPackType to mark it for GetChildAtIndex.
      CompilerType sil_pack_type = ts->CreateSILPackType(tuple, rewrite_indirect);
      swift::Demangle::NodePointer global =
          dem.demangleSymbol(sil_pack_type.GetMangledTypeName().GetStringRef());
      using Kind = Node::Kind;
      auto *dem_sil_pack_type =
          swift_demangle::ChildAtPath(global, {Kind::TypeMangling, Kind::Type});
      return dem_sil_pack_type;
    }
    return CreatePackType(dem, *ts, elements);
  };

  swift::Demangle::Context dem_ctx;
  auto node = dem_ctx.demangleSymbolAsNode(
      pack_type.GetMangledTypeName().GetStringRef());

  bool indirect = false;
  auto flavor =
      SwiftLanguageRuntime::GetManglingFlavor(pack_type.GetMangledTypeName());

  // Expand all the pack types that appear in the incoming type,
  // either at the root level or as arguments of bound generic types.
  auto transformed = TypeSystemSwiftTypeRef::TryTransform(
      dem, node,
      [&](swift::Demangle::NodePointer node)
          -> llvm::Expected<swift::Demangle::NodePointer> {
        if (node->getKind() == swift::Demangle::Node::Kind::SILPackIndirect)
          indirect = true;
        if (node->getKind() != swift::Demangle::Node::Kind::SILPackIndirect &&
            node->getKind() != swift::Demangle::Node::Kind::SILPackDirect &&
            node->getKind() != swift::Demangle::Node::Kind::Pack)
          return node;

        if (node->getNumChildren() != 1)
          return node;
        node = node->getChild(0);
        CompilerType pack_type = ts->RemangleAsType(dem, node, flavor);
        ConstString mangled_pack_type = pack_type.GetMangledTypeName();
        LLDB_LOG(GetLog(LLDBLog::Types), "decoded pack_expansion type: {0}",
                 mangled_pack_type);
        return expand_pack_type(mangled_pack_type,
                                rewrite_indirect_packs && indirect, flavor);
      });

  if (!transformed)
    return transformed.takeError();

  if (is_indirect)
    *is_indirect = indirect;

  return ts->RemangleAsType(dem, *transformed, flavor);
}

bool SwiftLanguageRuntime::GetDynamicTypeAndAddress_Pack(
    ValueObject &in_value, CompilerType pack_type,
    lldb::DynamicValueType use_dynamic, TypeAndOrName &pack_type_or_name,
    Address &address, Value::ValueType &value_type) {
  Log *log(GetLog(LLDBLog::Types));
  // Return a tuple type, with one element per pack element and its
  // type has all DependentGenericParamType that appear in type packs
  // substituted.

  StackFrameSP frame = in_value.GetExecutionContextRef().GetFrameSP();
  if (!frame)
    return false;

  // This type has already been resolved?
  auto ts =
      pack_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwiftTypeRef>();
  if (!ts)
    return false;
  if (auto info = ts->IsSILPackType(pack_type))
    if (info->expanded)
      return false;

  bool indirect = false;
  llvm::Expected<CompilerType> expanded_type =
      BindGenericPackType(*frame, pack_type, &indirect);
  if (!expanded_type) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Types), expanded_type.takeError(), "{0}");
    return false;
  }
  pack_type_or_name.SetCompilerType(*expanded_type);

  auto [addr, address_type] = in_value.GetAddressOf(true);
  value_type = Value::GetValueTypeFromAddressType(address_type);
  if (indirect) {
    llvm::Expected<lldb::addr_t> deref_addr =
        GetProcess().ReadPointerFromMemory(addr);
    if (!deref_addr) {
      LLDB_LOG_ERROR(log, deref_addr.takeError(),
                     "failed to dereference indirect pack: {1}: {0}",
                     expanded_type->GetMangledTypeName());
      return false;
    }
    addr = *deref_addr;
  }
  address.SetRawAddress(addr);
  return true;
}

/// Returns the TypeSystemSwiftTypeRef \p type belongs to.
static llvm::Expected<TypeSystemSwiftTypeRefSP>
GetTypeSystemSwiftTypeRef(CompilerType type) {
  auto tss = type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!tss)
    return llvm::createStringError("not a Swift type");
  TypeSystemSwiftTypeRefSP ts = tss->GetTypeSystemSwiftTypeRef();
  if (!ts)
    return llvm::createStringError("no Swift typeref typesystem");
  return ts;
}

llvm::Expected<std::pair<CompilerType, bool>>
SwiftLanguageRuntime::GetTypeFromMetadataSymbolEmbedded(
    llvm::StringRef symbol_name, TypeSystemSwiftTypeRef &ts) {
  // The symbol name will be something like "type metadata for Class", extract
  // "Class" from that name.
  auto [type, is_full_metadata] = ts.GetTypeFromTypeMetadataNode(symbol_name);
  if (!type)
    return llvm::createStringError("no type for metadata symbol " +
                                   symbol_name);
  return std::make_pair(type, is_full_metadata);
}

llvm::Expected<CompilerType>
SwiftLanguageRuntime::GetTypeFromMetadataAddressEmbedded(
    lldb::addr_t metadata_addr, TypeSystemSwiftTypeRef &ts) {
  // A heap object's metadata pointer is signed on arm64e.
  metadata_addr = GetProcess().FixDataAddress(metadata_addr);
  // Embedded Swift emits no metadata records, but it does emit a symbol for
  // every type's metadata, so the type can be recovered from the symbol name.
  Address address;
  address.SetLoadAddress(metadata_addr, &GetProcess().GetTarget());
  Symbol *symbol = address.CalculateSymbolContextSymbol();
  if (!symbol)
    return llvm::createStringError(
        llvm::formatv("no symbol for metadata at {0:x}", metadata_addr).str());
  Mangled mangled = symbol->GetMangled();
  if (!mangled)
    return llvm::createStringError(
        llvm::formatv("symbol for metadata at {0:x} is not mangled",
                      metadata_addr)
            .str());

  auto type_or_err = GetTypeFromMetadataSymbolEmbedded(
      mangled.GetMangledName().GetStringRef(), ts);
  if (!type_or_err)
    return type_or_err.takeError();
  auto [type, is_full_metadata] = *type_or_err;

  // Sanity check that the symbol's start address matches what we expect. This
  // depends on whether the symbol is full type metadata (one pointer sized
  // offset) or regular type metadata.
  lldb::addr_t symbol_addr = symbol->GetLoadAddress(&GetProcess().GetTarget());
  uint64_t expected_offset =
      is_full_metadata ? GetProcess().GetAddressByteSize() : 0;
  if (symbol_addr == LLDB_INVALID_ADDRESS ||
      metadata_addr - symbol_addr != expected_offset)
    return llvm::createStringError(
        llvm::formatv("metadata at {0:x} is {1} bytes into {2}, not its "
                      "address point",
                      metadata_addr, metadata_addr - symbol_addr,
                      mangled.GetMangledName())
            .str());
  return type;
}

llvm::Expected<const swift::reflection::TypeRef &>
SwiftLanguageRuntime::GetTypeRefFromMetadataAddress(
    lldb::addr_t metadata_addr, TypeSystemSwiftTypeRef &ts,
    swift::Mangle::ManglingFlavor flavor) {
  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");

  if (flavor != swift::Mangle::ManglingFlavor::Embedded)
    return reflection_ctx->ReadTypeFromMetadata(metadata_addr,
                                                ts.GetDescriptorFinder());

  // Embedded swift path.
  llvm::Expected<CompilerType> type_or_err =
      GetTypeFromMetadataAddressEmbedded(metadata_addr, ts);
  if (!type_or_err)
    return type_or_err.takeError();
  return reflection_ctx->GetTypeRef(
      type_or_err->GetMangledTypeName().GetStringRef());
}

llvm::Expected<lldb::addr_t>
SwiftLanguageRuntime::UnwrapClassReferenceIfNeeded(CompilerType type,
                                                   lldb::addr_t addr) {
  // Only a class is stored as a reference; any other type is already the value.
  if (!Flags(type.GetTypeInfo()).AllSet(eTypeIsClass))
    return addr;
  auto reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");
  std::optional<swift::remote::RemoteAbsolutePointer> instance =
      reflection_ctx->ReadPointer(addr);
  if (!instance)
    return llvm::createStringError(
        llvm::formatv("could not read the class reference stored at {0:x}",
                      addr)
            .str());
  return instance->getResolvedAddress().getRawAddress();
}

llvm::Expected<CompilerType>
SwiftLanguageRuntime::GetTypeFromMetadataPointerEmbedded(
    lldb::addr_t metadata_ptr_addr, TypeSystemSwiftTypeRef &ts) {
  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");

  std::optional<swift::remote::RemoteAbsolutePointer> pointer =
      reflection_ctx->ReadPointer(metadata_ptr_addr);
  if (!pointer)
    return llvm::createStringError(
        llvm::formatv("could not read the metadata pointer at {0:x}",
                      metadata_ptr_addr)
            .str());

  // A RemoteAbsolutePointer can contain a symbol or an address. If we have the
  // symbol, we can extract the dynamic type from the symbol's mangled name.
  if (!pointer->getSymbol().empty() && !pointer->getOffset()) {
    auto type_or_err =
        GetTypeFromMetadataSymbolEmbedded(pointer->getSymbol(), ts);
    if (!type_or_err)
      return type_or_err.takeError();
    return type_or_err->first;
  }
  // Otherwise, we need to look up which symbol matches the address.
  return GetTypeFromMetadataAddressEmbedded(
      pointer->getResolvedAddress().getRawAddress(), ts);
}

llvm::Expected<std::pair<CompilerType, uint64_t>> SwiftLanguageRuntime::
    GetDynamicTypeAndAddress_ExistentialClassReferenceEmbedded(
        lldb::addr_t existential_address, CompilerType existential_type) {
  auto reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");
  auto ts_or_err = GetTypeSystemSwiftTypeRef(existential_type);
  if (!ts_or_err)
    return ts_or_err.takeError();

  auto maybe_addr_or_symbol = reflection_ctx->ReadPointer(existential_address);
  if (!maybe_addr_or_symbol)
    return llvm::createStringError(
        llvm::formatv("could not read the class reference stored at {0:x}",
                      existential_address)
            .str());

  uint64_t address = 0;
  if (maybe_addr_or_symbol->getSymbol().empty() &&
      maybe_addr_or_symbol->getOffset() == 0) {
    address = maybe_addr_or_symbol->getResolvedAddress().getRawAddress();
  } else {
    SymbolContextList sc_list;
    auto &module_list = GetProcess().GetTarget().GetImages();
    module_list.FindSymbolsWithNameAndType(
        ConstString(maybe_addr_or_symbol->getSymbol()), eSymbolTypeAny,
        sc_list);
    if (sc_list.GetSize() != 1)
      return llvm::createStringError("no unique symbol named " +
                                     maybe_addr_or_symbol->getSymbol());

    SymbolContext sc = sc_list[0];
    Symbol *symbol = sc.symbol;
    address = symbol->GetLoadAddress(&GetProcess().GetTarget());
  }

  auto dynamic_type_or_err =
      GetTypeFromMetadataPointerEmbedded(address, **ts_or_err);
  if (!dynamic_type_or_err)
    return dynamic_type_or_err.takeError();
  CompilerType dynamic_type = *dynamic_type_or_err;

  // For a class-constrained existential this word is the instance reference, so
  // resolving it to anything else means there's something wrong.
  if (!Flags(dynamic_type.GetTypeInfo()).AllSet(eTypeIsClass))
    return llvm::createStringError(
        "class-constrained existential resolved to non-class type " +
        dynamic_type.GetMangledTypeName().GetStringRef());

  return std::make_pair(
      dynamic_type, maybe_addr_or_symbol->getResolvedAddress().getRawAddress());
}

llvm::Expected<std::pair<CompilerType, uint64_t>>
SwiftLanguageRuntime::GetDynamicTypeAndAddress_ExistentialContainerEmbedded(
    lldb::addr_t existential_address, CompilerType existential_type) {
  auto reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");
  auto ts_or_err = GetTypeSystemSwiftTypeRef(existential_type);
  if (!ts_or_err)
    return ts_or_err.takeError();

  auto existential_container =
      reflection_ctx->ReadMetadataAndValueOpaqueExistential(
          existential_address, swift::Mangle::ManglingFlavor::Embedded);
  if (!existential_container)
    return llvm::createStringError(
        llvm::formatv("could not read the existential container at {0:x}",
                      existential_address)
            .str());

  lldb::addr_t metadata_addr =
      existential_container->MetadataAddress.getRawAddress();
  auto dynamic_address = existential_container->PayloadAddress.getRawAddress();
  if (dynamic_address == 0)
    return llvm::createStringError("existential container has no payload");

  auto dynamic_type_or_err =
      GetTypeFromMetadataAddressEmbedded(metadata_addr, **ts_or_err);
  if (!dynamic_type_or_err)
    return dynamic_type_or_err.takeError();
  CompilerType dynamic_type = *dynamic_type_or_err;

  auto instance_addr_or_err =
      UnwrapClassReferenceIfNeeded(dynamic_type, dynamic_address);
  if (!instance_addr_or_err)
    return instance_addr_or_err.takeError();

  return std::make_pair(dynamic_type, *instance_addr_or_err);
}

llvm::Expected<std::pair<CompilerType, uint64_t>>
SwiftLanguageRuntime::GetDynamicTypeAndAddress_ErrorExistentialEmbedded(
    lldb::addr_t existential_address, CompilerType existential_type,
    ExecutionContextScope *exe_scope) {
  auto reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");
  auto ts_or_err = GetTypeSystemSwiftTypeRef(existential_type);
  if (!ts_or_err)
    return ts_or_err.takeError();

  // An error existential is a pointer to a heap box laid out as [HeapObject,
  // payload metadata, Error witness table, payload]. This matches
  // swift_allocError in the embedded runtime (EmbeddedRuntime.swift).
  auto box = reflection_ctx->ReadPointer(existential_address);
  if (!box)
    return llvm::createStringError(
        llvm::formatv("could not read the error box pointer at {0:x}",
                      existential_address)
            .str());
  lldb::addr_t box_addr = box->getResolvedAddress().getRawAddress();
  if (box_addr == 0 || box_addr == LLDB_INVALID_ADDRESS)
    return llvm::createStringError("error existential has no box");

  uint32_t ptr_size = GetProcess().GetAddressByteSize();

  // The payload's metadata follows the object header.
  auto dynamic_type_or_err =
      GetTypeFromMetadataPointerEmbedded(box_addr + 2 * ptr_size, **ts_or_err);
  if (!dynamic_type_or_err)
    return dynamic_type_or_err.takeError();
  CompilerType dynamic_type = *dynamic_type_or_err;

  // The payload follows the metadata and the witness table, rounded up to its
  // own alignment.
  unsigned alignment = 1;
  if (auto ti_or_err = GetSwiftRuntimeTypeInfo(dynamic_type, exe_scope)) {
    if (unsigned payload_alignment = ti_or_err->getAlignment())
      alignment = payload_alignment;
  } else {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Types), ti_or_err.takeError(),
                   "no type info for error existential payload: {0}");
  }
  lldb::addr_t payload_addr = llvm::alignTo(box_addr + 4 * ptr_size, alignment);

  auto instance_addr_or_err =
      UnwrapClassReferenceIfNeeded(dynamic_type, payload_addr);
  if (!instance_addr_or_err)
    return instance_addr_or_err.takeError();
  return std::make_pair(dynamic_type, *instance_addr_or_err);
}

llvm::Expected<std::pair<CompilerType, uint64_t>>
SwiftLanguageRuntime::GetDynamicTypeAndAddress_ExistentialEmbedded(
    lldb::addr_t existential_address, CompilerType existential_type,
    ExecutionContextScope *exe_scope) {
  auto kind = swift::reflection::RecordKind::Invalid;
  auto ti_or_err = GetSwiftRuntimeTypeInfo(existential_type, exe_scope);
  if (ti_or_err) {
    if (auto *rti =
            llvm::dyn_cast<swift::reflection::RecordTypeInfo>(&*ti_or_err))
      kind = rti->getRecordKind();
  } else {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Types), ti_or_err.takeError(),
                   "no type info for embedded existential: {0}");
  }

  switch (kind) {
  case swift::reflection::RecordKind::ErrorExistential:
    return GetDynamicTypeAndAddress_ErrorExistentialEmbedded(
        existential_address, existential_type, exe_scope);

  case swift::reflection::RecordKind::ClassExistential:
    return GetDynamicTypeAndAddress_ExistentialClassReferenceEmbedded(
        existential_address, existential_type);

  case swift::reflection::RecordKind::OpaqueExistential:
    return GetDynamicTypeAndAddress_ExistentialContainerEmbedded(
        existential_address, existential_type);

  default:
    // No record layout for the existential, as a fallback try each one in turn.
    LLDB_LOG(GetLog(LLDBLog::Types),
             "[GetDynamicTypeAndAddress_ExistentialEmbedded] unknown "
             "representation of {0}, trying every layout",
             existential_type.GetMangledTypeName());

    auto try_layout =
        [&](llvm::Expected<std::pair<CompilerType, uint64_t>> result)
        -> std::optional<std::pair<CompilerType, uint64_t>> {
      if (result)
        return *result;
      LLDB_LOG_ERROR(GetLog(LLDBLog::Types), result.takeError(),
                     "[GetDynamicTypeAndAddress_ExistentialEmbedded] {0}");
      return std::nullopt;
    };

    if (auto result =
            try_layout(GetDynamicTypeAndAddress_ExistentialContainerEmbedded(
                existential_address, existential_type)))
      return *result;

    if (auto result = try_layout(
            GetDynamicTypeAndAddress_ExistentialClassReferenceEmbedded(
                existential_address, existential_type)))
      return *result;

    if (auto result =
            try_layout(GetDynamicTypeAndAddress_ErrorExistentialEmbedded(
                existential_address, existential_type, exe_scope)))
      return *result;

    return llvm::createStringError(
        "failed to resolve dynamic type of embedded existential");
  }
}

bool SwiftLanguageRuntime::GetDynamicTypeAndAddress_Class(
    ValueObject &in_value, CompilerType class_type,
    lldb::DynamicValueType use_dynamic, TypeAndOrName &class_type_or_name,
    Address &address, Value::ValueType &value_type,
    llvm::ArrayRef<uint8_t> &local_buffer) {
  auto [ptr, address_type] = in_value.GetPointerValue();
  lldb::addr_t instance_ptr = ptr;
  value_type = Value::GetValueTypeFromAddressType(address_type);

  if (instance_ptr == LLDB_INVALID_ADDRESS || instance_ptr == 0)
    return false;

  // Unwrap reference types.
  Status error;
  instance_ptr = FixupAddress(instance_ptr, class_type, error);
  if (!error.Success())
    return false;
  address.SetRawAddress(instance_ptr);

  // A class reference may carry data such as enum discriminators in
  // its spare bits. Strip those bits before reading any metadata from
  // the instance. However, Objective-C tagged pointers encode their
  // class in those same bits and the metadata reader decodes them
  // itself, so leave them intact.
  AppleObjCRuntime *objc_runtime = GetObjCRuntime();
  if (!objc_runtime || !objc_runtime->IsTaggedPointer(instance_ptr))
    instance_ptr = MaskMaybeBridgedPointer(instance_ptr);

  // We are going to use process information to resolve the type, so
  // the result needs to be in the target's scratch context, not a
  // long-lived per-module typesystem.
  TypeSystemSwiftTypeRefSP ts;
  if (auto target_sp = in_value.GetTargetSP()) {
    auto type_system_or_err =
        target_sp->GetScratchTypeSystemForLanguage(lldb::eLanguageTypeSwift);
    if (!type_system_or_err) {
      llvm::consumeError(type_system_or_err.takeError());
      return false;
    }
    auto ts_sp = *type_system_or_err;
    ts = llvm::cast<TypeSystemSwift>(ts_sp.get())->GetTypeSystemSwiftTypeRef();
  }
  if (!ts)
    return false;

  auto resolve_swift = [&]() {
    // Scope reflection_ctx to minimize its lock scope.
    ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
    if (!reflection_ctx)
      return false;

    CompilerType dynamic_type;
    if (SwiftLanguageRuntime::GetManglingFlavor(
            class_type.GetMangledTypeName()) ==
        swift::Mangle::ManglingFlavor::Default) {

      const swift::reflection::TypeRef *typeref = nullptr;
      {
        auto typeref_or_err = reflection_ctx->ReadTypeFromInstance(
            instance_ptr, ts->GetDescriptorFinder(), true);
        if (typeref_or_err)
          typeref = &*typeref_or_err;
        else
          LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), typeref_or_err.takeError(),
                          "{0}");
      }

      if (!typeref) {
        HEALTH_LOG(
            "could not read typeref for type: {0} (instance_ptr = {1:x})",
            class_type.GetMangledTypeName(), instance_ptr);
        return false;
      }

      auto flavor = SwiftLanguageRuntime::GetManglingFlavor(
          class_type.GetMangledTypeName());

      swift::Demangle::Demangler dem;
      swift::Demangle::NodePointer node = typeref->getDemangling(dem);
      dynamic_type = ts->RemangleAsType(dem, node, flavor);

      // FIXME: The metadata type of an expression-defined class type
      // contains an anonymous context that cannot be resolved. Keep
      // the static type.
      auto is_anonymous_expr_context = [](swift::Demangle::NodePointer n) {
        using namespace swift::Demangle;
        return swift_demangle::FindIf(n, [](NodePointer child) {
          return child->getKind() == Node::Kind::AnonymousContext;
        });
      };
      if (dynamic_type && is_anonymous_expr_context(node)) {
        swift::Demangle::Demangler static_dem;
        swift::Demangle::NodePointer static_node = static_dem.demangleSymbol(
            class_type.GetMangledTypeName().GetStringRef());
        CompilerType static_type =
            ts->GetTypeFromMangledTypename(class_type.GetMangledTypeName());
        if (!is_anonymous_expr_context(static_node) &&
            ts->IsExpressionEvaluatorDefined(static_type.GetOpaqueQualType()))
          dynamic_type = class_type;
      }
    } else {
      auto dynamic_type_or_err =
          GetTypeFromMetadataPointerEmbedded(instance_ptr, *ts);
      if (!dynamic_type_or_err) {
        HEALTH_LOG("could not resolve dynamic type of embedded swift class: "
                   "{0} (instance_ptr = {1:x}): {2}",
                   class_type.GetMangledTypeName(), instance_ptr,
                   llvm::toString(dynamic_type_or_err.takeError()));
        return false;
      }
      dynamic_type = *dynamic_type_or_err;
    }
    class_type_or_name.SetCompilerType(dynamic_type);
    LLDB_LOG(GetLog(LLDBLog::Types),
             "dynamic type of instance_ptr {0:x} is {1}", instance_ptr,
             class_type.GetMangledTypeName());
    return true;
  };

  if (!resolve_swift()) {
    // When returning false here, the next compatible runtime (=
    // Objective-C) will get ask to resolve this type.
    return false;
  }

#ifndef NDEBUG
  if (ModuleList::GetGlobalModuleListProperties()
          .GetSwiftValidateTypeSystem()) {
    ConstString a = class_type_or_name.GetCompilerType().GetMangledTypeName();
    ConstString b = SwiftLanguageRuntime::GetDynamicTypeName_ClassRemoteAST(
        in_value, instance_ptr);
    if (b && a != b)
      llvm::dbgs() << "RemoteAST and runtime diverge " << a << " != " << b
                   << "\n";
  }
#endif
  return true;
}

bool SwiftLanguageRuntime::IsValidErrorValue(ValueObject &in_value) {
  CompilerType var_type = in_value.GetStaticValue()->GetCompilerType();
  auto tss = var_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!tss)
    return false;
  ExecutionContext exe_ctx = in_value.GetExecutionContextRef().Lock(true);
  if (!tss->IsErrorType(var_type.GetOpaqueQualType(), &exe_ctx))
    return false;

  unsigned index = SwiftASTContext::ProtocolInfo::error_instance_index;
  ValueObjectSP instance_type_sp(
      in_value.GetStaticValue()->GetChildAtIndex(index, true));
  if (!instance_type_sp)
    return false;
  lldb::addr_t metadata_location = instance_type_sp->GetValueAsUnsigned(0);
  if (metadata_location == 0 || metadata_location == LLDB_INVALID_ADDRESS)
    return false;

  if (auto swift_native_nserror_isa = GetSwiftNativeNSErrorISA()) {
    if (auto objc_runtime =
            SwiftLanguageRuntime::GetObjCRuntime(GetProcess())) {
      if (auto descriptor =
              objc_runtime->GetClassDescriptor(*instance_type_sp)) {
        if (descriptor->GetISA() != *swift_native_nserror_isa) {
          // not a __SwiftNativeNSError - but statically typed as ErrorType
          // return true here
          return true;
        }
      }
    }
  }

  if (SwiftLanguageRuntime::GetObjCRuntime(GetProcess())) {
    // this is a swift native error but it can be bridged to ObjC
    // so it needs to be layout compatible

    size_t ptr_size = GetProcess().GetAddressByteSize();
    size_t metadata_offset =
        ptr_size + 4 + (ptr_size == 8 ? 4 : 0);        // CFRuntimeBase
    metadata_offset += ptr_size + ptr_size + ptr_size; // CFIndex + 2*CFRef

    metadata_location += metadata_offset;
    lldb::addr_t metadata_ptr_value =
        llvm::expectedToOptional(
            GetProcess().ReadPointerFromMemory(metadata_location))
            .value_or(LLDB_INVALID_ADDRESS);
    if (metadata_ptr_value == 0 || metadata_ptr_value == LLDB_INVALID_ADDRESS)
      return false;
  } else {
    // this is a swift native error and it has no way to be bridged to ObjC
    // so it adopts a more compact layout

    size_t ptr_size = GetProcess().GetAddressByteSize();
    size_t metadata_offset = 2 * ptr_size;
    metadata_location += metadata_offset;
    lldb::addr_t metadata_ptr_value =
        llvm::expectedToOptional(
            GetProcess().ReadPointerFromMemory(metadata_location))
            .value_or(LLDB_INVALID_ADDRESS);
    if (metadata_ptr_value == 0 || metadata_ptr_value == LLDB_INVALID_ADDRESS)
      return false;
  }

  return true;
}

bool SwiftLanguageRuntime::GetDynamicTypeAndAddress_Existential(
    ValueObject &in_value, CompilerType existential_type,
    lldb::DynamicValueType use_dynamic, TypeAndOrName &class_type_or_name,
    Address &address) {
  Log *log(GetLog(LLDBLog::Types));
  auto tss =
      existential_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!tss) {
    if (log)
      log->Printf("Could not get type system swift");
    return false;
  }

  lldb::addr_t existential_address;
  bool use_local_buffer = false;

  if (in_value.GetValueType() == eValueTypeConstResult &&
      in_value.GetValue().GetValueType() ==
          lldb_private::Value::ValueType::HostAddress) {
    if (log)
      log->Printf("existential value is a const result");

    // We have a locally materialized value that is a host address;
    // register it with MemoryReader so it does not treat it as a load
    // address.  Note that this assumes that any address at that host
    // address is also a load address. If this assumption breaks there
    // will be a crash in readBytes().
    existential_address = in_value.GetValue().GetScalar().ULongLong();
    use_local_buffer = true;
  } else {
    existential_address = in_value.GetAddressOf().address;
  }

  if (log)
    log->Printf("existential address is 0x%" PRIx64, existential_address);

  if (!existential_address || existential_address == LLDB_INVALID_ADDRESS) {
    if (log)
      log->Printf("Existential address is invalid");
    return false;
  }

  // This scope is needed because the validation code will call PushLocalBuffer,
  // so we need to pop it before that call.
  {
    MemoryReaderLocalBufferHolder holder;
    if (use_local_buffer)
      holder = PushLocalBuffer(
          existential_address,
          llvm::expectedToOptional(in_value.GetByteSize()).value_or(0));

    auto remote_existential = swift::remote::RemoteAddress(
        existential_address, swift::remote::RemoteAddress::DefaultAddressSpace);

    ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
    if (!reflection_ctx)
      return false;
    auto tr_ts = tss->GetTypeSystemSwiftTypeRef();
    if (!tr_ts)
      return false;

    auto flavor = SwiftLanguageRuntime::GetManglingFlavor(
        existential_type.GetMangledTypeName());
    CompilerType dynamic_type;
    uint64_t dynamic_address = 0;
    if (flavor == swift::Mangle::ManglingFlavor::Default) {
      auto pair = reflection_ctx->ProjectExistentialAndUnwrapClass(
          remote_existential, existential_type, tr_ts->GetDescriptorFinder());

      if (!pair) {
        LLDB_LOG_ERROR(GetLog(LLDBLog::Types), pair.takeError(),
                       "Runtime failed to get dynamic type of existential: "
                       "{0}");
        return false;
      }

      const swift::reflection::TypeRef *typeref;
      swift::remote::RemoteAddress out_address;
      std::tie(typeref, out_address) = *pair;

      auto ts = tss->GetTypeSystemSwiftTypeRef();
      if (!ts)
        return false;
      swift::Demangle::Demangler dem;
      swift::Demangle::NodePointer node = typeref->getDemangling(dem);
      dynamic_type = ts->RemangleAsType(dem, node, flavor);
      dynamic_address = out_address.getRawAddress();
    } else {
      ExecutionContext exe_ctx = in_value.GetExecutionContextRef().Lock(true);
      auto result_or_err = GetDynamicTypeAndAddress_ExistentialEmbedded(
          existential_address, existential_type,
          exe_ctx.GetBestExecutionContextScope());
      if (!result_or_err) {
        LLDB_LOG_ERROR(GetLog(LLDBLog::Types), result_or_err.takeError(),
                       "{0}");
        return false;
      }
      std::tie(dynamic_type, dynamic_address) = *result_or_err;
    }
    class_type_or_name.SetCompilerType(dynamic_type);
    address.SetRawAddress(dynamic_address);
  }

#ifndef NDEBUG
  if (ModuleList::GetGlobalModuleListProperties()
          .GetSwiftValidateTypeSystem()) {
    auto reference_pair = GetDynamicTypeAndAddress_ExistentialRemoteAST(
        in_value, existential_type, use_local_buffer, existential_address);

    if (reference_pair) {
      CompilerType ref_type = std::get<CompilerType>(*reference_pair);
      Address ref_address = std::get<Address>(*reference_pair);
      ConstString a = class_type_or_name.GetCompilerType().GetMangledTypeName();
      ConstString b = ref_type.GetMangledTypeName();
      if (a != b)
        llvm::dbgs() << "RemoteAST and runtime diverge " << a << " != " << b
                     << "\n";
    }
  }
#endif
  return true;
}

bool SwiftLanguageRuntime::GetDynamicTypeAndAddress_ExistentialMetatype(
    ValueObject &in_value, CompilerType meta_type,
    lldb::DynamicValueType use_dynamic, TypeAndOrName &class_type_or_name,
    Address &address, Value::ValueType &value_type) {
  // Resolve the dynamic type of the metatype.
  auto [ptr, address_type] = in_value.GetPointerValue();
  if (ptr == LLDB_INVALID_ADDRESS || ptr == 0)
    return false;

  auto tss = meta_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!tss)
    return false;

  auto tr_ts = tss->GetTypeSystemSwiftTypeRef();
  if (!tr_ts)
    return false;

  auto flavor =
      SwiftLanguageRuntime::GetManglingFlavor(meta_type.GetMangledTypeName());

  using namespace swift::Demangle;
  Demangler dem;
  NodePointer node = nullptr;
  if (flavor == swift::Mangle::ManglingFlavor::Default) {
    ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
    if (!reflection_ctx)
      return false;

    auto type_ref_or_err =
        reflection_ctx->ReadTypeFromMetadata(ptr, tr_ts->GetDescriptorFinder());
    if (!type_ref_or_err) {
      LLDB_LOG_ERRORV(
          GetLog(LLDBLog::Types), type_ref_or_err.takeError(),
          "[GetDynamicTypeAndAddress_ExistentialMetatype] failed {0}");
      return false;
    }
    node = type_ref_or_err->getDemangling(dem);
  } else {
    auto type_or_err = GetTypeFromMetadataAddressEmbedded(ptr, *tr_ts);
    if (!type_or_err) {
      LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), type_or_err.takeError(),
                      "[GetDynamicTypeAndAddress_ExistentialMetatype] Embedded "
                      " failed {0}");
      return false;
    }
    node = swift_demangle::GetDemangledTypeMangling(
        dem, type_or_err->GetMangledTypeName().GetStringRef());
  }

  // Wrap the resolved type in a metatype again for the data formatter to
  // recognize.
  if (!node || node->getKind() != Node::Kind::Type)
    return false;
  NodePointer wrapped = dem.createNode(Node::Kind::Type);
  NodePointer meta = dem.createNode(Node::Kind::Metatype);
  meta->addChild(node, dem);
  wrapped->addChild(meta, dem);

  meta_type = tr_ts->RemangleAsType(dem, wrapped, flavor);
  class_type_or_name.SetCompilerType(meta_type);
  address.SetRawAddress(ptr);
  value_type = Value::ValueType::LoadAddress;
  return true;
}

CompilerType SwiftLanguageRuntime::GetTypeFromMetadata(TypeSystemSwift &ts,
                                                       Address address) {
  lldb::addr_t ptr = address.GetLoadAddress(&GetProcess().GetTarget());
  if (ptr == LLDB_INVALID_ADDRESS)
    return {};

  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return {};

  auto tr_ts = ts.GetTypeSystemSwiftTypeRef();
  if (!tr_ts)
    return {};

  auto type_ref_or_err =
      reflection_ctx->ReadTypeFromMetadata(ptr, tr_ts->GetDescriptorFinder());
  if (!type_ref_or_err) {
    LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), type_ref_or_err.takeError(), "{0}");
    return {};
  }

  const swift::reflection::TypeRef &type_ref = *type_ref_or_err;

  using namespace swift::Demangle;
  Demangler dem;
  NodePointer node = type_ref.getDemangling(dem);
  // Reading a type from an instance pointer should always result in a regular
  // swift type.
  return ts.GetTypeSystemSwiftTypeRef()->RemangleAsType(
      dem, node, swift::Mangle::ManglingFlavor::Default);
}

std::optional<lldb::addr_t>
SwiftLanguageRuntime::GetTypeMetadataForTypeNameAndFrame(StringRef mdvar_name,
                                                         StackFrame &frame) {
  VariableList *var_list = frame.GetVariableList(false, false, nullptr);
  if (!var_list)
    return {};

  VariableSP var_sp(var_list->FindVariable(ConstString(mdvar_name)));
  if (!var_sp)
    return {};

  ValueObjectSP metadata_ptr_var_sp(
      frame.GetValueObjectForFrameVariable(var_sp, lldb::eNoDynamicValues));
  if (!metadata_ptr_var_sp)
    return {};
  ExecutionContext exe_ctx(frame);
  auto scratch_type =
      llvm::expectedToOptional(SwiftLanguageRuntime::GetScratchTypeSystemType(
          metadata_ptr_var_sp->GetCompilerType(), exe_ctx));
  if (!scratch_type)
    return {};
  metadata_ptr_var_sp = ValueObjectCast::Create(
      *metadata_ptr_var_sp, ConstString(mdvar_name), *scratch_type);
  if (!metadata_ptr_var_sp)
    return {};

  if (!metadata_ptr_var_sp->UpdateValueIfNeeded())
    return {};

  lldb::addr_t metadata_location(metadata_ptr_var_sp->GetValueAsUnsigned(0));
  if (metadata_location == 0 || metadata_location == LLDB_INVALID_ADDRESS)
    return {};

  return metadata_location;
}

void SwiftLanguageRuntime::ForEachGenericParameter(
    swift::Demangle::NodePointer node,
    std::function<void(unsigned, unsigned)> callback) {
  if (!node)
    return;

  using namespace swift::Demangle;
  switch (node->getKind()) {
  case Node::Kind::DependentGenericParamType: {
    if (node->getNumChildren() != 2)
      return;
    NodePointer depth_node = node->getChild(0);
    NodePointer index_node = node->getChild(1);
    if (!depth_node || !depth_node->hasIndex() || !index_node ||
        !index_node->hasIndex())
      return;
    callback(depth_node->getIndex(), index_node->getIndex());
    break;
  }
  default:
    // Visit the child nodes.
    for (unsigned i = 0; i < node->getNumChildren(); ++i)
      ForEachGenericParameter(node->getChild(i), callback);
  }
}

CompilerType SwiftLanguageRuntime::BindGenericTypeParameters(
    CompilerType unbound_type,
    std::function<CompilerType(unsigned, unsigned)> type_resolver) {
  using namespace swift::Demangle;

  auto ts =
      unbound_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  Status error;
  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx) {
    LLDB_LOG(GetLog(LLDBLog::Types),
             "No reflection context available.");
    return unbound_type;
  }

  Demangler dem;
  NodePointer unbound_node =
      dem.demangleSymbol(unbound_type.GetMangledTypeName().GetStringRef());

  auto tr_ts = ts->GetTypeSystemSwiftTypeRef();
  if (!tr_ts)
    return unbound_type;

  auto flavor = SwiftLanguageRuntime::GetManglingFlavor(
      unbound_type.GetMangledTypeName().GetStringRef());
  auto type_ref_or_err = reflection_ctx->GetTypeRef(dem, unbound_node, flavor);
  if (!type_ref_or_err) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Expressions | LLDBLog::Types),
                   type_ref_or_err.takeError(),
                   "Couldn't get type ref of unbound type: {0}");
    return {};
  }

  auto &type_ref = *type_ref_or_err;

  swift::reflection::GenericArgumentMap substitutions;
  bool failure = false;
  ForEachGenericParameter(unbound_node, [&](unsigned depth, unsigned index) {
    if (failure)
      return;
    if (substitutions.count({depth, index}))
      return;

    auto type = type_resolver(depth, index);
    if (!type) {
      LLDB_LOG(GetLog(LLDBLog::Expressions | LLDBLog::Types),
               "type_finder function failed to find type.");
      failure = true;
      return;
    }

    auto type_ref_or_err =
        reflection_ctx->GetTypeRef(type.GetMangledTypeName().GetStringRef());
    if (!type_ref_or_err) {
      LLDB_LOG_ERROR(
          GetLog(LLDBLog::Expressions | LLDBLog::Types),
          type_ref_or_err.takeError(),
          "Couldn't get type ref when binding generic type parameters: {0}");
      failure = true;
      return;
    }

    substitutions.insert({{depth, index}, &*type_ref_or_err});
  });

  if (failure)
    return {};

  // Apply the substitutions.
  auto bound_type_ref_or_err = reflection_ctx->ApplySubstitutions(
      type_ref, substitutions, flavor, tr_ts->GetDescriptorFinder());
  if (!bound_type_ref_or_err) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Expressions | LLDBLog::Types),
                   bound_type_ref_or_err.takeError(),
                   "Couldn't apply substitutions: {0}");
    return {};
  }

  NodePointer node = bound_type_ref_or_err->getDemangling(dem);
  return ts->GetTypeSystemSwiftTypeRef()->RemangleAsType(dem, node, flavor);
}

llvm::Expected<CompilerType>
SwiftLanguageRuntime::BindGenericTypeParameters(StackFrame &stack_frame,
                                                TypeSystemSwiftTypeRef &ts,
                                                ConstString mangled_name) {
  using namespace swift::Demangle;

  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");

  ConstString func_name = stack_frame.GetSymbolContext(eSymbolContextFunction)
                              .GetFunctionName(Mangled::ePreferMangled);
  // Extract the generic signature from the function symbol.
  auto generic_signature =
      SwiftLanguageRuntime::GetGenericSignature(func_name.GetStringRef(), ts);
  Demangler dem;

  NodePointer canonical = TypeSystemSwiftTypeRef::GetStaticSelfType(
      dem, dem.demangleSymbol(mangled_name.GetStringRef()));
  canonical = ts.DesugarNode(dem, canonical);

  auto flavor =
      SwiftLanguageRuntime::GetManglingFlavor(mangled_name.GetStringRef());

  // Build the list of type substitutions.
  swift::reflection::GenericArgumentMap substitutions;
  ForEachGenericParameter(canonical, [&](unsigned depth, unsigned index) {
    if (substitutions.count({depth, index}))
      return;
    // Packs will be substituted in a second pass.
    if (generic_signature && generic_signature->IsPack(depth, index))
      return;
    StreamString mdvar_name;
    mdvar_name.Printf(u8"$\u03C4_%d_%d", depth, index);

    std::optional<lldb::addr_t> metadata_location =
        GetTypeMetadataForTypeNameAndFrame(mdvar_name.GetString(), stack_frame);
    if (!metadata_location)
      return;
    auto type_ref_or_err =
        GetTypeRefFromMetadataAddress(*metadata_location, ts, flavor);
    if (!type_ref_or_err) {
      LLDB_LOG_ERRORV(
          GetLog(LLDBLog::Expressions | LLDBLog::Types),
          type_ref_or_err.takeError(),
          "Couldn't get type ref when binding generic type parameters: {0}");
      return;
    }

    substitutions.insert({{depth, index}, &*type_ref_or_err});
  });

  // Nothing to do if there are no type parameters.
  auto get_canonical = [&]() {
    auto mangling = mangleNode(canonical, flavor);
    if (!mangling.isSuccess())
      return CompilerType();
    return ts.GetTypeFromMangledTypename(ConstString(mangling.result()));
  };
  if (substitutions.empty() &&
      !(generic_signature && generic_signature->HasPacks()))
    return get_canonical();

  // Build a TypeRef from the demangle tree.
  auto type_ref_or_err = reflection_ctx->GetTypeRef(dem, canonical, flavor);
  if (!type_ref_or_err)
    return llvm::joinErrors(
        llvm::createStringError("cannot bind generic parameters"),
        type_ref_or_err.takeError());
  auto &type_ref = *type_ref_or_err;

  // Apply the substitutions.
  auto bound_type_ref_or_err = reflection_ctx->ApplySubstitutions(
      type_ref, substitutions, flavor, ts.GetDescriptorFinder());
  if (!bound_type_ref_or_err)
    return bound_type_ref_or_err.takeError();
  auto &bound_type_ref = *bound_type_ref_or_err;

  NodePointer node = bound_type_ref.getDemangling(dem);

  // Import the type into the scratch context. Subsequent conversions
  // to Swift types must be performed in the scratch context, since
  // the bound type may combine types from different
  // lldb::Modules. Contrary to the AstContext variant of this
  // function, we don't want to do this earlier, because the
  // canonicalization in GetCanonicalDemangleTree() must be performed in
  // the original context as to resolve type aliases correctly.
  auto &target = GetProcess().GetTarget();
  auto scratch_ctx = TypeSystemSwiftTypeRefForExpressions::GetForTarget(target);
  if (!scratch_ctx)
    return llvm::createStringError("No scratch context available.");

  CompilerType bound_type = scratch_ctx->RemangleAsType(dem, node, flavor);
  LLDB_LOG(GetLog(LLDBLog::Expressions | LLDBLog::Types), "Bound {0} -> {1}.",
           mangled_name, bound_type.GetMangledTypeName());

  if (generic_signature && generic_signature->HasPacks()) {
    auto bound_type_or_err = BindGenericPackType(stack_frame, bound_type);
    if (!bound_type_or_err)
      return bound_type_or_err.takeError();
    bound_type = *bound_type_or_err;
  }

  ExecutionContext exe_ctx(stack_frame);
  if (std::optional<CompilerType> runtime_type =
          GetRuntimeType(bound_type, exe_ctx))
    return *runtime_type;

  return bound_type;
}

llvm::Expected<CompilerType>
SwiftLanguageRuntime::BindGenericTypeParameters(StackFrame &stack_frame,
                                                CompilerType base_type) {
  // If this is a TypeRef type, bind that.
  auto sc = stack_frame.GetSymbolContext(lldb::eSymbolContextEverything);
  if (auto ts =
          base_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwiftTypeRef>())
    return BindGenericTypeParameters(stack_frame, *ts,
                                     base_type.GetMangledTypeName());
  return BindGenericTypeParametersRemoteAST(stack_frame, base_type);
}

bool SwiftLanguageRuntime::GetAbstractTypeName(StreamString &name,
                                               swift::Type swift_type) {
  auto *generic_type_param = swift_type->getAs<swift::GenericTypeParamType>();
  if (!generic_type_param)
    return false;

  name.Printf(u8"\u03C4_%d_%d", generic_type_param->getDepth(),
              generic_type_param->getIndex());
  return true;
}

bool SwiftLanguageRuntime::GetDynamicTypeAndAddress_Value(
    ValueObject &in_value, CompilerType &bound_type,
    lldb::DynamicValueType use_dynamic, TypeAndOrName &class_type_or_name,
    Address &address, Value::ValueType &value_type,
    llvm::ArrayRef<uint8_t> &local_buffer) {
  CompilerType static_type = in_value.GetCompilerType();
  value_type = Value::ValueType::Invalid;
  class_type_or_name.SetCompilerType(bound_type);

  ExecutionContext exe_ctx = in_value.GetExecutionContextRef().Lock(true);
  ExecutionContextScope *exe_scope = exe_ctx.GetBestExecutionContextScope();
  if (!exe_scope)
    return false;
  std::optional<uint64_t> size = llvm::expectedToOptional(
      bound_type.GetByteSize(exe_ctx.GetBestExecutionContextScope()));
  if (!size)
    return false;
  auto [val_address, address_type] = in_value.GetAddressOf(false);
  // If we couldn't find a load address, but the value object has a local
  // buffer, use that.
  if (val_address == LLDB_INVALID_ADDRESS && address_type == eAddressTypeHost) {
    // Check if the dynamic type fits in the value object's buffer.
    auto in_value_buffer = in_value.GetLocalBuffer();

    // If we can't find the local buffer we can't safely know if the
    // dynamic type fits in it.
    if (in_value_buffer.empty())
      return false;
    // If the dynamic type doesn't in the buffer we can't use it either.
    if (in_value_buffer.size() <
        llvm::expectedToOptional(bound_type.GetByteSize(exe_scope)).value_or(0))
      return false;

    value_type = Value::GetValueTypeFromAddressType(address_type);
    local_buffer = in_value_buffer;
    return true;
  }
  if (val_address == LLDB_INVALID_ADDRESS) {
    if (*size) {
      return false;
    }
    // This is a zero-sized type so there is nothing to read. Report it as load
    // address (this is safe because val_address is LLDB_INVALID_ADDRESS) so the
    // generic type parameters are still bound.
    address_type = eAddressTypeLoad;
  }
  if (*size && !val_address)
    return false;

  value_type = Value::GetValueTypeFromAddressType(address_type);
  address.SetLoadAddress(val_address, in_value.GetTargetSP().get());
  return true;
}

void SwiftLanguageRuntime::DumpTyperef(CompilerType type,
                                       TypeSystemSwiftTypeRef *module_holder,
                                       Stream *s) {
  if (!s)
    return;

  auto typeref_or_err = GetTypeRef(type, module_holder);
  if (!typeref_or_err) {
    *s << llvm::toString(typeref_or_err.takeError());
    return;
  }

  std::ostringstream string_stream;
  typeref_or_err->dump(string_stream);
  s->PutCString(string_stream.str());
}

Value::ValueType SwiftLanguageRuntime::GetValueType(
    ValueObject &in_value, CompilerType dynamic_type,
    Value::ValueType static_value_type, llvm::ArrayRef<uint8_t> &local_buffer) {
  CompilerType static_type = in_value.GetCompilerType();
  Flags static_type_flags(static_type.GetTypeInfo());
  Flags dynamic_type_flags(dynamic_type.GetTypeInfo());

  if (dynamic_type_flags.AllSet(eTypeIsSwift)) {
    // for a protocol object where does the dynamic data live if the target
    // object is a struct? (for a class, it's easy)
    if (static_type_flags.AllSet(eTypeIsSwift | eTypeIsProtocol) &&
        dynamic_type_flags.AnySet(eTypeIsStructUnion | eTypeIsEnumeration |
                                  eTypeIsTuple)) {
      lldb::addr_t existential_address;
      bool use_local_buffer = false;

      if (in_value.GetValueType() == eValueTypeConstResult &&
          // We have a locally materialized value that is a host address;
          // register it with MemoryReader so it does not treat it as a load
          // address.  Note that this assumes that any address at that host
          // address is also a load address. If this assumption breaks there
          // will be a crash in readBytes().
          static_value_type == lldb_private::Value::ValueType::HostAddress) {
        existential_address = in_value.GetValue().GetScalar().ULongLong();
        use_local_buffer = true;
      } else {
        existential_address = in_value.GetAddressOf().address;
      }

      MemoryReaderLocalBufferHolder holder;
      if (use_local_buffer)
        holder = PushLocalBuffer(
            existential_address,
            llvm::expectedToOptional(in_value.GetByteSize()).value_or(0));

      // Read the value witness table and check if the data is inlined in
      // the existential container or not.
      auto remote_existential = swift::remote::RemoteAddress(
          existential_address,
          swift::remote::RemoteAddress::DefaultAddressSpace);
      if (ThreadSafeReflectionContext reflection_ctx = GetReflectionContext()) {
        std::optional<bool> is_inlined =
            reflection_ctx->IsValueInlinedInExistentialContainer(
                remote_existential,
                GetManglingFlavor(static_type.GetMangledTypeName()));

        // An error has occurred when trying to read value witness table,
        // default to treating it as pointer.
        if (!is_inlined.has_value())
          return Value::ValueType::LoadAddress;

        // Inlined data, same as static data.
        if (*is_inlined)
          return static_value_type;
      }

      // If the data is not inlined, we have a pointer.
      return Value::ValueType::LoadAddress;
    }
    // If we found a host address and the dynamic type fits in there, and
    // this is not a pointer from an existential container, then this points to
    // the local buffer.
    if (static_value_type == Value::ValueType::HostAddress &&
        !local_buffer.empty())
      return static_value_type;

    if (static_type_flags.AllSet(eTypeIsSwift | eTypeIsGenericTypeParam)) {
      // if I am handling a non-pointer Swift type obtained from an archetype,
      // then the runtime vends the location
      // of the object, not the object per se (since the object is not a pointer
      // itself, this is way easier to achieve)
      // hence, it's a load address, not a scalar containing a pointer as for
      // ObjC classes
      if (dynamic_type_flags.AllClear(eTypeIsPointer | eTypeIsReference |
                                      eTypeInstanceIsPointer))
        return Value::ValueType::LoadAddress;
      // The runtime vends the location of a foreign reference too, because
      // it has no Swift metadata to find the object with.
      if (TypeSystemSwift::IsForeignReferenceType(dynamic_type))
        return Value::ValueType::LoadAddress;
    }

    if (static_type_flags.AllSet(eTypeIsSwift | eTypeIsPointer) &&
        static_type_flags.AllClear(eTypeIsGenericTypeParam)) {
      // FIXME: This branch is not covered by any testcases in the test suite.
      if (static_type_flags.AllClear(eTypeIsBuiltIn))
        return Value::ValueType::LoadAddress;
    }
  }

  // Enabling this makes the inout_variables test hang.
  //  return Value::eValueTypeScalar;
  if (static_type_flags.AllSet(eTypeIsSwift) &&
      dynamic_type_flags.AllSet(eTypeIsSwift) &&
      dynamic_type_flags.AllClear(eTypeIsPointer | eTypeInstanceIsPointer))
    return static_value_type;
  return Value::ValueType::Scalar;
}

namespace {
struct SwiftNominalType {
  std::string module;
  std::string identifier;
};

// Find the Swift class that backs an ObjC type.
//
// A Swift class that uses the @objc(<ClassName>) attribute will emit ObjC
// metadata into the binary. Typically, ObjC classes have a symbol in the form
// of OBJC_CLASS_$_<ClassName>, however for Swift classes, there are two symbols
// that both point to the ObjC class metadata, where the second symbol is a
// Swift mangled name.
std::optional<SwiftNominalType> GetSwiftClass(ValueObject &valobj,
                                              AppleObjCRuntime &objc_runtime) {
  // To find the Swift symbol, the following preparation steps are taken:
  //   1. Get the value's ISA pointer
  //   2. Resolve the ISA load address into an Address instance
  //   3. Get the Module that contains the Address
  auto descriptor_sp = objc_runtime.GetClassDescriptor(valobj);
  if (!descriptor_sp)
    return {};

  auto isa_load_addr = descriptor_sp->GetISA();
  Address isa;
  if (!objc_runtime.GetTargetRef().ResolveLoadAddress(isa_load_addr, isa))
    return {};

  // Next, iterate over the Module's symbol table, looking for a symbol with
  // following criteria:
  //   1. The symbol address is the ISA address
  //   2. The symbol name is a Swift mangled name
  std::optional<StringRef> swift_symbol;
  auto find_swift_symbol_for_isa = [&](Symbol *symbol) {
    if (symbol->GetAddress() == isa) {
      StringRef symbol_name =
          symbol->GetMangled().GetMangledName().GetStringRef();
      if (SwiftLanguageRuntime::IsSwiftMangledName(symbol_name)) {
        swift_symbol = symbol_name;
        return false;
      }
    }
    return true;
  };

  isa.GetModule()->GetSymtab()->ForEachSymbolContainingFileAddress(
      isa.GetFileAddress(), find_swift_symbol_for_isa);
  if (!swift_symbol)
    return {};

  // Once the Swift symbol is found, demangle it into a node tree. The node tree
  // provides the final data, the name of the class and the name of its module.
  swift::Demangle::Context ctx;
  auto *global = ctx.demangleSymbolAsNode(*swift_symbol);
  using Kind = Node::Kind;
  auto *class_node = swift_demangle::ChildAtPath(
      global, {Kind::TypeMetadata, Kind::Type, Kind::Class});
  if (class_node && class_node->getNumChildren() == 2) {
    auto module_node = class_node->getFirstChild();
    auto ident_node = class_node->getLastChild();
    if (module_node->getKind() == Kind::Module && module_node->hasText() &&
        ident_node->getKind() == Kind::Identifier && ident_node->hasText()) {
      auto module_name = module_node->getText();
      auto class_name = ident_node->getText();
      return SwiftNominalType{module_name.str(), class_name.str()};
    }
  }

  return {};
}

} // namespace

bool SwiftLanguageRuntime::GetDynamicTypeAndAddress_ClangType(
    ValueObject &in_value, lldb::DynamicValueType use_dynamic,
    TypeAndOrName &class_type_or_name, Address &address,
    Value::ValueType &value_type, llvm::ArrayRef<uint8_t> &local_buffer) {
  AppleObjCRuntime *objc_runtime =
      SwiftLanguageRuntime::GetObjCRuntime(GetProcess());
  if (!objc_runtime)
    return false;

  // This is a Clang type, which means it must have been an
  // Objective-C protocol. Protocols are not represented in DWARF and
  // LLDB's ObjC runtime implementation doesn't know how to deal with
  // them either.  Use the Objective-C runtime to perform dynamic type
  // resolution first, and then map the dynamic Objective-C type back
  // into Swift.
  TypeAndOrName dyn_class_type_or_name = class_type_or_name;
  if (!objc_runtime->GetDynamicTypeAndAddress(in_value, use_dynamic,
                                              dyn_class_type_or_name, address,
                                              value_type, local_buffer))
    return false;

  StringRef dyn_name = dyn_class_type_or_name.GetName().GetStringRef();
  // If this is an Objective-C runtime value, skip; this is handled elsewhere.
  if (swift::Demangle::isOldFunctionTypeMangling(dyn_name) ||
      dyn_name.starts_with("__NS"))
    return false;

  SwiftNominalType swift_class;

  if (auto maybe_swift_class = GetSwiftClass(in_value, *objc_runtime)) {
    swift_class = *maybe_swift_class;
    std::string type_name =
        (llvm::Twine(swift_class.module) + "." + swift_class.identifier).str();
    dyn_class_type_or_name.SetName(type_name.data());
    address.SetRawAddress(in_value.GetPointerValue().address);
  } else {
    swift_class.module = swift::MANGLING_MODULE_OBJC;
    swift_class.identifier = dyn_name;
  }

  std::string remangled;
  {
    auto type = in_value.GetCompilerType();
    std::optional<swift::Mangle::ManglingFlavor> mangling_flavor =
        SwiftLanguageRuntime::GetManglingFlavor(
            type.GetMangledTypeName().GetStringRef());
    if (!mangling_flavor)
      return false;

    // Create a mangle tree for Swift.Optional<$module.$class>
    using namespace swift::Demangle;
    NodeFactory factory;
    NodePointer global = factory.createNode(Node::Kind::Global);
    NodePointer tm = factory.createNode(Node::Kind::TypeMangling);
    global->addChild(tm, factory);
    NodePointer bge = factory.createNode(Node::Kind::BoundGenericEnum);
    tm->addChild(bge, factory);
    NodePointer ety = factory.createNode(Node::Kind::Type);
    bge->addChild(ety, factory);
    NodePointer e = factory.createNode(Node::Kind::Enum);
    e->addChild(factory.createNode(Node::Kind::Module, swift::STDLIB_NAME),
                factory);
    e->addChild(factory.createNode(Node::Kind::Identifier, "Optional"),
                factory);
    ety->addChild(e, factory);
    NodePointer list = factory.createNode(Node::Kind::TypeList);
    bge->addChild(list, factory);
    NodePointer cty = factory.createNode(Node::Kind::Type);
    list->addChild(cty, factory);
    NodePointer c = factory.createNode(Node::Kind::Class);
    c->addChild(factory.createNode(Node::Kind::Module, swift_class.module),
                factory);
    c->addChild(
        factory.createNode(Node::Kind::Identifier, swift_class.identifier),
        factory);
    cty->addChild(c, factory);

    auto mangling = mangleNode(global, *mangling_flavor);
    if (!mangling.isSuccess())
      return false;
    remangled = mangling.result();
  }

  // Import the remangled dynamic name into the scratch context.
  auto scratch_ctx = TypeSystemSwiftTypeRefForExpressions::GetForTarget(
      in_value.GetTargetSP());
  if (!scratch_ctx)
    return false;
  CompilerType swift_type =
      scratch_ctx->GetTypeFromMangledTypename(ConstString(remangled));

  // Roll back the ObjC dynamic type resolution.
  if (!swift_type)
    return false;
  class_type_or_name = dyn_class_type_or_name;
  class_type_or_name.SetCompilerType(swift_type);
  value_type = Value::ValueType::Scalar;
  return true;
}

llvm::Expected<CompilerType> SwiftLanguageRuntime::GetScratchTypeSystemType(
    CompilerType module_type, ExecutionContextRef exe_ctx_ref) {
  // Hoist the type into the scratch typesystem (which knows about Process).
  TypeSystemSwiftTypeRefForExpressionsSP ts;
  TargetSP target_sp = exe_ctx_ref.GetTargetSP();
  if (!target_sp)
    return llvm::createStringError("no target");
  auto type_system_or_err =
      target_sp->GetScratchTypeSystemForLanguage(lldb::eLanguageTypeSwift);
  if (!type_system_or_err)
    return type_system_or_err.takeError();
  auto ts_sp = *type_system_or_err;
  if (!llvm::isa_and_nonnull<TypeSystemSwiftTypeRefForExpressions>(ts_sp.get()))
    return llvm::createStringError("unexpected typesystem");

  ts = std::static_pointer_cast<TypeSystemSwiftTypeRefForExpressions>(ts_sp);
  return ts->ImportType(module_type, exe_ctx_ref);
}

/// Import \p type into the scratch typesystem. On failure, log the error and
/// return an invalid CompilerType.
static CompilerType HoistToScratchTypeSystem(CompilerType type,
                                             ExecutionContextRef exe_ctx_ref) {
  llvm::Expected<CompilerType> scratch_type =
      SwiftLanguageRuntime::GetScratchTypeSystemType(type, exe_ctx_ref);
  if (!scratch_type) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Types), scratch_type.takeError(),
                   "cannot import type into scratch typesystem: {0}");
    return CompilerType();
  }
  return *scratch_type;
}

std::optional<CompilerType>
SwiftLanguageRuntime::GetRuntimeType(CompilerType base_type,
                                     ExecutionContextRef exe_ctx) {
  // Hoist the type into a scratch typesystem. The resulting type is
  // bound to exe_ctx, so subsequent queries resolve frame-dependent
  // properties such as generic parameters.
  if (!base_type.GetTypeSystem().isa_and_nonnull<TypeSystemSwiftTypeRef>())
    return {};
  if (CompilerType run_type = HoistToScratchTypeSystem(base_type, exe_ctx))
    return run_type;
  return {};
}

static bool CouldHaveDynamicValue(ValueObject &in_value) {
  CompilerType var_type(in_value.GetCompilerType());
  Flags var_type_flags(var_type.GetTypeInfo());
  if (var_type_flags.AllSet(eTypeIsSwift | eTypeInstanceIsPointer)) {
    // Clang objects have no Swift metadata to read a dynamic type from.
    if (TypeSystemSwift::IsForeignReferenceType(var_type))
      return false;
    // Swift class instances are actually pointers, but base class instances
    // are inlined at offset 0 in the class data. If we just let base classes
    // be dynamic, it would cause an infinite recursion. So we would usually
    // disable it.
    return !in_value.IsBaseClass();
  }
  if (var_type_flags.AllSet(eTypeIsSwift | lldb::eTypeIsGenericTypeParam))
    return true;
  return var_type.IsPossibleDynamicType(nullptr, false, false);
}

bool SwiftLanguageRuntime::GetDynamicTypeAndAddress(
    ValueObject &in_value, lldb::DynamicValueType use_dynamic,
    TypeAndOrName &class_type_or_name, Address &address,
    Value::ValueType &value_type, llvm::ArrayRef<uint8_t> &local_buffer) {
  class_type_or_name.Clear();
  if (use_dynamic == lldb::eNoDynamicValues)
    return false;

  auto hoist_type = [&](CompilerType type) {
    if (!type.GetTypeSystem().isa_and_nonnull<TypeSystemSwiftTypeRef>())
      return CompilerType();
    // Embedded Swift types have no runtime reflection metadata, so
    // hoisting them to the scratch typesystem is counterproductive.
    if (SwiftLanguageRuntime::GetManglingFlavor(type.GetMangledTypeName()) ==
        swift::Mangle::ManglingFlavor::Embedded)
      return type;
    if (type.GetTypeSystem()
            .isa_and_nonnull<TypeSystemSwiftTypeRefForExpressions>())
      return type;
    return HoistToScratchTypeSystem(type, in_value.GetExecutionContextRef());
  };

  // Hoist the type into a scratch typesystem.
  auto hoist_result_type = [&](TypeAndOrName &class_type_or_name) {
    CompilerType type = class_type_or_name.GetCompilerType();
    if (!type)
      return;
    CompilerType scratch_type = hoist_type(type);
    if (!scratch_type)
      return;
    class_type_or_name.SetCompilerType(scratch_type);
  };

  Value::ValueType static_value_type = Value::ValueType::Invalid;

  // Try to import a Clang type into Swift.
  if (in_value.GetObjectRuntimeLanguage() == eLanguageTypeObjC) {
    if (GetDynamicTypeAndAddress_ClangType(in_value, use_dynamic,
                                           class_type_or_name, address,
                                           value_type, local_buffer))
      return true;
    if (GetDynamicTypeAndAddress_Class(in_value, in_value.GetCompilerType(),
                                       use_dynamic, class_type_or_name, address,
                                       static_value_type, local_buffer)) {
      hoist_result_type(class_type_or_name);
      return true;
    }
    return false;
  }

  if (!CouldHaveDynamicValue(in_value))
    return false;

  CompilerType val_type = hoist_type(in_value.GetCompilerType());
  if (!val_type)
    return false;

  Flags type_info(val_type.GetTypeInfo());
  if (!type_info.AnySet(eTypeIsSwift))
    return false;

  bool success = false;
  if (type_info.AnySet(eTypeIsPack))
    success = GetDynamicTypeAndAddress_Pack(in_value, val_type, use_dynamic,
                                            class_type_or_name, address,
                                            static_value_type);
  else if (type_info.AnySet(eTypeIsClass))
    success = GetDynamicTypeAndAddress_Class(in_value, val_type, use_dynamic,
                                             class_type_or_name, address,
                                             static_value_type, local_buffer);
  else if (type_info.AllSet(eTypeIsBuiltIn | eTypeIsPointer | eTypeHasValue)) {
    // A tagged Builtin.BridgeObject is a value whose bits are interpreted by
    // the enclosing type, not an object reference.
    if (IsTaggedBridgeObject(in_value, val_type))
      return false;
    success = GetDynamicTypeAndAddress_Class(in_value, val_type, use_dynamic,
                                             class_type_or_name, address,
                                             static_value_type, local_buffer);
  } else if (type_info.AllSet(eTypeIsMetatype | eTypeIsProtocol)) {
    success = GetDynamicTypeAndAddress_ExistentialMetatype(
        in_value, val_type, use_dynamic, class_type_or_name, address,
        static_value_type);
  } else if (type_info.AnySet(eTypeIsProtocol)) {
    if (type_info.AnySet(eTypeIsObjC))
      success = GetDynamicTypeAndAddress_Class(in_value, val_type, use_dynamic,
                                               class_type_or_name, address,
                                               static_value_type, local_buffer);
    else
      success = GetDynamicTypeAndAddress_Existential(
          in_value, val_type, use_dynamic, class_type_or_name, address);
  } else {
    CompilerType bound_type;
    if (type_info.AnySet(eTypeHasUnboundGeneric | eTypeHasDynamicSelf)) {
      // Perform generic type resolution.
      StackFrameSP frame = in_value.GetExecutionContextRef().GetFrameSP();
      if (!frame)
        return false;

      bound_type = llvm::expectedToOptional(
                       BindGenericTypeParameters(*frame.get(), val_type))
                       .value_or(CompilerType());
      if (!bound_type)
        return false;
    } else {
      bound_type = val_type;
    }

    Flags subst_type_info(bound_type.GetTypeInfo());
    // A foreign reference has no Swift metadata, so its bound type is its
    // dynamic type.
    if (subst_type_info.AnySet(eTypeIsClass) &&
        !TypeSystemSwift::IsForeignReferenceType(bound_type)) {
      success = GetDynamicTypeAndAddress_Class(
          in_value, bound_type, use_dynamic, class_type_or_name, address,
          static_value_type, local_buffer);
    } else if (subst_type_info.AnySet(eTypeIsProtocol)) {
      success = GetDynamicTypeAndAddress_Existential(
          in_value, bound_type, use_dynamic, class_type_or_name, address);
    } else {
      success = GetDynamicTypeAndAddress_Value(
          in_value, bound_type, use_dynamic, class_type_or_name, address,
          static_value_type, local_buffer);
    }
  }

  if (success) {
    hoist_result_type(class_type_or_name);

    // If we haven't found a better static value type, use the value object's
    // one.
    if (static_value_type == Value::ValueType::Invalid)
      static_value_type = in_value.GetValue().GetValueType();

    value_type = GetValueType(in_value, class_type_or_name.GetCompilerType(),
                              static_value_type, local_buffer);
  }
  return success;
}

TypeAndOrName
SwiftLanguageRuntime::FixUpDynamicType(const TypeAndOrName &type_and_or_name,
                                       ValueObject &static_value) {
  CompilerType static_type = static_value.GetCompilerType();
  CompilerType dynamic_type = type_and_or_name.GetCompilerType();
  // The logic in this function only applies to static/dynamic Swift types.
  if (static_type.GetTypeSystem().isa_and_nonnull<TypeSystemClang>())
    return type_and_or_name;

  bool should_be_made_into_ref = false;
  bool should_be_made_into_ptr = false;
  Flags type_flags = static_type.GetTypeInfo();
  Flags type_andor_name_flags = dynamic_type.GetTypeInfo();

  // if the static type is a pointer or reference, so should the
  // dynamic type caveat: if the static type is a Swift class
  // instance, the dynamic type could either be a Swift type (no need
  // to change anything), or an ObjC type in which case it needs to be
  // made into a pointer
  if (type_flags.AnySet(eTypeIsPointer))
    should_be_made_into_ptr =
        type_flags.AllClear(eTypeIsGenericTypeParam | eTypeIsBuiltIn);
  else if (type_flags.AnySet(eTypeInstanceIsPointer))
    should_be_made_into_ptr = !type_andor_name_flags.AllSet(eTypeIsSwift);
  else if (type_flags.AnySet(eTypeIsReference))
    should_be_made_into_ref = true;
  else if (type_flags.AllSet(eTypeIsSwift | eTypeIsProtocol))
    should_be_made_into_ptr =
        dynamic_type.IsRuntimeGeneratedType() && !dynamic_type.IsPointerType();

  if (type_and_or_name.HasType()) {
    // The type will always be the type of the dynamic object.  If our
    // parent's type was a pointer, then our type should be a pointer
    // to the type of the dynamic object.  If a reference, then the
    // original type should be okay...
    CompilerType corrected_type = dynamic_type;
    if (should_be_made_into_ptr)
      corrected_type = dynamic_type.GetPointerType();
    else if (should_be_made_into_ref)
      corrected_type = dynamic_type.GetLValueReferenceType();
    TypeAndOrName result = type_and_or_name;
    result.SetCompilerType(corrected_type);
    return result;
  }
  return type_and_or_name;
}

bool SwiftLanguageRuntime::IsTaggedPointer(lldb::addr_t addr,
                                           CompilerType type) {
  Demangler dem;
  auto *root = dem.demangleSymbol(type.GetMangledTypeName().GetStringRef());
  using Kind = Node::Kind;
  auto *unowned_node = swift_demangle::ChildAtPath(
      root, {Kind::TypeMangling, Kind::Type, Kind::Unowned});
  if (!unowned_node)
    return false;

  Target &target = GetProcess().GetTarget();
  llvm::Triple triple = target.GetArchitecture().GetTriple();
  // On Darwin the Swift runtime stores unowned references to
  // Objective-C objects as a pointer to a struct that has the
  // actual object pointer at offset zero. The least significant bit
  // of the reference pointer indicates whether the reference refers
  // to an Objective-C or Swift object.
  //
  // This is a property of the Swift runtime(!). In the future it
  // may be necessary to check for the version of the Swift runtime
  // (or indirectly by looking at the version of the remote
  // operating system) to determine how to interpret references.
  if (triple.isOSDarwin())
    // Check whether this is a reference to an Objective-C object.
    if ((addr & 1) == 1)
      return true;
  return false;
}

std::pair<lldb::addr_t, bool>
SwiftLanguageRuntime::StripPointerValue(lldb::addr_t addr, CompilerType type) {
  // A pointer to a Clang object has no spare bits.
  if (TypeSystemSwift::IsForeignReferenceType(type))
    return {addr, false};

  // Check for an unowned Darwin Objective-C reference.
  if (IsTaggedPointer(addr, type)) {
    // Clear the discriminator bit to get at the pointer to Objective-C object.
    bool needs_deref = true;
    return {addr & ~1ULL, needs_deref};
  }

  // Adjust the pointer to strip away the spare bits.
  Target &target = GetProcess().GetTarget();
  llvm::Triple triple = target.GetArchitecture().GetTriple();
  switch (triple.getArch()) {
  case llvm::Triple::ArchType::aarch64:
    if (triple.isAndroid())
      return {addr & ~SWIFT_ABI_ANDROID_ARM64_SWIFT_SPARE_BITS_MASK, false};
    return {addr & ~SWIFT_ABI_ARM64_SWIFT_SPARE_BITS_MASK, false};
  case llvm::Triple::ArchType::arm:
    return {addr & ~SWIFT_ABI_ARM_SWIFT_SPARE_BITS_MASK, false};
  case llvm::Triple::ArchType::x86:
    return {addr & ~SWIFT_ABI_I386_SWIFT_SPARE_BITS_MASK, false};
  case llvm::Triple::ArchType::x86_64:
    return {addr & ~SWIFT_ABI_X86_64_SWIFT_SPARE_BITS_MASK, false};
  case llvm::Triple::ArchType::systemz:
    return {addr & ~SWIFT_ABI_S390X_SWIFT_SPARE_BITS_MASK, false};
  case llvm::Triple::ArchType::ppc64le:
    return {addr & ~SWIFT_ABI_POWERPC64_SWIFT_SPARE_BITS_MASK, false};
  default:
    break;
  }
  return {addr, false};
}

llvm::Expected<lldb::addr_t>
SwiftLanguageRuntime::FixupPointerValue(lldb::addr_t pointer,
                                        CompilerType type) {
  auto [addr, needs_deref] = StripPointerValue(pointer, type);
  if (!needs_deref)
    return addr;
  // Read the pointer to the Objective-C object.
  return GetProcess().ReadPointerFromMemory(addr);
}

lldb::addr_t SwiftLanguageRuntime::FixupAddress(lldb::addr_t addr,
                                                CompilerType type,
                                                Status &error) {
  // Peek into the reference to see whether it needs an extra deref.
  // If yes, return the fixed-up address we just read.
  lldb::addr_t stripped_addr = LLDB_INVALID_ADDRESS;
  bool extra_deref;
  std::tie(stripped_addr, extra_deref) = StripPointerValue(addr, type);
  if (extra_deref) {
    Target &target = GetProcess().GetTarget();
    size_t ptr_size = GetProcess().GetAddressByteSize();
    lldb::addr_t refd_addr = LLDB_INVALID_ADDRESS;
    target.ReadMemory(Address(stripped_addr), &refd_addr, ptr_size, error, true);
    return refd_addr;
  }
  return addr;
}

bool SwiftLanguageRuntime::IsObjCInstance(ValueObject &instance) {
  bool found = false;
  ForEachSuperClassType(instance, [&](SuperClassType sc) -> bool {
    auto *tr = sc.get_typeref();
    if (!tr)
      return true;
    if (llvm::isa<swift::reflection::ObjCClassTypeRef>(tr)) {
      found = true;
      return true;
    }
    return false;
  });
  return found;
}

llvm::Expected<const swift::reflection::TypeRef &>
SwiftLanguageRuntime::GetTypeRef(CompilerType type,
                                 TypeSystemSwiftTypeRef *module_holder) {
  Log *log(GetLog(LLDBLog::Types));
  if (log && log->GetVerbose())
    LLDB_LOGF(log,
              "[SwiftLanguageRuntime::GetTypeRef] Getting typeref for "
              "type: %s\n",
              type.GetMangledTypeName().GetCString());

  auto ts = type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!ts)
    return llvm::createStringError("not a Swift type");

  if (!module_holder)
    return llvm::createStringError("no module holder");

  // Build a TypeRef.
  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");

  auto type_ref_or_err = reflection_ctx->GetCanonicalTypeRef(type);
  if (!type_ref_or_err)
    return llvm::joinErrors(
        llvm::createStringError("cannot get typeref for type %s",
                                type.GetMangledTypeName().GetCString()),
        type_ref_or_err.takeError());

  if (log && log->GetVerbose()) {
    std::stringstream ss;
    type_ref_or_err->dump(ss);
    LLDB_LOG(log,
             "[SwiftLanguageRuntime::GetTypeRef] Found typeref for "
             "type: {0}:\n{1}",
             type.GetMangledTypeName(), ss.str());
  }
  return type_ref_or_err;
}

llvm::Expected<TypeSystemSwiftTypeRefSP>
SwiftLanguageRuntime::GetReflectionTypeSystem(CompilerType for_type,
                                              ExecutionContext exe_ctx) {
  auto ts_sp = for_type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!ts_sp)
    return llvm::createStringError("not a Swift type");

  // The TypeSystemSwiftTypeRefForExpressions doesn't have a SymbolFile,
  // so any DWARF lookups for Embedded Swift fail.
  //
  // FIXME: It's unclear whether this is safe to do in a non-LTO Swift program.
  if (auto *tr_ts =
          llvm::dyn_cast_or_null<TypeSystemSwiftTypeRefForExpressions>(
              ts_sp.get())) {
    if (SwiftLanguageRuntime::GetManglingFlavor(
            for_type.GetMangledTypeName()) ==
        swift::Mangle::ManglingFlavor::Embedded) {
      if (auto *frame = exe_ctx.GetFramePtr()) {
        auto &sc = frame->GetSymbolContext(eSymbolContextModule);
        if (sc.module_sp) {
          auto ts_or_err =
              sc.module_sp->GetTypeSystemForLanguage(eLanguageTypeSwift);
          if (!ts_or_err)
            return ts_or_err.takeError();
          if (auto *tr_ts =
                  llvm::dyn_cast_or_null<TypeSystemSwift>(ts_or_err->get()))
            ts_sp = tr_ts->GetTypeSystemSwiftTypeRef();
        }
      }
    }
  }
  auto tr_ts = ts_sp->GetTypeSystemSwiftTypeRef();
  if (!tr_ts)
    return llvm::createStringError("no Swift typesystem");
  return tr_ts;
}

llvm::Expected<const swift::reflection::TypeInfo &>
SwiftLanguageRuntime::GetSwiftRuntimeTypeInfo(
    CompilerType type, ExecutionContextScope *exe_scope,
    swift::reflection::TypeRef const **out_tr) {
  Log *log(GetLog(LLDBLog::Types));
  if (log && log->GetVerbose())
    LLDB_LOG(log,
             "[SwiftLanguageRuntime::GetSwiftRuntimeTypeInfo] Getting "
             "type info for type: {0}",
             type.GetMangledTypeName());
  StackFrame *frame = nullptr;
  ExecutionContext exe_ctx;
  if (exe_scope) {
    frame = exe_scope->CalculateStackFrame().get();
    if (frame)
      frame->CalculateExecutionContext(exe_ctx);
  }
  auto ts_or_err = GetReflectionTypeSystem(type, exe_ctx);
  if (!ts_or_err)
    return ts_or_err.takeError();
  auto &ts = *ts_or_err->get();

  // Resolve all type aliases.
  type = ts.GetCanonicalType(type, &exe_ctx);
  if (!type)  {
    // FIXME: We could print a better error message if
    // GetCanonicalType() returned an Expected.
    return llvm::createStringError(
        "could not get canonical type (possibly due to unresolved typealias)");
  }

  // Resolve all generic type parameters in the type for the current
  // frame. Generic parameter binding has to happen in the scratch
  // context.
  if (frame) {
    frame->CalculateExecutionContext(exe_ctx);
    auto bound_type_or_err = BindGenericTypeParameters(*frame, type);
    if (!bound_type_or_err)
      return bound_type_or_err.takeError();
    type = *bound_type_or_err;
  }

  // BindGenericTypeParameters imports the type into the scratch
  // context, but we need to resolve (any DWARF links in) the typeref
  // in the original module.
  auto type_ref_or_err = GetTypeRef(type, &ts);
  if (!type_ref_or_err)
    return type_ref_or_err.takeError();

  if (out_tr)
    *out_tr = &*type_ref_or_err;

  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");

  // On remove connections downloading reflection metadata can be a bottleneck.
  auto flavor = GetManglingFlavor(type.GetMangledTypeName());
  static std::string g_debuginfo = "Loading debug info";
  static std::string g_reflection = "Loading reflection metadata";
  ProgressRAII progress(
      flavor == swift::Mangle::ManglingFlavor::Embedded ? g_debuginfo
                                                        : g_reflection,
      &GetProcess().GetTarget().GetDebugger(), *GetMemoryReader());
  LLDBTypeInfoProvider provider(*this, ts, flavor);
  return reflection_ctx->GetTypeInfo(type, &provider,
                                     ts.GetDescriptorFinder(exe_scope));
}

bool SwiftLanguageRuntime::IsStoredInlineInBuffer(CompilerType type) {
  auto type_info_or_err = GetSwiftRuntimeTypeInfo(type, nullptr);
  if (!type_info_or_err) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Types), type_info_or_err.takeError(), "{0}");
    return true;
  }

  // This must agree with TargetValueWitnessTable::isValueInline() in the
  // Swift runtime. A value buffer is NumWords_ValueBuffer pointers in size
  // and pointer-aligned.
  auto &type_info = *type_info_or_err;
  uint32_t ptr_size = GetProcess().GetAddressByteSize();
  return type_info.isBitwiseTakable() &&
         type_info.getSize() <= swift::NumWords_ValueBuffer * ptr_size &&
         type_info.getAlignment() <= ptr_size;
}

llvm::Error SwiftLanguageRuntime::FixupVariableLocation(Variable &variable,
                                                        Value &value) {
  // Report why the size of the variable's type is unknown, instead of
  // presenting a variable that has no readable value.
  if (CompilerType type = value.GetCompilerType())
    if (llvm::Expected<uint64_t> size = type.GetByteSize(&GetProcess()); !size)
      return size.takeError();

  // Resilient globals are stored in a fixed-size buffer. Values that don't
  // fit are boxed on the heap and the buffer holds a pointer to the box.
  if (value.GetValueType() != Value::ValueType::FileAddress)
    return llvm::Error::success();
  Type *type = variable.GetType();
  if (!type ||
      !type->GetForwardCompilerType()
           .GetTypeSystem()
           .isa_and_nonnull<TypeSystemSwift>() ||
      !TypePayloadSwift(type->GetPayload()).IsFixedValueBuffer() ||
      IsStoredInlineInBuffer(value.GetCompilerType()))
    return llvm::Error::success();

  SymbolContextScope *scs = variable.GetSymbolContextScope();
  ModuleSP module_sp = scs ? scs->CalculateSymbolContextModule() : nullptr;
  if (!module_sp)
    return llvm::createStringError("fixed-size buffer has no module");

  Address buffer(value.GetScalar().ULongLong(LLDB_INVALID_ADDRESS),
                 module_sp->GetSectionList());
  Process &process = GetProcess();
  Status error;
  lldb::addr_t box = process.GetTarget().ReadUnsignedIntegerFromMemory(
      buffer, process.GetAddressByteSize(), LLDB_INVALID_ADDRESS, error);
  if (error.Fail())
    return error.takeError();
  value.GetScalar() = box;
  value.SetValueType(Value::ValueType::LoadAddress);
  return llvm::Error::success();
}

llvm::Expected<CompilerType>
SwiftLanguageRuntime::ResolveTypeAlias(CompilerType alias) {
  using namespace swift::Demangle;
  Demangler dem;

  auto tss = alias.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!tss)
    return llvm::createStringError("not a Swift type");
  auto tr_ts = tss->GetTypeSystemSwiftTypeRef();
  if (!tr_ts)
    return llvm::createStringError("could not get typesystem");

  auto flavor = SwiftLanguageRuntime::GetManglingFlavor(alias.GetMangledTypeName());
  // Extract the mangling of the alias type's parent type and its
  // generic substitutions if any.
  auto mangled = alias.GetMangledTypeName().GetStringRef();
  NodePointer type = swift_demangle::GetDemangledType(dem, mangled);
  if (!type || type->getKind() != Node::Kind::TypeAlias ||
      type->getNumChildren() != 2)
    return llvm::createStringError("not a type alias");

  NodePointer alias_node = type->getChild(1);
  if (!alias_node || alias_node->getKind() != Node::Kind::Identifier ||
      !alias_node->hasText())
    return llvm::createStringError("type alias has no name");
  std::string member = alias_node->getText().str();

  NodePointer parent_node = type->getChild(0);
  if (!parent_node)
    return llvm::createStringError("top-level type alias");
  NodePointer subst_node = nullptr;

  switch (parent_node->getKind()) {
  case Node::Kind::Class:
  case Node::Kind::Structure:
  case Node::Kind::Enum:
    break;
    // For the lookup, get the unbound type.
  case Node::Kind::BoundGenericClass:
    subst_node =
        swift_demangle::ChildAtPath(parent_node, {Node::Kind::TypeList});
    parent_node = swift_demangle::ChildAtPath(
        parent_node, {Node::Kind::Type, Node::Kind::Class});
    break;
  case Node::Kind::BoundGenericStructure:
    subst_node =
        swift_demangle::ChildAtPath(parent_node, {Node::Kind::TypeList});
    parent_node = swift_demangle::ChildAtPath(
        parent_node, {Node::Kind::Type, Node::Kind::Structure});
    break;
  case Node::Kind::BoundGenericEnum:
    subst_node =
        swift_demangle::ChildAtPath(parent_node, {Node::Kind::TypeList});
    parent_node = swift_demangle::ChildAtPath(
        parent_node, {Node::Kind::Type, Node::Kind::Enum});
    break;
  default:
    return llvm::createStringError("unsupported parent kind");
  }
  if (!parent_node)
    return llvm::createStringError("unsupported generic parent kind");

  NodePointer global = dem.createNode(Node::Kind::Global);
  global->addChild(parent_node, dem);
  auto mangling = swift::Demangle::mangleNode(global);
  if (!mangling.isSuccess())
    return llvm::createStringError("mangling error");
  std::string in_type =
      swift::Demangle::dropSwiftManglingPrefix(mangling.result()).str();

  // `in_type` now holds the type alias' parent type.
  // `member` is the name of the type alias.
  // Scan through the witness tables of all of the parent's conformances.
  ThreadSafeReflectionContext reflection_ctx = GetReflectionContext();
  if (!reflection_ctx)
    return llvm::createStringError("no reflection context");

  // FIXME: The current implementation that loads all conformances
  // up-front creates too much small memory traffic during the
  // LookupTypeWitness step.
  if (!ModuleList::GetGlobalModuleListProperties().GetSwiftLoadConformances())
    return llvm::createStringError("conformance loading disabled in settings");

  for (const std::string &protocol : GetConformances(in_type)) {
    auto type_ref_or_err =
        reflection_ctx->LookupTypeWitness(in_type, member, protocol);
    if (!type_ref_or_err) {
      LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), type_ref_or_err.takeError(),
                      "{0}");
      continue;
    }
    const swift::reflection::TypeRef *type_ref = &*type_ref_or_err;

    // Success, we found an associated type in the conformance.  If
    // the parent type was generic, the type alias could point to a
    // type parameter. Reapply any substitutions from the parent type.
    if (subst_node) {
      swift::reflection::GenericArgumentMap substitutions;
      unsigned idx = 0;
      for (auto &child : *subst_node) {
        auto mangling = swift_demangle::GetMangledName(dem, child, flavor);
        if (!mangling.isSuccess())
          continue;
        auto type_ref_or_err = reflection_ctx->GetTypeRef(mangling.result());
        if (!type_ref_or_err) {
          LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), type_ref_or_err.takeError(),
                          "{0}");
          continue;
        }
        auto &type_ref = *type_ref_or_err;
        substitutions.insert({{0, idx++}, &type_ref});
      }
      auto type_ref_or_err = reflection_ctx->ApplySubstitutions(
          *type_ref, substitutions, flavor, tr_ts->GetDescriptorFinder());
      if (!type_ref_or_err) {
        LLDB_LOG_ERRORV(GetLog(LLDBLog::Types), type_ref_or_err.takeError(),
                        "{0}");
        continue;
      }
      type_ref = &*type_ref_or_err;
    }

    CompilerType resolved = GetTypeFromTypeRef(*tr_ts, type_ref, flavor);
    LLDB_LOG(GetLog(LLDBLog::Types),
             "Resolved type alias {0} = {1} using reflection metadata.",
             alias.GetMangledTypeName(), resolved.GetMangledTypeName());
    return resolved;
  }
  return llvm::createStringError("cannot resolve type alias via reflection");
}

llvm::Expected<uint64_t>
SwiftLanguageRuntime::GetBitSize(CompilerType type,
                                 ExecutionContextScope *exe_scope) {
  auto type_info_or_err = GetSwiftRuntimeTypeInfo(type, exe_scope);
  if (!type_info_or_err)
    return type_info_or_err.takeError();

  return type_info_or_err->getSize() * 8;
}

std::optional<uint64_t>
SwiftLanguageRuntime::GetByteStride(CompilerType type,
                                    ExecutionContextScope *exe_scope) {
  auto type_info_or_err = GetSwiftRuntimeTypeInfo(type, exe_scope);
  if (!type_info_or_err) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Types), type_info_or_err.takeError(), "{0}");
    return {};
  }

  return type_info_or_err->getStride();
}

std::optional<size_t>
SwiftLanguageRuntime::GetBitAlignment(CompilerType type,
                                      ExecutionContextScope *exe_scope) {
  auto type_info_or_err = GetSwiftRuntimeTypeInfo(type, exe_scope);
  if (!type_info_or_err) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Types), type_info_or_err.takeError(), "{0}");
    return {};
  }

  return type_info_or_err->getAlignment() * 8;
}

bool SwiftLanguageRuntime::IsAllowedRuntimeValue(ConstString name) {
  return name.GetStringRef() == "self";
}

bool SwiftLanguageRuntime::CouldHaveDynamicValue(ValueObject &in_value) {
  return ::CouldHaveDynamicValue(in_value);
}

/// Returns whether \p target is the Swift REPL.
static bool IsSwiftREPL(Target &target) {
  return target.GetDebugger().REPLIsActive() &&
         target.GetProcessLaunchInfo().GetArg0().ends_with("repl_swift");
}

bool SwiftLanguageRuntime::IsPreferredLanguageRuntimeFor(
    ValueObject &in_value) {
  // Resolve Objective-C objects in Swift code, including the Swift REPL, as
  // Swift objects.
  if (in_value.GetObjectRuntimeLanguage() != eLanguageTypeObjC)
    return false;
  ExecutionContext exe_ctx(in_value.GetExecutionContextRef());
  if (StackFrame *frame = exe_ctx.GetFramePtr())
    if (frame->GetLanguage().name == llvm::dwarf::DW_LNAME_Swift)
      return true;
  Target *target = exe_ctx.GetTargetPtr();
  return target && IsSwiftREPL(*target);
}

CompilerType
SwiftLanguageRuntime::GetConcreteType(ExecutionContextScope *exe_scope,
                                      ConstString abstract_type_name) {
  if (!exe_scope)
    return CompilerType();

  StackFrame *frame(exe_scope->CalculateStackFrame().get());
  if (!frame)
    return CompilerType();

  SwiftLanguageRuntime::MetadataPromiseSP promise_sp(
      GetPromiseForTypeNameAndFrame(abstract_type_name, frame));
  if (!promise_sp)
    return CompilerType();

  const SymbolContext &sc = frame->GetSymbolContext(eSymbolContextFunction);
  return promise_sp->FulfillTypePromise(sc);
}

} // namespace lldb_private
