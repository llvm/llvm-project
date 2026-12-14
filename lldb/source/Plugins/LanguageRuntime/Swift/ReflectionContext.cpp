//===-- ReflectionContext.cpp --------------------------------------------===//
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

#include "swift/RemoteInspection/ReflectionContext.h"
#include "Plugins/TypeSystem/Swift/TypeSystemSwiftTypeRef.h"
#include "ReflectionContextInterface.h"
#include "SwiftLanguageRuntime.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "swift/Demangling/Demangle.h"
#include "swift/RemoteInspection/DescriptorFinder.h"
#include "swift/RemoteInspection/TypeLowering.h"
#include "swift/RemoteInspection/TypeRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"

using namespace lldb;
using namespace lldb_private;

namespace {

/// The descriptor finder needs to be an instance variable of the
/// TypeRefBuilder, but we would still want to swap out the descriptor finder,
/// as they are tied to each type system typeref's symbol file. This class's
/// only purpose is to allow this swapping.
struct DescriptorFinderForwarder : public swift::reflection::DescriptorFinder {
  /// \param always_consult is used in embedded swift mode since it doesn't have
  /// reflection metadata.
  explicit DescriptorFinderForwarder(bool always_consult)
      : m_always_consult(always_consult) {}
  ~DescriptorFinderForwarder() override = default;

  std::unique_ptr<swift::reflection::BuiltinTypeDescriptorBase>
  getBuiltinTypeDescriptor(const swift::reflection::TypeRef *TR,
                           swift::Mangle::ManglingFlavor flavor) override {
    if (!m_descriptor_finders.empty() && m_descriptor_finders.back() &&
        shouldConsultDescriptorFinder())
      return m_descriptor_finders.back()->getBuiltinTypeDescriptor(TR, flavor);
    return nullptr;
  }

  std::unique_ptr<swift::reflection::FieldDescriptorBase>
  getFieldDescriptor(const swift::reflection::TypeRef *TR,
                     swift::Mangle::ManglingFlavor flavor) override {
    if (!m_descriptor_finders.empty() && m_descriptor_finders.back() &&
        shouldConsultDescriptorFinder())
      return m_descriptor_finders.back()->getFieldDescriptor(TR, flavor);
    return nullptr;
  }

  void PushExternalDescriptorFinder(
      swift::reflection::DescriptorFinder *descriptor_finder) {
    m_descriptor_finders.push_back(descriptor_finder);
  }

  void PopExternalDescriptorFinder() {
    assert(!m_descriptor_finders.empty() && "m_descriptor_finders is empty!");
    m_descriptor_finders.pop_back();
  }

  void SetImageAdded(bool image_added) {
    m_image_added |= image_added;
  }

private:
  bool shouldConsultDescriptorFinder() {
    // Embedded Swift never has reflection metadata for its types, so the
    // external descriptor finder is the only source of type information, and
    // the setting below has no say in the matter.
    if (m_always_consult)
      return true;

    switch (ModuleList::GetGlobalModuleListProperties()
                .GetSwiftEnableFullDwarfDebugging()) {
    case lldb_private::AutoBool::True:
      return true;
    case lldb_private::AutoBool::False:
      return false;
    case lldb_private::AutoBool::Auto:
      // Full DWARF debugging is auto-enabled if there is no reflection
      // metadata to read from.
      return !m_image_added;
    }
  }

  llvm::SmallVector<swift::reflection::DescriptorFinder *, 1>
      m_descriptor_finders;
  bool m_image_added = false;
  const bool m_always_consult;
};

/// An implementation of the generic ReflectionContextInterface that
/// is templatized on target pointer width and specialized to either
/// 32-bit or 64-bit pointers, with and without ObjC interoperability.
template <typename ReflectionContext, bool ObjCEnabled, unsigned PointerSize>
class TargetReflectionContext : public ReflectionContextInterface {
  /// A swift::reflection::ReflectionContext bound to a single mangling flavor,
  /// bundled with the descriptor finder forwarder that gates its DWARF
  /// fallback.
  struct Instance {
    Instance(std::shared_ptr<swift::reflection::MemoryReader> reader,
             SwiftMetadataCache *swift_metadata_cache,
             swift::Mangle::ManglingFlavor flavor)
        : m_forwader(flavor == swift::Mangle::ManglingFlavor::Embedded),
          m_reflection_ctx(reader, swift_metadata_cache, &m_forwader, flavor),
          m_type_converter(m_reflection_ctx.getBuilder().getTypeConverter()) {
      m_type_converter.enableErrorCache();
    }

    bool IsEmbedded() {
      return m_reflection_ctx.getBuilder().getManglingFlavor() ==
             swift::Mangle::ManglingFlavor::Embedded;
    }

    std::optional<uint32_t> AddImage(
        llvm::function_ref<std::pair<swift::remote::RemoteRef<void>, uint64_t>(
            swift::ReflectionSectionKind)>
            find_section,
        llvm::SmallVector<llvm::StringRef, 1> likely_module_names) {
      assert(!IsEmbedded() && "Embedded Swift has no reflection metadata");
      auto id = m_reflection_ctx.addImage(find_section, likely_module_names);
      m_forwader.SetImageAdded(id.has_value());
      return id;
    }

    std::optional<uint32_t>
    AddImage(swift::remote::RemoteAddress image_start,
             llvm::SmallVector<llvm::StringRef, 1> likely_module_names) {
      assert(!IsEmbedded() && "Embedded Swift has no reflection metadata");
      auto id = m_reflection_ctx.addImage(image_start, likely_module_names);
      m_forwader.SetImageAdded(id.has_value());
      return id;
    }

    /// Sets the descriptor finder, and on scope exit clears it out.
    auto PushDescriptorFinderAndPopOnExit(
        swift::reflection::DescriptorFinder *descriptor_finder) {
      m_forwader.PushExternalDescriptorFinder(descriptor_finder);
      return llvm::scope_exit(
          [this]() { m_forwader.PopExternalDescriptorFinder(); });
    }

    llvm::Expected<const swift::reflection::TypeRef &>
    GetTypeRef(swift::Demangle::Demangler &dem,
               swift::Demangle::NodePointer node) {
      auto type_ref_or_err = swift::Demangle::decodeMangledType(
          m_reflection_ctx.getBuilder(), node);
      if (type_ref_or_err.isError())
        return llvm::createStringError(
            type_ref_or_err.getError()->copyErrorString());
      auto *tr = type_ref_or_err.getType();
      if (!tr)
        return llvm::createStringError(
            "decoder returned nullptr typeref but no error");
      return *tr;
    }

    llvm::Expected<const swift::reflection::RecordTypeInfo &>
    GetClassInstanceTypeInfo(
        const swift::reflection::TypeRef &type_ref,
        swift::remote::TypeInfoProvider *provider,
        swift::reflection::DescriptorFinder *descriptor_finder) {
      auto on_exit = PushDescriptorFinderAndPopOnExit(descriptor_finder);
      auto start = m_reflection_ctx.computeUnalignedFieldStartOffset(&type_ref,
                                                                     provider);
      if (!start) {
        std::stringstream ss;
        type_ref.dump(ss);
        return llvm::createStringError(
            "Could not compute start field offset for typeref: " + ss.str());
      }

      auto *rti = m_type_converter.getClassInstanceTypeInfo(&type_ref, *start,
                                                            provider);
      if (!rti)
        return llvm::createStringError(m_type_converter.takeLastError());
      return *rti;
    }

    llvm::Expected<const swift::reflection::TypeInfo &> GetTypeInfoFromInstance(
        lldb::addr_t instance, swift::remote::TypeInfoProvider *provider,
        swift::reflection::DescriptorFinder *descriptor_finder) {
      assert(!IsEmbedded() &&
             "Embedded Swift has no runtime metadata records to read");
      auto on_exit = PushDescriptorFinderAndPopOnExit(descriptor_finder);
      auto *ti = m_reflection_ctx.getInstanceTypeInfo(
          swift::remote::RemoteAddress(
              instance, swift::remote::RemoteAddress::DefaultAddressSpace),
          provider);
      if (!ti)
        return llvm::createStringError("could not get instance type info");
      return *ti;
    }

    swift::reflection::MemoryReader &GetReader() {
      return m_reflection_ctx.getReader();
    }

    const swift::reflection::TypeRef *
    LookupSuperclass(const swift::reflection::TypeRef &tr,
                     swift::reflection::DescriptorFinder *descriptor_finder) {
      auto on_exit = PushDescriptorFinderAndPopOnExit(descriptor_finder);
      return m_reflection_ctx.getBuilder().lookupSuperclass(&tr);
    }

    bool ForEachSuperClassType(
        swift::remote::TypeInfoProvider *tip,
        swift::reflection::DescriptorFinder *descriptor_finder,
        const swift::reflection::TypeRef *tr,
        std::function<bool(SuperClassType)> fn) {
      // Guard against faulty self-referential metadata.
      unsigned limit = 256;
      while (tr && --limit) {
        if (fn({[=]() -> const swift::reflection::RecordTypeInfo * {
                  auto ti_or_err =
                      GetRecordTypeInfo(*tr, tip, descriptor_finder);
                  if (!ti_or_err) {
                    LLDB_LOG_ERRORV(GetLog(LLDBLog::Types),
                                    ti_or_err.takeError(),
                                    "ForEachSuperClassType: {0}");
                    return nullptr;
                  }
                  return &*ti_or_err;
                },
                [=]() -> const swift::reflection::TypeRef * { return tr; }}))
          return true;

        tr = LookupSuperclass(*tr, descriptor_finder);
      }
      return false;
    }

    bool ForEachSuperClassType(
        swift::remote::TypeInfoProvider *tip,
        swift::reflection::DescriptorFinder *descriptor_finder,
        lldb::addr_t pointer, std::function<bool(SuperClassType)> fn) {
      assert(!IsEmbedded() &&
             "Embedded Swift has no runtime metadata records to read");
      auto on_exit = PushDescriptorFinderAndPopOnExit(descriptor_finder);
      // Guard against faulty self-referential metadata.
      unsigned limit = 256;
      auto md_ptr = m_reflection_ctx.readMetadataFromInstance(
          swift::remote::RemoteAddress(
              pointer, swift::remote::RemoteAddress::DefaultAddressSpace));
      if (!md_ptr)
        return false;

      // Class object.
      while (md_ptr && *md_ptr && --limit) {
        // Reading metadata is potentially expensive since (in a remote
        // debugging scenario it may even incur network traffic) so we
        // just return closures that the caller can use to query details
        // if they need them.'
        auto metadata = *md_ptr;
        if (fn({[=]() -> const swift::reflection::RecordTypeInfo * {
                  auto *ti =
                      m_reflection_ctx.getMetadataTypeInfo(metadata, tip);
                  return llvm::dyn_cast_or_null<
                      swift::reflection::RecordTypeInfo>(ti);
                },
                [=]() -> const swift::reflection::TypeRef * {
                  return m_reflection_ctx.readTypeFromMetadata(metadata);
                }}))
          return true;

        // Continue with the base class.
        md_ptr = m_reflection_ctx.readSuperClassFromClassMetadata(metadata);
      }
      return false;
    }

    llvm::Expected<std::pair<const swift::reflection::TypeRef *,
                             swift::reflection::RemoteAddress>>
    ProjectExistentialAndUnwrapClass(
        swift::reflection::RemoteAddress existential_address,
        const swift::reflection::TypeRef &existential_tr,
        swift::reflection::DescriptorFinder *descriptor_finder) {
      assert(!IsEmbedded() &&
             "Embedded Swift has no runtime metadata records to read");
      auto on_exit = PushDescriptorFinderAndPopOnExit(descriptor_finder);
      auto result = m_reflection_ctx.projectExistentialAndUnwrapClass(
          existential_address, existential_tr);
      if (!result)
        return llvm::createStringError(
            "failed to project existential and unwrap class");
      return *result;
    }

    llvm::Expected<const swift::reflection::TypeRef &>
    LookupTypeWitness(const std::string &MangledTypeName,
                      const std::string &Member, StringRef Protocol) {
      assert(!IsEmbedded() &&
             "associated type records only exist in reflection metadata");
      if (auto *tr = m_type_converter.getBuilder().lookupTypeWitness(
              MangledTypeName, Member, Protocol))
        return *tr;
      return llvm::createStringError("could not lookup type witness");
    }

    swift::reflection::ConformanceCollectionResult GetAllConformances() {
      assert(!IsEmbedded() &&
             "conformance records only exist in reflection metadata");
      swift::reflection::TypeRefBuilder &b = m_type_converter.getBuilder();
      if (ObjCEnabled)
        return b.collectAllConformances<swift::WithObjCInterop, PointerSize>();
      return b.collectAllConformances<swift::NoObjCInterop, PointerSize>();
    }

    llvm::Expected<const swift::reflection::TypeRef &>
    ReadTypeFromMetadata(lldb::addr_t metadata_address,
                         swift::reflection::DescriptorFinder *descriptor_finder,
                         bool skip_artificial_subclasses) {
      assert(!IsEmbedded() &&
             "Embedded Swift has no runtime metadata records to read");
      auto on_exit = PushDescriptorFinderAndPopOnExit(descriptor_finder);
      if (auto *tr = m_reflection_ctx.readTypeFromMetadata(
              swift::remote::RemoteAddress(
                  metadata_address,
                  swift::remote::RemoteAddress::DefaultAddressSpace),
              skip_artificial_subclasses))
        return *tr;
      return llvm::createStringError("could not read type from metadata");
    }

    llvm::Expected<const swift::reflection::TypeRef &>
    ReadTypeFromInstance(lldb::addr_t instance_address,
                         swift::reflection::DescriptorFinder *descriptor_finder,
                         bool skip_artificial_subclasses) {
      assert(!IsEmbedded() &&
             "Embedded Swift has no runtime metadata records to read");
      auto on_exit = PushDescriptorFinderAndPopOnExit(descriptor_finder);
      auto metadata_address = m_reflection_ctx.readMetadataFromInstance(
          swift::remote::RemoteAddress(
              instance_address,
              swift::remote::RemoteAddress::DefaultAddressSpace));
      if (!metadata_address)
        return llvm::createStringError(
            llvm::formatv("could not read heap metadata for object at {0:x}",
                          instance_address));

      if (auto *tr = m_reflection_ctx.readTypeFromMetadata(
              *metadata_address, skip_artificial_subclasses))
        return *tr;
      return llvm::createStringError("could not read type from metadata");
    }

    std::optional<swift::remote::RemoteAbsolutePointer>
    ReadPointer(lldb::addr_t instance_address) {
      return m_reflection_ctx.readPointer(swift::remote::RemoteAddress(
          instance_address, swift::remote::RemoteAddress::DefaultAddressSpace));
    }

    std::optional<swift::remote::RemoteExistential>
    ReadMetadataAndValueOpaqueExistential(lldb::addr_t existential_address) {
      return m_reflection_ctx.readMetadataAndValueOpaqueExistential(
          swift::remote::RemoteAddress(
              existential_address,
              swift::remote::RemoteAddress::DefaultAddressSpace));
    }

    std::optional<bool> IsValueInlinedInExistentialContainer(
        swift::remote::RemoteAddress existential_address) {
      return m_reflection_ctx.isValueInlinedInExistentialContainer(
          existential_address);
    }

    llvm::Expected<const swift::reflection::TypeRef &>
    ApplySubstitutions(const swift::reflection::TypeRef &type_ref,
                       swift::reflection::GenericArgumentMap substitutions,
                       swift::reflection::DescriptorFinder *descriptor_finder) {
      auto on_exit = PushDescriptorFinderAndPopOnExit(descriptor_finder);
      if (auto *tr =
              type_ref.subst(m_reflection_ctx.getBuilder(), substitutions))
        return *tr;
      return llvm::createStringError("failed to apply substitutions");
    }

    swift::remote::RemoteAbsolutePointer
    StripSignedPointer(swift::remote::RemoteAbsolutePointer pointer) {
      return m_reflection_ctx.stripSignedPointer(pointer);
    }

    llvm::Expected<AsyncTaskInfo> asyncTaskInfo(lldb::addr_t AsyncTaskPtr,
                                                unsigned ChildTaskLimit,
                                                unsigned AsyncBacktraceLimit) {
      auto [error, task_info] = m_reflection_ctx.asyncTaskInfo(
          swift::remote::RemoteAddress(
              AsyncTaskPtr, swift::remote::RemoteAddress::DefaultAddressSpace),
          ChildTaskLimit, AsyncBacktraceLimit);
      if (error)
        return llvm::createStringError(*error);

      AsyncTaskInfo result;
      result.taskAddr = AsyncTaskPtr;
      result.isChildTask = task_info.IsChildTask;
      result.isFuture = task_info.IsFuture;
      result.isGroupChildTask = task_info.IsGroupChildTask;
      result.isAsyncLetTask = task_info.IsAsyncLetTask;
      result.isCancelled = task_info.IsCancelled;
      result.isStatusRecordLocked = task_info.IsStatusRecordLocked;
      result.isEscalated = task_info.IsEscalated;
      result.hasIsRunning = task_info.HasIsRunning;
      result.isRunning = task_info.IsRunning;
      result.isEnqueued = task_info.IsEnqueued;
      result.isComplete = task_info.IsComplete;
      result.isSuspended = task_info.IsSuspended;
      result.id = task_info.Id;
      result.kind = task_info.Kind;
      result.enqueuePriority = task_info.EnqueuePriority;
      result.resumeAsyncContext = task_info.ResumeAsyncContext;
      result.runJob = task_info.RunJob;
      result.parentTask = task_info.ParentTask;
      result.registryNext = task_info.RegistryNext;
      for (auto child : task_info.ChildTasks)
        result.childTasks.push_back(child);
      for (auto waiting : task_info.WaitingTasks)
        result.waitingTasks.push_back(waiting);
      for (auto pc : task_info.AsyncBacktraceFrames)
        result.asyncBacktracePcs.push_back(pc);
      return result;
    }

    /// Return a description of the layout of the record (classes, structs and
    /// tuples) type given its typeref.
    llvm::Expected<const swift::reflection::RecordTypeInfo &>
    GetRecordTypeInfo(const swift::reflection::TypeRef &type_ref,
                      swift::remote::TypeInfoProvider *tip,
                      swift::reflection::DescriptorFinder *descriptor_finder) {
      auto type_info_or_err =
          GetTypeInfoFromTypeRef(type_ref, tip, descriptor_finder);
      if (!type_info_or_err)
        return type_info_or_err.takeError();
      auto *type_info = &*type_info_or_err;
      if (auto record_type_info =
              llvm::dyn_cast_or_null<swift::reflection::RecordTypeInfo>(
                  type_info))
        return *record_type_info;
      if (llvm::isa_and_nonnull<swift::reflection::ReferenceTypeInfo>(
              type_info))
        return GetClassInstanceTypeInfo(type_ref, tip, descriptor_finder);
      std::stringstream ss;
      type_ref.dump(ss);
      return llvm::createStringError(
          "Could not get record type info for typeref: " + ss.str());
    }

    llvm::Expected<const swift::reflection::TypeInfo &> GetTypeInfoFromTypeRef(
        const swift::reflection::TypeRef &type_ref,
        swift::remote::TypeInfoProvider *provider,
        swift::reflection::DescriptorFinder *descriptor_finder) {
      auto on_exit = PushDescriptorFinderAndPopOnExit(descriptor_finder);

      Log *log(GetLog(LLDBLog::Types));
      if (log && log->GetVerbose()) {
        std::stringstream ss;
        type_ref.dump(ss);
        LLDB_LOG(log,
                 "[TargetReflectionContext[{0:x}]::getTypeInfo] Getting type "
                 "info for typeref {1}",
                 provider ? provider->getId() : 0, ss.str());
      }

      auto type_info_or_err = m_reflection_ctx.getTypeInfo(type_ref, provider);
      if (!type_info_or_err)
        return llvm::joinErrors(
            llvm::createStringError(
                "Could not find reflection metadata for type"),
            type_info_or_err.takeError());

      if (log && log->GetVerbose()) {
        std::stringstream ss;
        type_info_or_err->dump(ss);
        LLDB_LOG(log,
                 "[TargetReflectionContext::getTypeInfo] Found type info {0}",
                 ss.str());
      }
      return *type_info_or_err;
    }

  private:
    DescriptorFinderForwarder m_forwader;
    ReflectionContext m_reflection_ctx;
    swift::reflection::TypeConverter &m_type_converter;
  };

  std::shared_ptr<swift::reflection::MemoryReader> m_reader;
  SwiftMetadataCache *m_swift_metadata_cache;

  /// The context for the regular (`$s`) mangling flavor. It reads either 
  // reflection metadata or DWARF.
  std::unique_ptr<Instance> m_regular;
  /// The context for the Embedded Swift (`$e`) mangling flavor. Embedded Swift
  /// has no reflection metadata for its own types, so this one always consults
  /// DWARF.
  std::unique_ptr<Instance> m_embedded;

  Instance &Get(std::unique_ptr<Instance> &instance,
                swift::Mangle::ManglingFlavor flavor) {
    if (!instance) {
      // Only the regular context gets the metadata cache.
      auto *cache = flavor == swift::Mangle::ManglingFlavor::Embedded
                        ? nullptr
                        : m_swift_metadata_cache;
      instance = std::make_unique<Instance>(m_reader, cache, flavor);
    }
    return *instance;
  }

  /// The context that owns the types of \p flavor. Used by the entry points
  /// that both flavors can answer.
  Instance &Get(swift::Mangle::ManglingFlavor flavor) {
    if (flavor == swift::Mangle::ManglingFlavor::Embedded)
      return GetEmbedded();
    return GetRegular();
  }

  Instance &GetEmbedded() {
    return Get(m_embedded, swift::Mangle::ManglingFlavor::Embedded);
  }

  /// The regular Swift context. Used by the entry points that only regular
  /// Swift can answer -- those that need reflection metadata or runtime
  /// metadata records -- and by those that don't depend on the flavor at all.
  Instance &GetRegular() {
    return Get(m_regular, swift::Mangle::ManglingFlavor::Default);
  }

#ifndef NDEBUG
  // Used to validate whether type infos computed by reflection metadata vs
  // DWARF match.
  std::unique_ptr<TargetReflectionContext> m_reflection_only;
  std::unique_ptr<TargetReflectionContext> m_dwarf_only;

  /// Consumes the error of a failed result.
  template <typename ExpectedTI>
  static std::string DescribeShadowResult(ExpectedTI &result) {
    if (!result)
      return "error: " + llvm::toString(result.takeError()) + "\n";
    std::stringstream ss;
    result->dump(ss);
    return ss.str();
  }

  /// Consumes the errors of both shadow results.
  template <typename ExpectedTI>
  static void ReportShadowComparison(llvm::StringRef name, ExpectedTI &refl,
                                     ExpectedTI &dwarf) {
    bool differ = static_cast<bool>(refl) != static_cast<bool>(dwarf) ||
                  (refl && dwarf && !refl->Equals(*dwarf));
    if (!differ) {
      if (!refl)
        llvm::consumeError(refl.takeError());
      if (!dwarf)
        llvm::consumeError(dwarf.takeError());
      return;
    }
    std::string message =
        llvm::formatv("reflection metadata and DWARF disagree on the layout of "
                      "{0}\nreflection:\n{1}DWARF:\n{2}",
                      name, DescribeShadowResult(refl),
                      DescribeShadowResult(dwarf))
            .str();
    LLDB_LOG(GetLog(LLDBLog::Types), "{0}", message);
    if (TestingProperties::GetGlobalTestingProperties()
            .GetSwiftValidateTypeSystemDWARF() == eSwiftDWARFValidationAssert) {
      llvm::errs() << message;
      assert(false &&
             "reflection metadata and DWARF disagree on a Swift type's layout");
    }
  }

  /// A TypeRef belongs to the builder that created it, so rebuild it in the
  /// shadow's builder.
  llvm::Expected<const swift::reflection::RecordTypeInfo &>
  ClassInstanceOnShadow(
      TargetReflectionContext &shadow,
      const swift::reflection::TypeRef &type_ref,
      swift::remote::TypeInfoProvider *provider,
      swift::Mangle::ManglingFlavor flavor,
      swift::reflection::DescriptorFinder *descriptor_finder) {
    swift::Demangle::Demangler dem;
    auto tr_or_err =
        shadow.GetTypeRef(dem, type_ref.getDemangling(dem), flavor);
    if (!tr_or_err)
      return tr_or_err.takeError();
    return shadow.GetClassInstanceTypeInfo(*tr_or_err, provider, flavor,
                                           descriptor_finder);
  }

  void CompareShadowsForType(CompilerType type,
                             swift::remote::TypeInfoProvider *provider,
                             swift::reflection::DescriptorFinder *df) {
    auto refl = m_reflection_only->GetTypeInfo(type, provider, nullptr);
    auto dwarf = m_dwarf_only->GetTypeInfo(type, provider, df);
    ReportShadowComparison(type.GetMangledTypeName().GetStringRef(), refl,
                           dwarf);
  }

  void
  CompareShadowsForClassInstance(const swift::reflection::TypeRef &type_ref,
                                 swift::remote::TypeInfoProvider *provider,
                                 swift::Mangle::ManglingFlavor flavor,
                                 swift::reflection::DescriptorFinder *df) {
    auto refl = ClassInstanceOnShadow(*m_reflection_only, type_ref, provider,
                                      flavor, nullptr);
    auto dwarf =
        ClassInstanceOnShadow(*m_dwarf_only, type_ref, provider, flavor, df);
    swift::Demangle::Demangler dem;
    ReportShadowComparison(type_ref.mangle(dem, flavor).value_or("<unknown>"),
                           refl, dwarf);
  }
#endif // !NDEBUG

public:
  TargetReflectionContext(
      std::shared_ptr<swift::reflection::MemoryReader> reader,
      SwiftMetadataCache *swift_metadata_cache, bool is_shadow = false)
      : m_reader(std::move(reader)),
        m_swift_metadata_cache(swift_metadata_cache) {
#ifndef NDEBUG
    if (!is_shadow && TestingProperties::GetGlobalTestingProperties()
                              .GetSwiftValidateTypeSystemDWARF() !=
                          eSwiftDWARFValidationOff) {
      m_reflection_only = std::make_unique<TargetReflectionContext>(
          m_reader, swift_metadata_cache, /*is_shadow=*/true);
      m_dwarf_only = std::make_unique<TargetReflectionContext>(
          m_reader, swift_metadata_cache, /*is_shadow=*/true);
    }
#endif
  }

  /// Register an image's reflection metadata.
  std::optional<uint32_t> AddImage(
      llvm::function_ref<std::pair<swift::remote::RemoteRef<void>, uint64_t>(
          swift::ReflectionSectionKind)>
          find_section,
      llvm::SmallVector<llvm::StringRef, 1> likely_module_names) override {
    auto id = GetRegular().AddImage(find_section, likely_module_names);
#ifndef NDEBUG
    if (m_reflection_only)
      m_reflection_only->AddImage(find_section, likely_module_names);
#endif
    return id;
  }

  std::optional<uint32_t>
  AddImage(swift::remote::RemoteAddress image_start,
           llvm::SmallVector<llvm::StringRef, 1> likely_module_names) override {
    auto id = GetRegular().AddImage(image_start, likely_module_names);
#ifndef NDEBUG
    if (m_reflection_only)
      m_reflection_only->AddImage(image_start, likely_module_names);
#endif
    return id;
  }

  llvm::Expected<const swift::reflection::TypeRef &>
  GetTypeRef(StringRef mangled_type_name) override {
    swift::Demangle::Demangler dem;
    swift::Demangle::NodePointer node = dem.demangleSymbol(mangled_type_name);
    return GetTypeRef(
        dem, node, SwiftLanguageRuntime::GetManglingFlavor(mangled_type_name));
  }

  llvm::Expected<const swift::reflection::TypeRef &>
  GetTypeRef(swift::Demangle::Demangler &dem, swift::Demangle::NodePointer node,
             swift::Mangle::ManglingFlavor flavor) override {
    return Get(flavor).GetTypeRef(dem, node);
  }

  llvm::Expected<const swift::reflection::RecordTypeInfo &>
  GetClassInstanceTypeInfo(
      const swift::reflection::TypeRef &type_ref,
      swift::remote::TypeInfoProvider *provider,
      swift::Mangle::ManglingFlavor flavor,
      swift::reflection::DescriptorFinder *descriptor_finder) override {
    auto result = Get(flavor).GetClassInstanceTypeInfo(type_ref, provider,
                                                       descriptor_finder);
#ifndef NDEBUG
    if (m_reflection_only && m_dwarf_only)
      CompareShadowsForClassInstance(type_ref, provider, flavor,
                                     descriptor_finder);
#endif
    return result;
  }

  llvm::Expected<const swift::reflection::TypeInfo &>
  GetTypeInfo(CompilerType type, swift::remote::TypeInfoProvider *provider,
              swift::reflection::DescriptorFinder *descriptor_finder) override {
    auto flavor = SwiftLanguageRuntime::GetManglingFlavor(
        type.GetMangledTypeName().GetStringRef());
    auto type_ref_or_err = GetCanonicalTypeRef(type);
    if (!type_ref_or_err)
      return type_ref_or_err.takeError();
    auto result = Get(flavor).GetTypeInfoFromTypeRef(*type_ref_or_err, provider,
                                                     descriptor_finder);
#ifndef NDEBUG
    if (m_reflection_only && m_dwarf_only)
      CompareShadowsForType(type, provider, descriptor_finder);
#endif
    return result;
  }

  llvm::Expected<const swift::reflection::TypeInfo &> GetTypeInfoFromInstance(
      lldb::addr_t instance, swift::remote::TypeInfoProvider *provider,
      swift::reflection::DescriptorFinder *descriptor_finder) override {
    return GetRegular().GetTypeInfoFromInstance(instance, provider,
                                                descriptor_finder);
  }

  swift::reflection::MemoryReader &GetReader() override {
    // Both contexts share the same memory reader.
    return GetRegular().GetReader();
  }

  const swift::reflection::TypeRef *LookupSuperclass(
      const swift::reflection::TypeRef &tr,
      swift::Mangle::ManglingFlavor flavor,
      swift::reflection::DescriptorFinder *descriptor_finder) override {
    return Get(flavor).LookupSuperclass(tr, descriptor_finder);
  }

  bool
  ForEachSuperClassType(swift::remote::TypeInfoProvider *tip,
                        swift::Mangle::ManglingFlavor flavor,
                        swift::reflection::DescriptorFinder *descriptor_finder,
                        const swift::reflection::TypeRef *tr,
                        std::function<bool(SuperClassType)> fn) override {
    return Get(flavor).ForEachSuperClassType(tip, descriptor_finder, tr, fn);
  }

  bool
  ForEachSuperClassType(swift::remote::TypeInfoProvider *tip,
                        swift::reflection::DescriptorFinder *descriptor_finder,
                        lldb::addr_t pointer,
                        std::function<bool(SuperClassType)> fn) override {
    return GetRegular().ForEachSuperClassType(tip, descriptor_finder, pointer,
                                              fn);
  }

  llvm::Expected<std::pair<const swift::reflection::TypeRef *,
                           swift::reflection::RemoteAddress>>
  ProjectExistentialAndUnwrapClass(
      swift::reflection::RemoteAddress existential_address,
      CompilerType existential_type,
      swift::reflection::DescriptorFinder *descriptor_finder) override {
    assert(SwiftLanguageRuntime::GetManglingFlavor(
               existential_type.GetMangledTypeName().GetStringRef()) !=
               swift::Mangle::ManglingFlavor::Embedded &&
           "embedded existentials are resolved from metadata symbols instead");
    auto type_ref_or_err = GetCanonicalTypeRef(existential_type);
    if (!type_ref_or_err)
      return type_ref_or_err.takeError();
    return GetRegular().ProjectExistentialAndUnwrapClass(
        existential_address, *type_ref_or_err, descriptor_finder);
  }

  llvm::Expected<const swift::reflection::TypeRef &>
  LookupTypeWitness(const std::string &MangledTypeName,
                    const std::string &Member, StringRef Protocol) override {
    return GetRegular().LookupTypeWitness(MangledTypeName, Member, Protocol);
  }

  swift::reflection::ConformanceCollectionResult GetAllConformances() override {
    // Conformance records live in reflection metadata; DWARF has none.
    return GetRegular().GetAllConformances();
  }

  llvm::Expected<const swift::reflection::TypeRef &>
  ReadTypeFromMetadata(lldb::addr_t metadata_address,
                       swift::reflection::DescriptorFinder *descriptor_finder,
                       bool skip_artificial_subclasses) override {
    return GetRegular().ReadTypeFromMetadata(
        metadata_address, descriptor_finder, skip_artificial_subclasses);
  }

  llvm::Expected<const swift::reflection::TypeRef &>
  ReadTypeFromInstance(lldb::addr_t instance_address,
                       swift::reflection::DescriptorFinder *descriptor_finder,
                       bool skip_artificial_subclasses) override {
    return GetRegular().ReadTypeFromInstance(
        instance_address, descriptor_finder, skip_artificial_subclasses);
  }

  std::optional<swift::remote::RemoteAbsolutePointer>
  ReadPointer(lldb::addr_t instance_address) override {
    // A plain pointer read: it goes through the shared MemoryReader and
    // touches neither metadata nor a TypeRefBuilder.
    return GetRegular().ReadPointer(instance_address);
  }

  std::optional<swift::remote::RemoteExistential>
  ReadMetadataAndValueOpaqueExistential(
      lldb::addr_t existential_address,
      swift::Mangle::ManglingFlavor flavor) override {
    return Get(flavor).ReadMetadataAndValueOpaqueExistential(
        existential_address);
  }

  std::optional<bool> IsValueInlinedInExistentialContainer(
      swift::remote::RemoteAddress existential_address,
      swift::Mangle::ManglingFlavor flavor) override {
    return Get(flavor).IsValueInlinedInExistentialContainer(
        existential_address);
  }

  llvm::Expected<const swift::reflection::TypeRef &> ApplySubstitutions(
      const swift::reflection::TypeRef &type_ref,
      swift::reflection::GenericArgumentMap substitutions,
      swift::Mangle::ManglingFlavor flavor,
      swift::reflection::DescriptorFinder *descriptor_finder) override {
    return Get(flavor).ApplySubstitutions(type_ref, substitutions,
                                          descriptor_finder);
  }

  swift::remote::RemoteAbsolutePointer
  StripSignedPointer(swift::remote::RemoteAbsolutePointer pointer) override {
    // Stripping a pointer's signature touches no per-flavor state.
    return GetRegular().StripSignedPointer(pointer);
  }

  llvm::Expected<AsyncTaskInfo>
  asyncTaskInfo(lldb::addr_t AsyncTaskPtr, unsigned ChildTaskLimit,
                unsigned AsyncBacktraceLimit) override {
    // Only reads the concurrency runtime's task structs; no metadata records
    // and no TypeRefBuilder are involved.
    return GetRegular().asyncTaskInfo(AsyncTaskPtr, ChildTaskLimit,
                                      AsyncBacktraceLimit);
  }
};
} // namespace

namespace lldb_private {
std::unique_ptr<ReflectionContextInterface>
ReflectionContextInterface::CreateReflectionContext(
    uint8_t ptr_size, std::shared_ptr<swift::remote::MemoryReader> reader,
    bool ObjCInterop, SwiftMetadataCache *swift_metadata_cache) {
  using ReflectionContext32ObjCInterop = TargetReflectionContext<
      swift::reflection::ReflectionContext<
          swift::External<swift::WithObjCInterop<swift::RuntimeTarget<4>>>>,
      true, 4>;
  using ReflectionContext32NoObjCInterop = TargetReflectionContext<
      swift::reflection::ReflectionContext<
          swift::External<swift::NoObjCInterop<swift::RuntimeTarget<4>>>>,
      false, 4>;
  using ReflectionContext64ObjCInterop = TargetReflectionContext<
      swift::reflection::ReflectionContext<
          swift::External<swift::WithObjCInterop<swift::RuntimeTarget<8>>>>,
      true, 8>;
  using ReflectionContext64NoObjCInterop = TargetReflectionContext<
      swift::reflection::ReflectionContext<
          swift::External<swift::NoObjCInterop<swift::RuntimeTarget<8>>>>,
      false, 8>;
  if (ptr_size == 4) {
    if (ObjCInterop)
      return std::make_unique<ReflectionContext32ObjCInterop>(
          reader, swift_metadata_cache);
    return std::make_unique<ReflectionContext32NoObjCInterop>(
        reader, swift_metadata_cache);
  }
  if (ptr_size == 8) {
    if (ObjCInterop)
      return std::make_unique<ReflectionContext64ObjCInterop>(
          reader, swift_metadata_cache);
    return std::make_unique<ReflectionContext64NoObjCInterop>(
        reader, swift_metadata_cache);
  }
  return {};
}

llvm::Expected<const swift::reflection::TypeRef &>
ReflectionContextInterface::GetCanonicalTypeRef(CompilerType type) {
  auto tss = type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>();
  if (!tss)
    return llvm::createStringError("not a Swift type");
  auto tr_ts = tss->GetTypeSystemSwiftTypeRef();
  if (!tr_ts)
    return llvm::createStringError("no TypeSystemSwiftTypeRef");

  ConstString mangled_name = type.GetMangledTypeName();
  swift::Demangle::Demangler dem;
  swift::Demangle::NodePointer node =
      tr_ts->GetCanonicalDemangleTree(dem, mangled_name);
  if (!node)
    return llvm::createStringError("could not canonically demangle type");

  auto flavor =
      SwiftLanguageRuntime::GetManglingFlavor(mangled_name.GetStringRef());
  return GetTypeRef(dem, tr_ts->RemoveMarkerProtocols(dem, node, flavor),
                    flavor);
}

} // namespace lldb_private
