//===-- Target.h ------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TARGET_TARGET_H
#define LLDB_TARGET_TARGET_H

#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "lldb/Breakpoint/BreakpointList.h"
#include "lldb/Breakpoint/BreakpointName.h"
#include "lldb/Breakpoint/WatchpointList.h"
#include "lldb/Core/Address.h"
#include "lldb/Core/Architecture.h"
#include "lldb/Core/Disassembler.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Core/StructuredDataImpl.h"
#include "lldb/Core/UserSettingsController.h"
#include "lldb/Expression/Expression.h"
#include "lldb/Host/ProcessLaunchInfo.h"
#include "lldb/Interpreter/OptionValueBoolean.h"
#include "lldb/Interpreter/OptionValueEnumeration.h"
#include "lldb/Interpreter/OptionValueFileSpec.h"
#include "lldb/Symbol/SymbolContext.h"
#include "lldb/Symbol/TypeSystem.h"
#include "lldb/Target/ABI.h"
#include "lldb/Target/ExecutionContextScope.h"
#include "lldb/Target/PathMappingList.h"
#include "lldb/Target/SectionLoadHistory.h"
#include "lldb/Target/Statistics.h"
#include "lldb/Target/SyntheticFrameProvider.h"
#include "lldb/Target/TargetAPIMutex.h"
#include "lldb/Target/ThreadSpec.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/Args.h"
#include "lldb/Utility/Broadcaster.h"
#include "lldb/Utility/LLDBAssert.h"
#include "lldb/Utility/RealpathPrefixes.h"
#include "lldb/Utility/ScriptedMetadata.h"
#include "lldb/Utility/Stream.h"
#include "lldb/Utility/StructuredData.h"
#include "lldb/Utility/Timeout.h"
#include "lldb/Utility/UUID.h"
#include "lldb/lldb-public.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>

namespace lldb_private {

class ClangModulesDeclVendor;

OptionEnumValues GetDynamicValueTypes();

enum InlineStrategy {
  eInlineBreakpointsNever = 0,
  eInlineBreakpointsHeaders,
  eInlineBreakpointsAlways
};

enum LoadScriptFromSymFile {
  eLoadScriptFromSymFileTrue,
  eLoadScriptFromSymFileFalse,
  eLoadScriptFromSymFileWarn,
  eLoadScriptFromSymFileTrusted,
};

enum LoadCWDlldbinitFile {
  eLoadCWDlldbinitTrue,
  eLoadCWDlldbinitFalse,
  eLoadCWDlldbinitWarn
};

enum ImportStdModule {
  eImportStdModuleFalse,
  eImportStdModuleFallback,
  eImportStdModuleTrue,
};

enum DynamicClassInfoHelper {
  eDynamicClassInfoHelperAuto,
  eDynamicClassInfoHelperRealizedClassesStruct,
  eDynamicClassInfoHelperCopyRealizedClassList,
  eDynamicClassInfoHelperGetRealizedClassList,
};

class TargetExperimentalProperties : public Properties {
public:
  TargetExperimentalProperties();
};

class TargetProperties : public Properties {
public:
  TargetProperties(Target *target);

  ~TargetProperties() override;

  ArchSpec GetDefaultArchitecture() const;

  void SetDefaultArchitecture(const ArchSpec &arch);

  bool GetMoveToNearestCode() const;

  lldb::DynamicValueType GetPreferDynamicValue() const;

  bool SetPreferDynamicValue(lldb::DynamicValueType d);

  bool GetPreloadSymbols() const;

  void SetPreloadSymbols(bool b);

  bool GetDisableASLR() const;

  void SetDisableASLR(bool b);

  bool GetInheritTCC() const;

  void SetInheritTCC(bool b);

  bool GetDetachOnError() const;

  void SetDetachOnError(bool b);

  bool GetDisableSTDIO() const;

  void SetDisableSTDIO(bool b);

  llvm::StringRef GetLaunchWorkingDirectory() const;

  bool GetParallelModuleLoad() const;

  const char *GetDisassemblyFlavor() const;

  const char *GetDisassemblyCPU() const;

  const char *GetDisassemblyFeatures() const;

  InlineStrategy GetInlineStrategy() const;

  RealpathPrefixes GetSourceRealpathPrefixes() const;

  llvm::StringRef GetArg0() const;

  void SetArg0(llvm::StringRef arg);

  bool GetRunArguments(Args &args) const;

  void SetRunArguments(const Args &args);

  // Get the whole environment including the platform inherited environment and
  // the target specific environment, excluding the unset environment variables.
  Environment GetEnvironment() const;
  // Get the platform inherited environment, excluding the unset environment
  // variables.
  Environment GetInheritedEnvironment() const;
  // Get the target specific environment only, without the platform inherited
  // environment.
  Environment GetTargetEnvironment() const;
  // Set the target specific environment.
  void SetEnvironment(Environment env);

  bool GetSkipPrologue() const;

  PathMappingList &GetSourcePathMap() const;

  PathMappingList &GetObjectPathMap() const;

  bool GetAutoSourceMapRelative() const;

  FileSpecList GetExecutableSearchPaths();

  void AppendExecutableSearchPaths(const FileSpec &);

  FileSpec &GetSDKPath();

  FileSpecList GetDebugFileSearchPaths();

  FileSpecList GetClangModuleSearchPaths();

  // BEGIN SWIFT  
  FileSpecList GetSwiftFrameworkSearchPaths();

  FileSpecList GetSwiftModuleSearchPaths();

  llvm::StringRef GetSwiftExtraClangFlags() const;

  llvm::StringRef GetSwiftClangOverrideOptions() const;

  bool GetSwiftReadMetadataFromFileCache() const;

  bool GetSwiftUseReflectionSymbols() const;
  
  bool GetSwiftReadMetadataFromDSYM() const;

  bool GetSwiftDiscoverImplicitSearchPaths() const;

  bool GetSwiftEnableBareSlashRegex() const;

  bool GetSwiftAllowExplicitModules() const;

  bool GetSwiftAllowImplicitModules() const;

  void SetSwiftAllowImplicitModules(bool) const;

  bool GetSwiftAllowImplicitModuleLoader() const;

  void SetSwiftAllowImplicitModuleLoader(bool) const;

  AutoBool GetSwiftPCMValidation() const;

  bool GetSwiftUseTasksPlugin() const;

  bool GetSwiftCacheTaskPointerLocation() const;

  Args GetSwiftPluginServerForPath() const;

  bool GetSwiftAutoImportFrameworks() const;

  bool GetSwiftUseContextFreePrintObject() const;

  bool GetEnableAutoImportClangModules() const;

  bool GetUseAllCompilerFlags() const;

  void SetUseAllCompilerFlags(bool b);
  // END SWIFT  

  ImportStdModule GetImportStdModule() const;

  DynamicClassInfoHelper GetDynamicClassInfoHelper() const;

  bool GetEnableAutoApplyFixIts() const;

  uint64_t GetNumberOfRetriesWithFixits() const;

  bool GetEnableNotifyAboutFixIts() const;

  FileSpec GetSaveJITObjectsDir() const;

  bool GetEnableSyntheticValue() const;

  bool ShowHexVariableValuesWithLeadingZeroes() const;

  uint32_t GetMaxZeroPaddingInFloatFormat() const;

  uint32_t GetMaximumNumberOfChildrenToDisplay() const;

  /// Get the max depth value, augmented with a bool to indicate whether the
  /// depth is the default.
  ///
  /// When the user has customized the max depth, the bool will be false.
  ///
  /// \returns the max depth, and true if the max depth is the system default,
  /// otherwise false.
  std::pair<uint32_t, bool> GetMaximumDepthOfChildrenToDisplay() const;

  uint32_t GetMaximumSizeOfStringSummary() const;

  uint32_t GetMaximumMemReadSize() const;

  FileSpec GetStandardInputPath() const;
  FileSpec GetStandardErrorPath() const;
  FileSpec GetStandardOutputPath() const;

  void SetStandardInputPath(llvm::StringRef path);
  void SetStandardOutputPath(llvm::StringRef path);
  void SetStandardErrorPath(llvm::StringRef path);

  void SetStandardInputPath(const char *path) = delete;
  void SetStandardOutputPath(const char *path) = delete;
  void SetStandardErrorPath(const char *path) = delete;

  bool GetBreakpointsConsultPlatformAvoidList();

  SourceLanguage GetLanguage() const;

  llvm::StringRef GetExpressionPrefixContents();

  uint64_t GetExprErrorLimit() const;

  uint64_t GetExprAllocAddress() const;

  uint64_t GetExprAllocSize() const;

  uint64_t GetExprAllocAlign() const;

  bool GetUseHexImmediates() const;

  bool GetUseFastStepping() const;

  bool GetDisplayExpressionsInCrashlogs() const;

  LoadScriptFromSymFile GetLoadScriptFromSymbolFile() const;

  /// Set the target-wide target.load-script-from-symbol-file setting.
  /// See \c SetAutoLoadScriptsForModule for overriding this setting
  /// per-module.
  void SetLoadScriptFromSymbolFile(LoadScriptFromSymFile load_style);

  LoadCWDlldbinitFile GetLoadCWDlldbinitFile() const;

  Disassembler::HexImmediateStyle GetHexImmediateStyle() const;

  MemoryModuleLoadLevel GetMemoryModuleLoadLevel() const;

  bool GetUserSpecifiedTrapHandlerNames(Args &args) const;

  void SetUserSpecifiedTrapHandlerNames(const Args &args);

  bool GetDisplayRuntimeSupportValues() const;

  void SetDisplayRuntimeSupportValues(bool b);

  bool GetDisplayRecognizedArguments() const;

  void SetDisplayRecognizedArguments(bool b);

  const ProcessLaunchInfo &GetProcessLaunchInfo() const;

  void SetProcessLaunchInfo(const ProcessLaunchInfo &launch_info);

  bool GetInjectLocalVariables(ExecutionContext *exe_ctx) const;

  bool GetUseDIL(ExecutionContext *exe_ctx) const;

  void SetUseDIL(ExecutionContext *exe_ctx, bool b);

  bool GetReloadModuleScripts() const;

  void SetRequireHardwareBreakpoints(bool b);

  bool GetRequireHardwareBreakpoints() const;

  bool GetAutoInstallMainExecutable() const;

  void UpdateLaunchInfoFromProperties();

  void SetDebugUtilityExpression(bool debug);

  bool GetDebugUtilityExpression() const;

  /// Trampoline support includes stepping through trampolines directly to their
  /// targets, stepping out of trampolines directly to their callers, and
  /// automatically filtering out trampolines as possible breakpoint locations
  /// when set by name.
  bool GetEnableTrampolineSupport() const;

  void SetCheckValueObjectOwnership(bool check);

  bool GetCheckValueObjectOwnership() const;

  std::optional<LoadScriptFromSymFile>
  GetAutoLoadScriptsForModule(llvm::StringRef module_name) const;

  /// Set the \c LoadScriptFromSymFile for a module called \c module_name
  /// (excluding file extension). LLDB will prefer this over the target-wide
  /// target.load-script-from-symbol-file setting
  /// (see \c SetLoadScriptFromSymbolFile).
  void SetAutoLoadScriptsForModule(llvm::StringRef module_name,
                                   LoadScriptFromSymFile load_style);

private:
  std::optional<bool>
  GetExperimentalPropertyValue(size_t prop_idx,
                               ExecutionContext *exe_ctx = nullptr) const;

  // Callbacks for m_launch_info.
  void Arg0ValueChangedCallback();
  void RunArgsValueChangedCallback();
  void EnvVarsValueChangedCallback();
  void InputPathValueChangedCallback();
  void OutputPathValueChangedCallback();
  void ErrorPathValueChangedCallback();
  void DetachOnErrorValueChangedCallback();
  void DisableASLRValueChangedCallback();
  void InheritTCCValueChangedCallback();
  void DisableSTDIOValueChangedCallback();

  // Settings checker for target.jit-save-objects-dir:
  void CheckJITObjectsDir();

  Environment ComputeEnvironment() const;

  // Member variables.
  ProcessLaunchInfo m_launch_info;
  std::unique_ptr<TargetExperimentalProperties> m_experimental_properties_up;
  Target *m_target;
};

class EvaluateExpressionOptions {
public:
  EvaluateExpressionOptions();

// MSVC has a bug here that reports C4268: 'const' static/global data
// initialized with compiler generated default constructor fills the object
// with zeros. Confirmed that MSVC is *not* zero-initializing, it's just a
// bogus warning.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4268)
#endif
  static constexpr std::chrono::milliseconds default_timeout{500};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

  static constexpr ExecutionPolicy default_execution_policy =
      eExecutionPolicyOnlyWhenNeeded;

  ExecutionPolicy GetExecutionPolicy() const { return m_execution_policy; }

  void SetExecutionPolicy(ExecutionPolicy policy = eExecutionPolicyAlways) {
    m_execution_policy = policy;
  }

  SourceLanguage GetLanguage() const { return m_language; }

  void SetLanguage(lldb::LanguageType language_type) {
    m_language = SourceLanguage(language_type);
  }

  void SetPreferredSymbolContexts(SymbolContextList contexts) {
    m_preferred_lookup_contexts = std::move(contexts);
  }

  const SymbolContextList &GetPreferredSymbolContexts() const {
    return m_preferred_lookup_contexts;
  }

  /// Set the language using a pair of language code and version as
  /// defined by the DWARF 6 specification.
  /// WARNING: These codes may change until DWARF 6 is finalized.
  void SetLanguage(uint16_t name, uint32_t version) {
    m_language = SourceLanguage(name, version);
  }

  bool DoesCoerceToId() const { return m_coerce_to_id; }

  const char *GetPrefix() const {
    return (m_prefix.empty() ? nullptr : m_prefix.c_str());
  }

  void SetPrefix(const char *prefix) {
    if (prefix && prefix[0])
      m_prefix = prefix;
    else
      m_prefix.clear();
  }

  void SetCoerceToId(bool coerce = true) { m_coerce_to_id = coerce; }

  bool DoesUnwindOnError() const { return m_unwind_on_error; }

  void SetUnwindOnError(bool unwind = false) { m_unwind_on_error = unwind; }

  bool DoesIgnoreBreakpoints() const { return m_ignore_breakpoints; }

  void SetIgnoreBreakpoints(bool ignore = false) {
    m_ignore_breakpoints = ignore;
  }

  bool DoesKeepInMemory() const { return m_keep_in_memory; }

  void SetKeepInMemory(bool keep = true) { m_keep_in_memory = keep; }

  lldb::DynamicValueType GetUseDynamic() const { return m_use_dynamic; }

  void
  SetUseDynamic(lldb::DynamicValueType dynamic = lldb::eDynamicCanRunTarget) {
    m_use_dynamic = dynamic;
  }

  const Timeout<std::micro> &GetTimeout() const { return m_timeout; }

  void SetTimeout(const Timeout<std::micro> &timeout) { m_timeout = timeout; }

  const Timeout<std::micro> &GetOneThreadTimeout() const {
    return m_one_thread_timeout;
  }

  void SetOneThreadTimeout(const Timeout<std::micro> &timeout) {
    m_one_thread_timeout = timeout;
  }

  bool GetTryAllThreads() const { return m_try_others; }

  void SetTryAllThreads(bool try_others = true) { m_try_others = try_others; }

  bool GetStopOthers() const { return m_stop_others; }

  void SetStopOthers(bool stop_others = true) { m_stop_others = stop_others; }

  bool GetDebug() const { return m_debug; }

  void SetDebug(bool b) {
    m_debug = b;
    if (m_debug)
      m_generate_debug_info = true;
  }

  bool GetGenerateDebugInfo() const { return m_generate_debug_info; }

  void SetGenerateDebugInfo(bool b) { m_generate_debug_info = b; }

  bool GetColorizeErrors() const { return m_ansi_color_errors; }

  void SetColorizeErrors(bool b) { m_ansi_color_errors = b; }

  bool GetTrapExceptions() const { return m_trap_exceptions; }

  void SetTrapExceptions(bool b) { m_trap_exceptions = b; }

  bool GetStopOnFork() const { return m_stop_on_fork; }

  void SetStopOnFork(bool b) { m_stop_on_fork = b; }

  bool GetREPLEnabled() const { return m_repl; }

  void SetREPLEnabled(bool b) { m_repl = b; }

  // BEGIN SWIFT
  bool GetPlaygroundTransformEnabled() const { return m_playground; }

  void SetPlaygroundTransformEnabled(bool b) {
    m_playground = b;
  }

  bool GetPlaygroundTransformHighPerformance() const {
    return m_playground_transforms_hp;
  }

  void SetPlaygroundTransformHighPerformance(bool b) {
    m_playground_transforms_hp = b;
  }
  // END SWIFT

  void SetCancelCallback(lldb::ExpressionCancelCallback callback, void *baton) {
    m_cancel_callback_baton = baton;
    m_cancel_callback = callback;
  }

  bool InvokeCancelCallback(lldb::ExpressionEvaluationPhase phase) const {
    return ((m_cancel_callback != nullptr)
                ? m_cancel_callback(phase, m_cancel_callback_baton)
                : false);
  }

  // Allows the expression contents to be remapped to point to the specified
  // file and line using #line directives.
  void SetPoundLine(const char *path, uint32_t line) const {
    if (path && path[0]) {
      m_pound_line_file = path;
      m_pound_line_line = line;
    } else {
      m_pound_line_file.clear();
      m_pound_line_line = 0;
    }
  }

  const char *GetPoundLineFilePath() const {
    return (m_pound_line_file.empty() ? nullptr : m_pound_line_file.c_str());
  }

  uint32_t GetPoundLineLine() const { return m_pound_line_line; }

  uint32_t GetExpressionNumber() const;

  void SetSuppressPersistentResult(bool b) { m_suppress_persistent_result = b; }

  bool GetSuppressPersistentResult() const {
    return m_suppress_persistent_result;
  }

  void SetAutoApplyFixIts(bool b) { m_auto_apply_fixits = b; }

  bool GetAutoApplyFixIts() const { return m_auto_apply_fixits; }

  void SetRetriesWithFixIts(uint64_t number_of_retries) {
    m_retries_with_fixits = number_of_retries;
  }

  uint64_t GetRetriesWithFixIts() const { return m_retries_with_fixits; }

  bool IsForUtilityExpr() const { return m_running_utility_expression; }

  void SetIsForUtilityExpr(bool b) { m_running_utility_expression = b; }

  void SetPreparePlaygroundStubFunctions(bool b) { m_prepare_playground_stub_functions = b; }

  bool GetPreparePlaygroundStubFunctions() const { return m_prepare_playground_stub_functions; }

  void SetUseContextFreeSwiftPrintObject(bool enable = true) {
    m_use_context_free_swift_print_object = enable;
  }

  bool GetUseContextFreeSwiftPrintObject() const {
    return m_use_context_free_swift_print_object;
  }

  /// Set language-plugin specific option called \c option_name to
  /// the specified boolean \c value.
  llvm::Error SetBooleanLanguageOption(llvm::StringRef option_name, bool value);

  /// Get the language-plugin specific boolean option called \c option_name.
  ///
  /// If the option doesn't exist or is not a boolean option, returns false.
  /// Otherwise returns the boolean value of the option.
  llvm::Expected<bool>
  GetBooleanLanguageOption(llvm::StringRef option_name) const;

  void SetCppIgnoreContextQualifiers(bool value);

  bool GetCppIgnoreContextQualifiers() const;

private:
  const StructuredData::Dictionary &GetLanguageOptions() const;

  StructuredData::Dictionary &GetLanguageOptions();

  ExecutionPolicy m_execution_policy = default_execution_policy;
  SourceLanguage m_language;
  std::string m_prefix;
  bool m_coerce_to_id = false;
  bool m_unwind_on_error = true;
  bool m_ignore_breakpoints = false;
  bool m_keep_in_memory = false;
  bool m_try_others = true;
  bool m_stop_others = true;
  bool m_debug = false;
  bool m_trap_exceptions = true;
  bool m_stop_on_fork = false;
  bool m_repl = false;
  bool m_playground = false;
  bool m_playground_transforms_hp = true;
  bool m_generate_debug_info = false;
  bool m_ansi_color_errors = false;
  bool m_suppress_persistent_result = false;
  bool m_auto_apply_fixits = true;
  uint64_t m_retries_with_fixits = 1;
  /// True if the executed code should be treated as utility code that is only
  /// used by LLDB internally.
  bool m_running_utility_expression = false;

  lldb::DynamicValueType m_use_dynamic = lldb::eNoDynamicValues;
  Timeout<std::micro> m_timeout = default_timeout;
  Timeout<std::micro> m_one_thread_timeout = std::nullopt;
  lldb::ExpressionCancelCallback m_cancel_callback = nullptr;
  mutable uint32_t m_expr_number = 0; // A 1 based integer that increases with
                                      // each expression type (normal, expr,
                                      // function, etc)
  void *m_cancel_callback_baton = nullptr;
  // If m_pound_line_file is not empty and m_pound_line_line is non-zero, use
  // #line %u "%s" before the expression content to remap where the source
  // originates
  mutable std::string m_pound_line_file;
  mutable uint32_t m_pound_line_line = 0;
  bool m_prepare_playground_stub_functions = true;

  /// An evaluation mode that for swift. Has the following effects:
  ///   1. Disables implicit module loading
  ///   2. Disables compiler availability checking
  bool m_use_context_free_swift_print_object = false;

  /// Dictionary mapping names of language-plugin specific options
  /// to values.
  StructuredData::DictionarySP m_language_options_sp = nullptr;

  /// During expression evaluation, any SymbolContext in this list will be
  /// used for symbol/function lookup before any other context (except for
  /// the module corresponding to the current frame).
  SymbolContextList m_preferred_lookup_contexts;
};

// Target
class Target : public std::enable_shared_from_this<Target>,
               public TargetProperties,
               public Broadcaster,
               public ExecutionContextScope,
               public ModuleList::Notifier {
public:
  friend class TargetList;
  friend class Debugger;
  friend class TargetAPIMutex;

  /// Broadcaster event bits definitions.
  enum {
    eBroadcastBitBreakpointChanged = (1 << 0),
    eBroadcastBitModulesLoaded = (1 << 1),
    eBroadcastBitModulesUnloaded = (1 << 2),
    eBroadcastBitWatchpointChanged = (1 << 3),
    eBroadcastBitSymbolsLoaded = (1 << 4),
    eBroadcastBitSymbolsChanged = (1 << 5),
    eBroadcastBitNewTargetCreated = (1 << 6),
  };

  // These two functions fill out the Broadcaster interface:

  static llvm::StringRef GetStaticBroadcasterClass();

  llvm::StringRef GetBroadcasterClass() const override {
    return GetStaticBroadcasterClass();
  }

  // This event data class is for use by the TargetList to broadcast new target
  // notifications.
  class TargetEventData : public EventData {
  public:
    TargetEventData(const lldb::TargetSP &target_sp);

    TargetEventData(const lldb::TargetSP &target_sp,
                    const ModuleList &module_list);

    // Constructor for eBroadcastBitNewTargetCreated events. For this event
    // type:
    // - target_sp is the parent target (the subject/broadcaster of the event)
    // - created_target_sp is the newly created target
    TargetEventData(const lldb::TargetSP &target_sp,
                    const lldb::TargetSP &created_target_sp);

    ~TargetEventData() override;

    static llvm::StringRef GetFlavorString();

    llvm::StringRef GetFlavor() const override {
      return TargetEventData::GetFlavorString();
    }

    void Dump(Stream *s) const override;

    static const TargetEventData *GetEventDataFromEvent(const Event *event_ptr);

    static lldb::TargetSP GetTargetFromEvent(const Event *event_ptr);

    // For eBroadcastBitNewTargetCreated events, returns the newly created
    // target. For other event types, returns an invalid target.
    static lldb::TargetSP GetCreatedTargetFromEvent(const Event *event_ptr);

    static ModuleList GetModuleListFromEvent(const Event *event_ptr);

    const lldb::TargetSP &GetTarget() const { return m_target_sp; }

    const lldb::TargetSP &GetCreatedTarget() const {
      return m_created_target_sp;
    }

    const ModuleList &GetModuleList() const { return m_module_list; }

  private:
    lldb::TargetSP m_target_sp;
    lldb::TargetSP m_created_target_sp;
    ModuleList m_module_list;

    TargetEventData(const TargetEventData &) = delete;
    const TargetEventData &operator=(const TargetEventData &) = delete;
  };

  ~Target() override;

  static void SettingsInitialize();

  static void SettingsTerminate();

  static FileSpecList GetDefaultExecutableSearchPaths();

  static FileSpecList GetDefaultDebugFileSearchPaths();

  static ArchSpec GetDefaultArchitecture();

  static void SetDefaultArchitecture(const ArchSpec &arch);

  bool IsDummyTarget() const { return m_is_dummy_target; }

  /// Get the globally unique ID for this target.
  ///
  /// This ID is unique across all debugger instances and all targets,
  /// within the same lldb process. The ID is assigned
  /// during target construction and remains constant for the target's lifetime.
  /// The first target created (typically the dummy target) gets ID 1.
  ///
  /// \return
  ///     The globally unique ID for this target.
  lldb::user_id_t GetGloballyUniqueID() const { return m_target_unique_id; }

  const std::string &GetLabel() const { return m_label; }

  /// Set a label for a target.
  ///
  /// The label cannot be used by another target or be only integral.
  ///
  /// \return
  ///     The label for this target or an error if the label didn't match the
  ///     requirements.
  llvm::Error SetLabel(llvm::StringRef label);

  /// Get the target session name for this target.
  ///
  /// Provides a meaningful name for IDEs or tools to display for dynamically
  /// created targets. Defaults to "Session {ID}" based on the globally unique
  /// ID.
  ///
  /// \return
  ///     The target session name for this target.
  llvm::StringRef GetTargetSessionName() { return m_target_session_name; }

  /// Set the target session name for this target.
  ///
  /// This should typically be set along with the event
  /// eBroadcastBitNewTargetCreated. Useful for scripts or triggers that
  /// automatically create targets and want to provide meaningful names that
  /// IDEs or other tools can display to help users identify the origin and
  /// purpose of each target.
  ///
  /// \param[in] target_session_name
  ///     The target session name to set for this target.
  void SetTargetSessionName(llvm::StringRef target_session_name) {
    m_target_session_name = target_session_name.str();
  }

  /// Find a binary on the system and return its Module,
  /// or return an existing Module that is already in the Target.
  ///
  /// Given a ModuleSpec, find a binary satisifying that specification,
  /// or identify a matching Module already present in the Target,
  /// and return a shared pointer to it.
  ///
  /// Note that this function previously also preloaded the module's symbols
  /// depending on a setting. This function no longer does any module
  /// preloading because that can potentially cause deadlocks when called in
  /// parallel with this function.
  ///
  /// \param[in] module_spec
  ///     The criteria that must be matched for the binary being loaded.
  ///     e.g. UUID, architecture, file path.
  ///
  /// \param[in] notify
  ///     If notify is true, and the Module is new to this Target,
  ///     Target::ModulesDidLoad will be called. See note in
  ///     Target::ModulesDidLoad about thread-safety with
  ///     Target::GetOrCreateModule.
  ///     If notify is false, it is assumed that the caller is adding
  ///     multiple Modules and will call ModulesDidLoad with the
  ///     full list at the end.
  ///     ModulesDidLoad must be called when a Module/Modules have
  ///     been added to the target, one way or the other.
  ///
  /// \param[out] error_ptr
  ///     Optional argument, pointing to a Status object to fill in
  ///     with any results / messages while attempting to find/load
  ///     this binary.  Many callers will be internal functions that
  ///     will handle / summarize the failures in a custom way and
  ///     don't use these messages.
  ///
  /// \param[in] invoke_symbol_locators
  ///     Whether to search beyond the Target's modules, the shared module list
  ///     and the locate module callback, i.e. with the platform and the symbol
  ///     locators. A caller that has already searched passes false.
  ///
  /// \return
  ///     An empty ModuleSP will be returned if no matching file
  ///     was found.  If error_ptr was non-nullptr, an error message
  ///     will likely be provided.
  lldb::ModuleSP GetOrCreateModule(const ModuleSpec &module_spec, bool notify,
                                   Status *error_ptr = nullptr,
                                   bool invoke_symbol_locators = true);

  // Settings accessors

  static TargetProperties &GetGlobalProperties();

  /// Returns a handle resolved to the mutex to serialize on before
  /// touching the target through the SB API. The handle isn't locked yet;
  /// lock()/try_lock() it (typically via std::lock_guard<TargetAPIMutex>/
  /// std::unique_lock<TargetAPIMutex>) to actually acquire it.
  TargetAPIMutex GetAPIMutex();

  void DeleteCurrentProcess();

  void CleanupProcess();

  /// Dump a description of this object to a Stream.
  ///
  /// Dump a description of the contents of this object to the
  /// supplied stream \a s. The dumped content will be only what has
  /// been loaded or parsed up to this point at which this function
  /// is called, so this is a good way to see what has been parsed
  /// in a target.
  ///
  /// \param[in] s
  ///     The stream to which to dump the object description.
  void Dump(Stream *s, lldb::DescriptionLevel description_level);

  // If listener_sp is null, the listener of the owning Debugger object will be
  // used.
  const lldb::ProcessSP &CreateProcess(lldb::ListenerSP listener_sp,
                                       llvm::StringRef plugin_name,
                                       const FileSpec *crash_file,
                                       bool can_connect);

  const lldb::ProcessSP &GetProcessSP() const;

  bool IsValid() { return m_valid; }

  void Destroy();

  Status Launch(ProcessLaunchInfo &launch_info,
                Stream *stream); // Optional stream to receive first stop info

  Status Attach(ProcessAttachInfo &attach_info,
                Stream *stream); // Optional stream to receive first stop info

  /// Add or update a scripted frame provider descriptor for this target.
  /// All new threads in this target will check if they match any descriptors
  /// to create their frame providers.
  ///
  /// \param[in] descriptor
  ///     The descriptor to add or update.
  ///
  /// \return
  ///     The descriptor identifier if the registration succeeded, otherwise an
  ///     llvm::Error.
  llvm::Expected<uint32_t> AddScriptedFrameProviderDescriptor(
      const ScriptedFrameProviderDescriptor &descriptor);

  /// Remove a scripted frame provider descriptor by id.
  ///
  /// \param[in] id
  ///     The id of the descriptor to remove.
  ///
  /// \return
  ///     True if a descriptor was removed, false if no descriptor with that
  ///     id existed.
  bool RemoveScriptedFrameProviderDescriptor(uint32_t id);

  /// Clear all scripted frame provider descriptors for this target.
  void ClearScriptedFrameProviderDescriptors();

  /// Get all scripted frame provider descriptors for this target.
  const llvm::MapVector<uint32_t, ScriptedFrameProviderDescriptor> &
  GetScriptedFrameProviderDescriptors() const;

protected:
  /// Invalidate all potentially cached frame providers for all threads
  /// and trigger a stack changed event for all threads.
  void InvalidateThreadFrameProviders();

public:
  // This part handles the breakpoints.

  BreakpointList &GetBreakpointList(bool internal = false);

  const BreakpointList &GetBreakpointList(bool internal = false) const;

  lldb::BreakpointSP GetLastCreatedBreakpoint() {
    return m_last_created_breakpoint;
  }

  lldb::BreakpointSP GetBreakpointByID(lldb::break_id_t break_id);

  lldb::BreakpointSP CreateBreakpointAtUserEntry(Status &error);

  // Use this to create a file and line breakpoint to a given module or all
  // module it is nullptr
  lldb::BreakpointSP CreateBreakpoint(const FileSpecList *containingModules,
                                      const FileSpec &file, uint32_t line_no,
                                      uint32_t column, lldb::addr_t offset,
                                      LazyBool check_inlines,
                                      LazyBool skip_prologue, bool internal,
                                      bool request_hardware,
                                      LazyBool move_to_nearest_code);

  // Use this to create breakpoint that matches regex against the source lines
  // in files given in source_file_list: If function_names is non-empty, also
  // filter by function after the matches are made.
  lldb::BreakpointSP CreateSourceRegexBreakpoint(
      const FileSpecList *containingModules,
      const FileSpecList *source_file_list,
      const std::unordered_set<std::string> &function_names,
      RegularExpression source_regex, bool internal, bool request_hardware,
      LazyBool move_to_nearest_code);

  // Use this to create a breakpoint from a load address
  lldb::BreakpointSP CreateBreakpoint(lldb::addr_t load_addr, bool internal,
                                      bool request_hardware);

  // Use this to create a breakpoint from a file address and a module file spec
  lldb::BreakpointSP CreateAddressInModuleBreakpoint(lldb::addr_t file_addr,
                                                     bool internal,
                                                     const FileSpec &file_spec,
                                                     bool request_hardware);

  // Use this to create Address breakpoints:
  lldb::BreakpointSP CreateBreakpoint(const Address &addr, bool internal,
                                      bool request_hardware);

  // Use this to create a function breakpoint by regexp in
  // containingModule/containingSourceFiles, or all modules if it is nullptr
  // When "skip_prologue is set to eLazyBoolCalculate, we use the current
  // target setting, else we use the values passed in
  lldb::BreakpointSP CreateFuncRegexBreakpoint(
      const FileSpecList *containingModules,
      const FileSpecList *containingSourceFiles, RegularExpression func_regexp,
      lldb::LanguageType requested_language, LazyBool skip_prologue,
      bool internal, bool request_hardware);

  // Use this to create a function breakpoint by name in containingModule, or
  // all modules if it is nullptr When "skip_prologue is set to
  // eLazyBoolCalculate, we use the current target setting, else we use the
  // values passed in. func_name_type_mask is or'ed values from the
  // FunctionNameType enum.
  lldb::BreakpointSP CreateBreakpoint(
      const FileSpecList *containingModules,
      const FileSpecList *containingSourceFiles, const char *func_name,
      lldb::FunctionNameType func_name_type_mask, lldb::LanguageType language,
      lldb::addr_t offset, bool offset_is_insn_count, LazyBool skip_prologue,
      bool internal, bool request_hardware);

  lldb::BreakpointSP
  CreateExceptionBreakpoint(enum lldb::LanguageType language, bool catch_bp,
                            bool throw_bp, bool internal,
                            Args *additional_args = nullptr,
                            Status *additional_args_error = nullptr);

  lldb::BreakpointSP CreateScriptedBreakpoint(
      const llvm::StringRef class_name, const FileSpecList *containingModules,
      const FileSpecList *containingSourceFiles, bool internal,
      bool request_hardware, StructuredData::ObjectSP extra_args_sp,
      Status *creation_error = nullptr);

  // This is the same as the func_name breakpoint except that you can specify a
  // vector of names.  This is cheaper than a regular expression breakpoint in
  // the case where you just want to set a breakpoint on a set of names you
  // already know. func_name_type_mask is or'ed values from the
  // FunctionNameType enum.
  lldb::BreakpointSP CreateBreakpoint(
      const FileSpecList *containingModules,
      const FileSpecList *containingSourceFiles, const char *func_names[],
      size_t num_names, lldb::FunctionNameType func_name_type_mask,
      lldb::LanguageType language, lldb::addr_t offset, LazyBool skip_prologue,
      bool internal, bool request_hardware);

  lldb::BreakpointSP
  CreateBreakpoint(const FileSpecList *containingModules,
                   const FileSpecList *containingSourceFiles,
                   const std::vector<std::string> &func_names,
                   lldb::FunctionNameType func_name_type_mask,
                   lldb::LanguageType language, lldb::addr_t m_offset,
                   LazyBool skip_prologue, bool internal,
                   bool request_hardware);

  // Use this to create a general breakpoint:
  lldb::BreakpointSP CreateBreakpoint(lldb::SearchFilterSP &filter_sp,
                                      lldb::BreakpointResolverSP &resolver_sp,
                                      bool internal, bool request_hardware,
                                      bool resolve_indirect_symbols);

  // Use this to create a watchpoint:
  lldb::WatchpointSP CreateWatchpoint(lldb::addr_t addr, size_t size,
                                      const CompilerType *type, uint32_t kind,
                                      Status &error);

  lldb::WatchpointSP GetLastCreatedWatchpoint() {
    return m_last_created_watchpoint;
  }

  WatchpointList &GetWatchpointList() { return m_watchpoint_list; }

  // Manages breakpoint names:
  void AddNameToBreakpoint(BreakpointID &id, llvm::StringRef name,
                           Status &error);

  void AddNameToBreakpoint(lldb::BreakpointSP &bp_sp, llvm::StringRef name,
                           Status &error);

  void RemoveNameFromBreakpoint(lldb::BreakpointSP &bp_sp,
                                llvm::StringRef name);

  BreakpointName *FindBreakpointName(llvm::StringRef name, bool can_create,
                                     Status &error);

  void DeleteBreakpointName(llvm::StringRef name);

  void ConfigureBreakpointName(BreakpointName &bp_name,
                               const BreakpointOptions &options,
                               const BreakpointName::Permissions &permissions);
  void ApplyNameToBreakpoints(BreakpointName &bp_name);

  void AddBreakpointName(std::unique_ptr<BreakpointName> bp_name);

  void GetBreakpointNames(std::vector<std::string> &names);

  // This call removes ALL breakpoints regardless of permission.
  void RemoveAllBreakpoints(bool internal_also = false);

  // This removes all the breakpoints, but obeys the ePermDelete on them.
  void RemoveAllowedBreakpoints();

  void DisableAllBreakpoints(bool internal_also = false);

  void DisableAllowedBreakpoints();

  void EnableAllBreakpoints(bool internal_also = false);

  void EnableAllowedBreakpoints();

  bool DisableBreakpointByID(lldb::break_id_t break_id);

  bool EnableBreakpointByID(lldb::break_id_t break_id);

  bool RemoveBreakpointByID(lldb::break_id_t break_id);

  /// Resets the hit count of all breakpoints.
  void ResetBreakpointHitCounts();

  // This callout implements the "Resolver Override".  When we have determined
  // the Resolver for a given breakpoint, we pass each of the registered
  // overrides the "natural" resolver, and then we will use whatever resolver
  // we get back from it if it is non-null.
  // We keep a list of overrides ordered by ID - and we search through the list
  // by ID order, and the first override that returns a non-null Resolver will
  // be the one we use.  If no overrides return an override resolver, we'll use
  // the original one.

  /// This is the abstract version of the override.  Particular implementations,
  /// e.g. the scripted override resolver, instantiate actual versions of the
  /// class. The constructor takes the target this resolver is registered in, a
  /// description for the override and a mask of the resolver types this
  /// overrides, made of elements of the BreakpointResolverType enum.
  class BreakpointResolverOverride;
  using BreakpointResolverOverrideUP =
      std::unique_ptr<BreakpointResolverOverride>;

  class BreakpointResolverOverride {
  public:
    BreakpointResolverOverride(Target &target, const std::string &description,
                               uint64_t type_mask)
        : m_target(target), m_desc(description), m_type_mask(type_mask) {}

    virtual BreakpointResolverOverrideUP CopyIntoNewTarget(Target &target) = 0;

    virtual ~BreakpointResolverOverride() {}
    virtual lldb::BreakpointResolverSP
    CheckForOverride(Target &target, lldb::BreakpointResolverSP initial_sp) = 0;
    // Return whether constructing this resolver was successful.
    virtual llvm::Error Validate() = 0;
    const std::string &GetDescription() { return m_desc; }
    uint64_t GetTypeMask() { return m_type_mask; }
    std::string DescribeTypeMask();

  protected:
    Target &m_target;
    std::string m_desc;
    uint64_t m_type_mask = 0;
  };

  /// Add a breakpoint override resolver.  This version can't fail.
  lldb::user_id_t
  AddBreakpointResolverOverride(BreakpointResolverOverrideUP override_up) {
    lldb::user_id_t id_used = m_override_id;
    m_breakpoint_overrides.emplace(m_override_id, std::move(override_up));
    m_override_id++;
    return id_used;
  }

  /// Add a breakpoint override resolver.  Return the ID or an error:
  llvm::Expected<lldb::user_id_t>
  AddBreakpointResolverOverride(llvm::StringRef class_name, uint64_t type_mask,
                                StructuredData::DictionarySP args_data_sp,
                                llvm::StringRef description);

  bool RemoveBreakpointResolverOverride(lldb::user_id_t override_id) {
    size_t removed = m_breakpoint_overrides.erase(override_id);
    return removed == 1;
  }

  void ClearBreakpointResolverOverrides() { m_breakpoint_overrides.clear(); }

  lldb::BreakpointResolverSP
  CheckBreakpointOverrides(lldb::BreakpointResolverSP original_sp);

  /// Describe the breakpoint overrides.  If ixds is empty, list all.  Otherwise
  /// list the overrides whose ids match the ones given in idxs.  The matched
  /// elements are removed from the list, so any elements remaining in idxs are
  /// indexes that are not breakpoint override indexes.
  void DescribeBreakpointOverrides(Stream &stream,
                                   std::vector<lldb::user_id_t> &idxs,
                                   uint32_t terminal_width, bool use_color);

  // The flag 'end_to_end', default to true, signifies that the operation is
  // performed end to end, for both the debugger and the debuggee.

  bool RemoveAllWatchpoints(bool end_to_end = true);

  bool DisableAllWatchpoints(bool end_to_end = true);

  bool EnableAllWatchpoints(bool end_to_end = true);

  bool ClearAllWatchpointHitCounts();

  bool ClearAllWatchpointHistoricValues();

  bool IgnoreAllWatchpoints(uint32_t ignore_count);

  bool DisableWatchpointByID(lldb::watch_id_t watch_id);

  bool EnableWatchpointByID(lldb::watch_id_t watch_id);

  bool RemoveWatchpointByID(lldb::watch_id_t watch_id);

  bool IgnoreWatchpointByID(lldb::watch_id_t watch_id, uint32_t ignore_count);

  Status SerializeBreakpointsToFile(const FileSpec &file,
                                    const BreakpointIDList &bp_ids,
                                    bool append);

  Status CreateBreakpointsFromFile(const FileSpec &file,
                                   BreakpointIDList &new_bps);

  Status CreateBreakpointsFromFile(const FileSpec &file,
                                   std::vector<std::string> &names,
                                   BreakpointIDList &new_bps);

  /// Get \a load_addr as a callable code load address for this target
  ///
  /// Take \a load_addr and potentially add any address bits that are
  /// needed to make the address callable. For ARM this can set bit
  /// zero (if it already isn't) if \a load_addr is a thumb function.
  /// If \a addr_class is set to AddressClass::eInvalid, then the address
  /// adjustment will always happen. If it is set to an address class
  /// that doesn't have code in it, LLDB_INVALID_ADDRESS will be
  /// returned.
  lldb::addr_t GetCallableLoadAddress(
      lldb::addr_t load_addr,
      AddressClass addr_class = AddressClass::eInvalid) const;

  /// Get \a load_addr as an opcode for this target.
  ///
  /// Take \a load_addr and potentially strip any address bits that are
  /// needed to make the address point to an opcode. For ARM this can
  /// clear bit zero (if it already isn't) if \a load_addr is a
  /// thumb function and load_addr is in code.
  /// If \a addr_class is set to AddressClass::eInvalid, then the address
  /// adjustment will always happen. If it is set to an address class
  /// that doesn't have code in it, LLDB_INVALID_ADDRESS will be
  /// returned.
  lldb::addr_t
  GetOpcodeLoadAddress(lldb::addr_t load_addr,
                       AddressClass addr_class = AddressClass::eInvalid) const;

  // Get load_addr as breakable load address for this target. Take a addr and
  // check if for any reason there is a better address than this to put a
  // breakpoint on. If there is then return that address. For MIPS, if
  // instruction at addr is a delay slot instruction then this method will find
  // the address of its previous instruction and return that address.
  lldb::addr_t GetBreakableLoadAddress(lldb::addr_t addr);

  /// This call may preload module symbols, and may do so in parallel depending
  /// on the following target settings:
  ///   - TargetProperties::GetPreloadSymbols()
  ///   - TargetProperties::GetParallelModuleLoad()
  ///
  /// Warning: if preloading is active and this is called in parallel with
  /// Target::GetOrCreateModule, this may result in a ABBA deadlock situation.
  void ModulesDidLoad(ModuleList &module_list);

  void ModulesDidUnload(ModuleList &module_list, bool delete_locations);

  void SymbolsDidLoad(ModuleList &module_list);

  /// Record that we're auto-loading \p module's scripts in this target, so we
  /// only load them once. We record the module before loading its scripts, so
  /// a script that fails to load isn't tried again in this target either. We
  /// don't record modules without a UUID, or any module when
  /// target.experimental.reload-module-scripts is set.
  ///
  /// \return
  ///     False if we already loaded \p module's scripts in this target.
  bool RecordScriptingResources(Module &module);

  void ClearModules(bool delete_locations);

  /// Called as the last function in Process::DidExec().
  ///
  /// Process::DidExec() will clear a lot of state in the process,
  /// then try to reload a dynamic loader plugin to discover what
  /// binaries are currently available and then this function should
  /// be called to allow the target to do any cleanup after everything
  /// has been figured out. It can remove breakpoints that no longer
  /// make sense as the exec might have changed the target
  /// architecture, and unloaded some modules that might get deleted.
  void DidExec();

  /// Gets the module for the main executable.
  ///
  /// Each process has a notion of a main executable that is the file
  /// that will be executed or attached to. Executable files can have
  /// dependent modules that are discovered from the object files, or
  /// discovered at runtime as things are dynamically loaded.
  ///
  /// \return
  ///     The first module of type ObjectFile::eTypeExecutable. Failing that,
  ///     the module set by RebuildModuleListWithExecutable or
  ///     MarkExecutableModule while the target still holds it, which can be a
  ///     shared library (an ELF PIE). Otherwise, nullptr.
  ///
  /// \see DynamicLoader
  /// \see ObjectFile::GetDependentModules (FileSpecList&)
  /// \see Target::RebuildModuleListWithExecutable(lldb::ModuleSP&)
  lldb::ModuleSP GetExecutableModule();

  Module *GetExecutableModulePointer();

  /// Make \a module_sp the main executable without clearing the other images,
  /// unlike RebuildModuleListWithExecutable. Has no effect until the target
  /// holds it.
  void MarkExecutableModule(const lldb::ModuleSP &module_sp);

  /// Clear the module list and rebuild it around a new main executable.
  ///
  /// Each process has a notion of a main executable that is the file
  /// that will be executed or attached to. Executable files can have
  /// dependent modules that are discovered from the object files, or
  /// discovered at runtime as things are dynamically loaded.
  ///
  /// Rebuilding causes any of the current dependent
  /// image information to be cleared and replaced with the static
  /// dependent image information found by calling
  /// ObjectFile::GetDependentModules (FileSpecList&) on the main
  /// executable and any modules on which it depends. Calling
  /// Process::GetImages() will return the newly found images that
  /// were obtained from all of the object files.
  ///
  /// \param[in] module_sp
  ///     A shared pointer reference to the module that will become
  ///     the main executable for this process.
  ///
  /// \param[in] load_dependent_files
  ///     If \b true then ask the object files to track down any
  ///     known dependent files.
  ///
  /// \see ObjectFile::GetDependentModules (FileSpecList&)
  /// \see Process::GetImages()
  void RebuildModuleListWithExecutable(
      lldb::ModuleSP &module_sp,
      LoadDependentFiles load_dependent_files = eLoadDependentsDefault);

  bool LoadScriptingResources(std::list<Status> &errors,
                              bool continue_on_error = true) {
    return m_images.LoadScriptingResourcesInTarget(this, errors,
                                                   continue_on_error);
  }

  /// Get accessor for the images for this process.
  ///
  /// Each process has a notion of a main executable that is the file
  /// that will be executed or attached to. Executable files can have
  /// dependent modules that are discovered from the object files, or
  /// discovered at runtime as things are dynamically loaded. After
  /// a main executable has been set, the images will contain a list
  /// of all the files that the executable depends upon as far as the
  /// object files know. These images will usually contain valid file
  /// virtual addresses only. When the process is launched or attached
  /// to, the DynamicLoader plug-in will discover where these images
  /// were loaded in memory and will resolve the load virtual
  /// addresses is each image, and also in images that are loaded by
  /// code.
  ///
  /// \return
  ///     A list of Module objects in a module list.
  const ModuleList &GetImages() const { return m_images; }

  ModuleList &GetImages() { return m_images; }

  /// Return whether this FileSpec corresponds to a module that should be
  /// considered for general searches.
  ///
  /// This API will be consulted by the SearchFilterForUnconstrainedSearches
  /// and any module that returns \b true will not be searched.  Note the
  /// SearchFilterForUnconstrainedSearches is the search filter that
  /// gets used in the CreateBreakpoint calls when no modules is provided.
  ///
  /// The target call at present just consults the Platform's call of the
  /// same name.
  ///
  /// \param[in] module_spec
  ///     Path to the module.
  ///
  /// \return \b true if the module should be excluded, \b false otherwise.
  bool ModuleIsExcludedForUnconstrainedSearches(const FileSpec &module_spec);

  /// Return whether this module should be considered for general searches.
  ///
  /// This API will be consulted by the SearchFilterForUnconstrainedSearches
  /// and any module that returns \b true will not be searched.  Note the
  /// SearchFilterForUnconstrainedSearches is the search filter that
  /// gets used in the CreateBreakpoint calls when no modules is provided.
  ///
  /// The target call at present just consults the Platform's call of the
  /// same name.
  ///
  /// FIXME: When we get time we should add a way for the user to set modules
  /// that they
  /// don't want searched, in addition to or instead of the platform ones.
  ///
  /// \param[in] module_sp
  ///     A shared pointer reference to the module that checked.
  ///
  /// \return \b true if the module should be excluded, \b false otherwise.
  bool
  ModuleIsExcludedForUnconstrainedSearches(const lldb::ModuleSP &module_sp);

  const ArchSpec &GetArchitecture() const { return m_arch.GetSpec(); }

  /// Returns the name of the target's ABI plugin.
  llvm::StringRef GetABIName() const;

  /// Set the architecture for this target.
  ///
  /// If the current target has no Images read in, then this just sets the
  /// architecture, which will be used to select the architecture of the
  /// ExecutableModule when that is set. If the current target has an
  /// ExecutableModule, then calling SetArchitecture with a different
  /// architecture from the currently selected one will reset the
  /// ExecutableModule to that slice of the file backing the ExecutableModule.
  /// If the file backing the ExecutableModule does not contain a fork of this
  /// architecture, then this code will return false, and the architecture
  /// won't be changed. If the input arch_spec is the same as the already set
  /// architecture, this is a no-op.
  ///
  /// \param[in] arch_spec
  ///     The new architecture.
  ///
  /// \param[in] set_platform
  ///     If \b true, then the platform will be adjusted if the currently
  ///     selected platform is not compatible with the architecture being set.
  ///     If \b false, then just the architecture will be set even if the
  ///     currently selected platform isn't compatible (in case it might be
  ///     manually set following this function call).
  ///
  /// \param[in] merged
  ///     If true, arch_spec is merged with the current
  ///     architecture. Otherwise it's replaced.
  ///
  /// \return
  ///     \b true if the architecture was successfully set, \b false otherwise.
  bool SetArchitecture(const ArchSpec &arch_spec, bool set_platform = false,
                       bool merge = true);

  bool MergeArchitecture(const ArchSpec &arch_spec);

  Architecture *GetArchitecturePlugin() const { return m_arch.GetPlugin(); }

  Debugger &GetDebugger() const { return m_debugger; }

  size_t ReadMemoryFromFileCache(const Address &addr, void *dst, size_t dst_len,
                                 Status &error);

  // Reading memory through the target allows us to skip going to the process
  // for reading memory if possible and it allows us to try and read from any
  // constant sections in our object files on disk. If you always want live
  // program memory, read straight from the process. If you possibly want to
  // read from const sections in object files, read from the target. This
  // version of ReadMemory will try and read memory from the process if the
  // process is alive. The order is:
  // 1 - if (force_live_memory == false) and the address falls in a read-only
  // section, then read from the file cache
  // 2 - if there is a process, then read from memory
  // 3 - if there is no process, then read from the file cache
  //
  // If did_read_live_memory is provided, will indicate if the read was from
  // live memory, or from file contents. A caller which needs to treat these two
  // sources differently should use this argument to disambiguate where the data
  // was read from.
  //
  // The method is virtual for mocking in the unit tests.
  virtual size_t ReadMemory(const Address &addr, void *dst, size_t dst_len,
                            Status &error, bool force_live_memory = false,
                            lldb::addr_t *load_addr_ptr = nullptr,
                            bool *did_read_live_memory = nullptr);

  size_t ReadCStringFromMemory(const Address &addr, std::string &out_str,
                               Status &error, bool force_live_memory = false);

  size_t ReadCStringFromMemory(const Address &addr, char *dst,
                               size_t dst_max_len, Status &result_error,
                               bool force_live_memory = false);

  /// Read a null-terminated string from memory
  ///
  /// This function will read a cache page at a time until a null terminator
  /// is found. It will stop reading if an aligned null terminator of \a
  /// type_width bytes is not found before reading \a cstr_max_len bytes. The
  /// results are always guaranteed to be null-terminated, and that no more
  /// than (max_bytes - type_width) bytes will be read.
  ///
  /// \param[in] addr
  ///     The address to start the memory read.
  ///
  /// \param[in] dst
  ///     A character buffer containing at least max_bytes.
  ///
  /// \param[in] max_bytes
  ///     The maximum number of bytes to read.
  ///
  /// \param[in] error
  ///     The error status of the read operation.
  ///
  /// \param[in] type_width
  ///     The size of the null terminator (1 to 4 bytes per
  ///     character).  Defaults to 1.
  ///
  /// \return
  ///     The error status or the number of bytes prior to the null terminator.
  size_t ReadStringFromMemory(const Address &addr, char *dst, size_t max_bytes,
                              Status &error, size_t type_width,
                              bool force_live_memory = true);

  size_t ReadScalarIntegerFromMemory(const Address &addr, uint32_t byte_size,
                                     bool is_signed, Scalar &scalar,
                                     Status &error,
                                     bool force_live_memory = false);

  int64_t ReadSignedIntegerFromMemory(const Address &addr,
                                      size_t integer_byte_size,
                                      int64_t fail_value, Status &error,
                                      bool force_live_memory = false);

  uint64_t ReadUnsignedIntegerFromMemory(const Address &addr,
                                         size_t integer_byte_size,
                                         uint64_t fail_value, Status &error,
                                         bool force_live_memory = false);

  bool ReadPointerFromMemory(const Address &addr, Status &error,
                             Address &pointer_addr,
                             bool force_live_memory = false);

  bool HasLoadedSections();

  lldb::addr_t GetSectionLoadAddress(const lldb::SectionSP &section_sp);

  void ClearSectionLoadList();

  void DumpSectionLoadList(Stream &s);

  static Target *GetTargetFromContexts(const ExecutionContext *exe_ctx_ptr,
                                       const SymbolContext *sc_ptr);

  // lldb::ExecutionContextScope pure virtual functions
  lldb::TargetSP CalculateTarget() override;

  lldb::ProcessSP CalculateProcess() override;

  lldb::ThreadSP CalculateThread() override;

  lldb::StackFrameSP CalculateStackFrame() override;

  void CalculateExecutionContext(ExecutionContext &exe_ctx) override;

  PathMappingList &GetImageSearchPathList();

  llvm::Expected<lldb::TypeSystemSP>
  GetScratchTypeSystemForLanguage(lldb::LanguageType language,
                                  bool create_on_demand = true);

  std::vector<lldb::TypeSystemSP>
  GetScratchTypeSystems(bool create_on_demand = true);

  PersistentExpressionState *
  GetPersistentExpressionStateForLanguage(lldb::LanguageType language);

  const TypeSystemMap &GetTypeSystemMap();

  // Creates a UserExpression for the given language, the rest of the
  // parameters have the same meaning as for the UserExpression constructor.
  // Returns a new-ed object which the caller owns.

  UserExpression *
  GetUserExpressionForLanguage(llvm::StringRef expr, llvm::StringRef prefix,
                               SourceLanguage language,
                               Expression::ResultType desired_type,
                               const EvaluateExpressionOptions &options,
                               ValueObject *ctx_obj, Status &error);

  // Creates a FunctionCaller for the given language, the rest of the
  // parameters have the same meaning as for the FunctionCaller constructor.
  // Since a FunctionCaller can't be
  // IR Interpreted, it makes no sense to call this with an
  // ExecutionContextScope that lacks
  // a Process.
  // Returns a new-ed object which the caller owns.

  FunctionCaller *GetFunctionCallerForLanguage(lldb::LanguageType language,
                                               const CompilerType &return_type,
                                               const Address &function_address,
                                               const ValueList &arg_value_list,
                                               const char *name, Status &error);

  /// Creates and installs a UtilityFunction for the given language.
  llvm::Expected<std::unique_ptr<UtilityFunction>>
  CreateUtilityFunction(std::string expression, std::string name,
                        lldb::LanguageType language, ExecutionContext &exe_ctx);

public:

  // Install any files through the platform that need be to installed prior to
  // launching or attaching.
  Status Install(ProcessLaunchInfo *launch_info);

  bool ResolveFileAddress(lldb::addr_t load_addr, Address &so_addr);

  bool ResolveLoadAddress(lldb::addr_t load_addr, Address &so_addr,
                          uint32_t stop_id = SectionLoadHistory::eStopIDNow,
                          bool allow_section_end = false);

  bool SetSectionLoadAddress(const lldb::SectionSP &section,
                             lldb::addr_t load_addr,
                             bool warn_multiple = false);

  size_t UnloadModuleSections(const lldb::ModuleSP &module_sp);

  size_t UnloadModuleSections(const ModuleList &module_list);

  bool SetSectionUnloaded(const lldb::SectionSP &section_sp);

  bool SetSectionUnloaded(const lldb::SectionSP &section_sp,
                          lldb::addr_t load_addr);

  void ClearAllLoadedSections();

  lldb_private::SummaryStatisticsSP GetSummaryStatisticsSPForProviderName(
      lldb_private::TypeSummaryImpl &summary_provider);
  lldb_private::SummaryStatisticsCache &GetSummaryStatisticsCache();

  /// Set the \a Trace object containing processor trace information of this
  /// target.
  ///
  /// \param[in] trace_sp
  ///   The trace object.
  void SetTrace(const lldb::TraceSP &trace_sp);

  /// Get the \a Trace object containing processor trace information of this
  /// target.
  ///
  /// \return
  ///   The trace object. It might be undefined.
  lldb::TraceSP GetTrace();

  /// Create a \a Trace object for the current target using the using the
  /// default supported tracing technology for this process.
  ///
  /// \return
  ///     The new \a Trace or an \a llvm::Error if a \a Trace already exists or
  ///     the trace couldn't be created.
  llvm::Expected<lldb::TraceSP> CreateTrace();

  /// If a \a Trace object is present, this returns it, otherwise a new Trace is
  /// created with \a Trace::CreateTrace.
  llvm::Expected<lldb::TraceSP> GetTraceOrCreate();

  // Since expressions results can persist beyond the lifetime of a process,
  // and the const expression results are available after a process is gone, we
  // provide a way for expressions to be evaluated from the Target itself. If
  // an expression is going to be run, then it should have a frame filled in in
  // the execution context.
  lldb::ExpressionResults EvaluateExpression(
      llvm::StringRef expression, ExecutionContextScope *exe_scope,
      lldb::ValueObjectSP &result_valobj_sp,
      const EvaluateExpressionOptions &options = EvaluateExpressionOptions(),
      std::string *fixed_expression = nullptr, ValueObject *ctx_obj = nullptr);

  lldb::ExpressionVariableSP GetPersistentVariable(ConstString name);

  lldb::addr_t GetPersistentSymbol(ConstString name);

  /// This method will return the address of the starting function for
  /// this binary, e.g. main() or its equivalent.  This can be used as
  /// an address of a function that is not called once a binary has
  /// started running - e.g. as a return address for inferior function
  /// calls that are unambiguous completion of the function call, not
  /// called during the course of the inferior function code running.
  ///
  /// If no entry point can be found, an invalid address is returned.
  ///
  /// \param [out] err
  ///     This object will be set to failure if no entry address could
  ///     be found, and may contain a helpful error message.
  //
  /// \return
  ///     Returns the entry address for this program, or an error
  ///     if none can be found.
  llvm::Expected<lldb_private::Address> GetEntryPointAddress();

  CompilerType GetRegisterType(const std::string &name,
                               const lldb_private::RegisterFlags &flags,
                               uint32_t byte_size);

  /// Sends a breakpoint notification event.
  void NotifyBreakpointChanged(Breakpoint &bp,
                               lldb::BreakpointEventType event_kind);
  /// Sends a breakpoint notification event.
  void NotifyBreakpointChanged(Breakpoint &bp,
                               const lldb::EventDataSP &breakpoint_data_sp);

  llvm::Expected<lldb::DisassemblerSP>
  ReadInstructions(const Address &start_addr, uint32_t count,
                   const char *flavor_string = nullptr);

  // Target Stop Hooks
  class StopHook : public UserID {
  public:
    StopHook(const StopHook &rhs);
    virtual ~StopHook() = default;

    enum class StopHookKind : uint32_t {
      CommandBased = 0,
      ScriptBased,
      CodeBased,
    };
    enum class StopHookResult : uint32_t {
      KeepStopped = 0,
      RequestContinue,
      NoPreference,
      AlreadyContinued
    };

    lldb::TargetSP &GetTarget() { return m_target_sp; }

    // Set the specifier.  The stop hook will own the specifier, and is
    // responsible for deleting it when we're done.
    void SetSpecifier(SymbolContextSpecifier *specifier);

    SymbolContextSpecifier *GetSpecifier() { return m_specifier_sp.get(); }

    bool ExecutionContextPasses(const ExecutionContext &exe_ctx);

    // Called on stop, this gets passed the ExecutionContext for each "stop
    // with a reason" thread.  It should add to the stream whatever text it
    // wants to show the user, and return False to indicate it wants the target
    // not to stop.
    virtual StopHookResult HandleStop(ExecutionContext &exe_ctx,
                                      lldb::StreamSP output) = 0;

    // Set the Thread Specifier.  The stop hook will own the thread specifier,
    // and is responsible for deleting it when we're done.
    void SetThreadSpecifier(ThreadSpec *specifier);

    ThreadSpec *GetThreadSpecifier() { return m_thread_spec_up.get(); }

    bool IsActive() { return m_active; }

    void SetIsActive(bool is_active) { m_active = is_active; }

    void SetAutoContinue(bool auto_continue) {
      m_auto_continue = auto_continue;
    }

    bool GetAutoContinue() const { return m_auto_continue; }

    void SetRunAtInitialStop(bool at_initial_stop) {
      m_at_initial_stop = at_initial_stop;
    }

    bool GetRunAtInitialStop() const { return m_at_initial_stop; }

    void SetOneShot(bool one_shot) { m_one_shot = one_shot; }

    bool IsOneShot() const { return m_one_shot; }

    void SetSuppressOutput(bool suppress_output) {
      m_suppress_output = suppress_output;
    }

    bool GetSuppressOutput() const { return m_suppress_output; }

    void GetDescription(Stream &s, lldb::DescriptionLevel level) const;
    virtual void GetSubclassDescription(Stream &s,
                                        lldb::DescriptionLevel level) const = 0;

  protected:
    lldb::TargetSP m_target_sp;
    lldb::SymbolContextSpecifierSP m_specifier_sp;
    std::unique_ptr<ThreadSpec> m_thread_spec_up;
    bool m_active = true;
    bool m_auto_continue = false;
    bool m_at_initial_stop = false;
    bool m_one_shot = false;
    bool m_suppress_output = false;

    StopHook(lldb::TargetSP target_sp, lldb::user_id_t uid);
  };

  class StopHookCommandLine : public StopHook {
  public:
    ~StopHookCommandLine() override = default;

    StringList &GetCommands() { return m_commands; }
    void SetActionFromString(const std::string &strings);
    void SetActionFromStrings(const std::vector<std::string> &strings);

    StopHookResult HandleStop(ExecutionContext &exc_ctx,
                              lldb::StreamSP output_sp) override;
    void GetSubclassDescription(Stream &s,
                                lldb::DescriptionLevel level) const override;

  private:
    StringList m_commands;
    // Use CreateStopHook to make a new empty stop hook. Use SetActionFromString
    // to fill it with commands, and SetSpecifier to set the specifier shared
    // pointer (can be null, that will match anything.)
    StopHookCommandLine(lldb::TargetSP target_sp, lldb::user_id_t uid)
        : StopHook(target_sp, uid) {}
    friend class Target;
  };

  class StopHookScripted : public StopHook {
  public:
    ~StopHookScripted() override = default;
    StopHookResult HandleStop(ExecutionContext &exc_ctx,
                              lldb::StreamSP output) override;

    Status SetScriptCallback(const ScriptedMetadata &scripted_metadata);

    void GetSubclassDescription(Stream &s,
                                lldb::DescriptionLevel level) const override;

  private:
    llvm::StringRef GetScriptClassName() const;

    lldb::ScriptedHookInterfaceSP m_interface_sp;

    /// Use CreateStopHook to make a new empty stop hook. Use SetScriptCallback
    /// to set the script to execute, and SetSpecifier to set the specifier
    /// shared pointer (can be null, that will match anything.)
    StopHookScripted(lldb::TargetSP target_sp, lldb::user_id_t uid)
        : StopHook(target_sp, uid) {}
    friend class Target;
  };

  class StopHookCoded : public StopHook {
  public:
    ~StopHookCoded() override = default;

    using HandleStopCallback = StopHookResult(ExecutionContext &exc_ctx,
                                              lldb::StreamSP output);

    void SetCallback(llvm::StringRef name, HandleStopCallback *callback) {
      m_name = name;
      m_callback = callback;
    }

    StopHookResult HandleStop(ExecutionContext &exc_ctx,
                              lldb::StreamSP output) override {
      return m_callback(exc_ctx, output);
    }

    void GetSubclassDescription(Stream &s,
                                lldb::DescriptionLevel level) const override {
      s.Indent();
      s.Printf("%s (built-in)\n", m_name.c_str());
    }

  private:
    std::string m_name;
    HandleStopCallback *m_callback;

    /// Use CreateStopHook to make a new empty stop hook. Use SetCallback to set
    /// the callback to execute, and SetSpecifier to set the specifier shared
    /// pointer (can be null, that will match anything.)
    StopHookCoded(lldb::TargetSP target_sp, lldb::user_id_t uid)
        : StopHook(target_sp, uid) {}
    friend class Target;
  };

  void RegisterInternalStopHooks();

  typedef std::shared_ptr<StopHook> StopHookSP;

  // Target Hooks
  //
  // Hooks fire on target lifecycle events. There are two flows:
  //
  // Command-based hooks: the user specifies which triggers the hook responds
  //   to (--on-load, --on-unload, --on-stop) and provides a list of commands.
  //   All commands run for every trigger the hook is signed up for.
  //
  // Python class hooks: the user provides a Python class name and optional
  //   extra_args that will be passed to the hook init method (-k key -v value).
  //   The class controls which events it handles by implementing the
  //   corresponding callback methods (handle_module_loaded,
  //   handle_module_unloaded, handle_stop). Triggers are set automatically
  //   based on which methods exist.
  class Hook : public UserID {
  public:
    Hook(const Hook &rhs);
    virtual ~Hook() = default;

    enum class HookKind : uint32_t { CommandBased = 0, ScriptBased };

    HookKind GetHookKind() const { return m_kind; }

    /// Individual trigger bits. Combine with bitwise OR to form a trigger mask.
    // FIXME: Add kProcessExit, kProcessDetach, etc. as needed.
    enum TriggerBit : uint32_t {
      kModulesLoaded = (1u << 0),
      kModulesUnloaded = (1u << 1),
      kProcessStop = (1u << 2),
    };

    lldb::TargetSP &GetTarget() { return m_target_sp; }

    bool IsEnabled() { return m_enabled; }
    void SetIsEnabled(bool enabled) { m_enabled = enabled; }

    /// Return the bitmask of triggers this hook responds to.
    /// Each bit corresponds to a TriggerBit value.
    uint32_t GetTriggerMask() const { return m_trigger_mask; }

    /// Return true if this hook fires on the given trigger.
    bool FiresOn(uint32_t trigger) const { return m_trigger_mask & trigger; }

    // Filter fields

    /// Set the symbol context specifier. The hook takes ownership.
    void SetSCSpecifier(SymbolContextSpecifier *specifier);
    SymbolContextSpecifier *GetSCSpecifier() { return m_sc_specifier_sp.get(); }

    /// Check if the execution context passes the specifier and thread spec
    /// filters. Always returns true if no filters are set.
    bool ExecutionContextPasses(const ExecutionContext &exe_ctx);

    /// Set the thread specifier. The hook takes ownership.
    void SetThreadSpecifier(ThreadSpec *specifier);
    ThreadSpec *GetThreadSpecifier() { return m_thread_spec_up.get(); }

    void SetRunAtInitialStop(bool at_initial_stop) {
      m_at_initial_stop = at_initial_stop;
    }
    bool GetRunAtInitialStop() const { return m_at_initial_stop; }

    // Reaction settings

    void SetAutoContinue(bool auto_continue) {
      m_auto_continue = auto_continue;
    }
    bool GetAutoContinue() const { return m_auto_continue; }

    void SetSuppressOutput(bool suppress_output) {
      m_suppress_output = suppress_output;
    }
    bool GetSuppressOutput() const { return m_suppress_output; }

    // Event handler methods (default no-ops)

    virtual void HandleModuleLoaded(lldb::StreamSP output) {}
    virtual void HandleModuleUnloaded(lldb::StreamSP output) {}

    /// Called when the process stops. Returns a StopHookResult indicating
    /// whether the process should remain stopped or continue.
    virtual StopHook::StopHookResult HandleStop(ExecutionContext &exe_ctx,
                                                lldb::StreamSP output) {
      return StopHook::StopHookResult::NoPreference;
    }

    virtual void GetDescription(Stream &s, lldb::DescriptionLevel level) const;

  protected:
    /// Print the filter portion of the description (AutoContinue, Specifier,
    /// ThreadSpec). Called by subclass GetDescription after printing the
    /// hook-specific content (commands or class).
    void GetFilterDescription(Stream &s, lldb::DescriptionLevel level) const;
    lldb::TargetSP m_target_sp;
    HookKind m_kind;
    bool m_enabled = true;
    uint32_t m_trigger_mask = 0; // No default, triggers must be explicit.

    // Filters
    lldb::SymbolContextSpecifierSP m_sc_specifier_sp;
    std::unique_ptr<ThreadSpec> m_thread_spec_up;
    bool m_at_initial_stop = false;

    // Reaction settings
    bool m_auto_continue = false;
    bool m_suppress_output = false;

    Hook(lldb::TargetSP target_sp, lldb::user_id_t uid, HookKind kind);
  };

  class HookCommandLine : public Hook {
  public:
    ~HookCommandLine() override = default;

    /// Replace the trigger mask. \a mask is a bitwise OR of TriggerBit values.
    void SetTriggerMask(uint32_t mask) { m_trigger_mask = mask; }

    /// Add a trigger to the mask. \a trigger is a single TriggerBit value.
    void AddTrigger(uint32_t trigger) { m_trigger_mask |= trigger; }

    /// Remove a trigger from the mask. \a trigger is a single TriggerBit value.
    void RemoveTrigger(uint32_t trigger) { m_trigger_mask &= ~trigger; }

    /// Return the list of commands that this hook runs.
    StringList &GetCommands() { return m_commands; }

    /// Populate the command list by splitting a single string on newlines.
    void SetActionFromString(const std::string &string);

    /// Populate the command list from a vector of individual command strings.
    void SetActionFromStrings(const std::vector<std::string> &strings);

    void GetDescription(Stream &s, lldb::DescriptionLevel level) const override;
    void HandleModuleLoaded(lldb::StreamSP output) override;
    void HandleModuleUnloaded(lldb::StreamSP output) override;
    StopHook::StopHookResult HandleStop(ExecutionContext &exe_ctx,
                                        lldb::StreamSP output) override;

  private:
    StringList m_commands;

    HookCommandLine(lldb::TargetSP target_sp, lldb::user_id_t uid)
        : Hook(target_sp, uid, HookKind::CommandBased) {}
    friend class Target;
  };

  class HookScripted : public Hook {
  public:
    ~HookScripted() override = default;

    void GetDescription(Stream &s, lldb::DescriptionLevel level) const override;

    void HandleModuleLoaded(lldb::StreamSP output) override;
    void HandleModuleUnloaded(lldb::StreamSP output) override;
    StopHook::StopHookResult HandleStop(ExecutionContext &exe_ctx,
                                        lldb::StreamSP output) override;

    Status SetScriptCallback(const ScriptedMetadata &scripted_metadata);

  private:
    llvm::StringRef GetScriptClassName() const;

    lldb::ScriptedHookInterfaceSP m_interface_sp;

    HookScripted(lldb::TargetSP target_sp, lldb::user_id_t uid)
        : Hook(target_sp, uid, HookKind::ScriptBased) {}
    friend class Target;
  };

  typedef std::shared_ptr<Hook> HookSP;

  HookSP CreateHook(Hook::HookKind kind);

  /// Removes the most recently created hook. Used to roll back a
  /// hook creation when an error occurs (e.g., invalid script class name
  /// or empty interactive input).
  void UndoCreateHook(lldb::user_id_t uid);

  bool RemoveHookByID(lldb::user_id_t uid);

  void RemoveAllHooks();

  HookSP GetHookByID(lldb::user_id_t uid);

  bool SetHookEnabledStateByID(lldb::user_id_t uid, bool enabled);

  void SetAllHooksEnabledState(bool enabled);

  size_t GetNumHooks() const { return m_hooks.size(); }

  HookSP GetHookAtIndex(size_t index);

  void RunModuleHooks(bool is_load);

  /// Add an empty stop hook to the Target's stop hook list, and returns a
  /// shared pointer to the new hook.
  StopHookSP CreateStopHook(StopHook::StopHookKind kind, bool internal = false);

  /// If you tried to create a stop hook, and that failed, call this to
  /// remove the stop hook, as it will also reset the stop hook counter.
  void UndoCreateStopHook(lldb::user_id_t uid);

  // Runs the stop hooks that have been registered for this target.
  // Returns true if the stop hooks cause the target to resume.
  // Pass at_initial_stop if this is the stop where lldb gains
  // control over the process for the first time.
  bool RunStopHooks(bool at_initial_stop = false);

  bool SetSuppresStopHooks(bool suppress) {
    bool old_value = m_suppress_stop_hooks;
    m_suppress_stop_hooks = suppress;
    return old_value;
  }

  bool GetSuppressStopHooks() { return m_suppress_stop_hooks; }

  /// Collect the stop hooks and hooks added while \p collecting is true. We
  /// only collect while we call a module script's
  /// __lldb_module_added_to_target for this target.
  ///
  /// \return
  ///     The previous value.
  bool SetCollectingHooks(bool collecting) {
    std::lock_guard<std::mutex> guard(m_module_added_hooks.mutex);
    return std::exchange(m_module_added_hooks.collecting, collecting);
  }

  bool IsCollectingHooks() const {
    std::lock_guard<std::mutex> guard(m_module_added_hooks.mutex);
    return m_module_added_hooks.collecting;
  }

  /// Run the collected stop hooks and hooks that were added with
  /// --at-initial-stop if the process is stopped, and stop tracking them. A
  /// module's __lldb_module_added_to_target adds such a hook to get hold of
  /// the process as soon as there is one, so when the process already stopped,
  /// the hook shouldn't wait for the next stop. Otherwise, the hook runs at the
  /// initial stop or the next stop as usual, like the stop hooks that any
  /// other script adds, including a module's __lldb_init_module.
  ///
  /// We don't resume the process, whatever the hooks ask: it already stopped,
  /// and resuming it is up to the user.
  void RunCollectedInitialStopHooks();

  bool RemoveStopHookByID(lldb::user_id_t uid);

  void RemoveAllStopHooks();

  StopHookSP GetStopHookByID(lldb::user_id_t uid);

  bool SetStopHookActiveStateByID(lldb::user_id_t uid, bool active_state);

  void SetAllStopHooksActiveState(bool active_state);

  const std::vector<StopHookSP> GetStopHooks(bool internal = false) const;

  lldb::PlatformSP GetPlatform() { return m_platform_sp; }

  void SetPlatform(const lldb::PlatformSP &platform_sp) {
    m_platform_sp = platform_sp;
  }

  SourceManager &GetSourceManager();

  // Methods.
  lldb::SearchFilterSP
  GetSearchFilterForModule(const FileSpec *containingModule);

  lldb::SearchFilterSP
  GetSearchFilterForModuleList(const FileSpecList *containingModuleList);

  lldb::SearchFilterSP
  GetSearchFilterForModuleAndCUList(const FileSpecList *containingModules,
                                    const FileSpecList *containingSourceFiles);

  lldb::REPLSP GetREPL(Status &err, lldb::LanguageType language,
                       const char *repl_options, bool can_create);

  void SetREPL(lldb::LanguageType language, lldb::REPLSP repl_sp);

public:
  StackFrameRecognizerManager &GetFrameRecognizerManager() {
    return *m_frame_recognizer_manager_up;
  }

  void SaveScriptedLaunchInfo(lldb_private::ProcessInfo &process_info);

  /// Get the list of paths that LLDB will consider automatically loading
  /// scripting resources from. Currently whether to load scripts
  /// unconditionally is controlled via the
  /// `target.load-script-from-symbol-file` setting.
  FileSpecList GetSafeAutoLoadPaths() const;

  /// Add a signal for the target.  This will get copied over to the process
  /// if the signal exists on that target.  Only the values with Yes and No are
  /// set, Calculate values will be ignored.
protected:
  struct DummySignalValues {
    LazyBool pass = eLazyBoolCalculate;
    LazyBool notify = eLazyBoolCalculate;
    LazyBool stop = eLazyBoolCalculate;
    DummySignalValues(LazyBool pass, LazyBool notify, LazyBool stop)
        : pass(pass), notify(notify), stop(stop) {}
    DummySignalValues() = default;
  };
  using DummySignalElement = llvm::StringMapEntry<DummySignalValues>;
  static bool UpdateSignalFromDummy(lldb::UnixSignalsSP signals_sp,
                                    const DummySignalElement &element);
  static bool ResetSignalFromDummy(lldb::UnixSignalsSP signals_sp,
                                   const DummySignalElement &element);

public:
  /// Add a signal to the Target's list of stored signals/actions.  These
  /// values will get copied into any processes launched from
  /// this target.
  void AddDummySignal(llvm::StringRef name, LazyBool pass, LazyBool print,
                      LazyBool stop);
  /// Updates the signals in signals_sp using the stored dummy signals.
  /// If warning_stream_sp is not null, if any stored signals are not found in
  /// the current process, a warning will be emitted here.
  void UpdateSignalsFromDummy(lldb::UnixSignalsSP signals_sp,
                              lldb::StreamSP warning_stream_sp);
  /// Clear the dummy signals in signal_names from the target, or all signals
  /// if signal_names is empty.  Also remove the behaviors they set from the
  /// process's signals if it exists.
  void ClearDummySignals(Args &signal_names);
  /// Print all the signals set in this target.
  void PrintDummySignals(Stream &strm, Args &signals);

protected:
  /// The mutex the calling thread must serialize on for its current policy, or
  /// nullptr when that policy bypasses the API mutex entirely.
  std::recursive_mutex *GetAPIMutexForCurrentPolicy();

  /// What the stop hooks that ran at a stop ask us to do with the process.
  enum class StopHooksVote {
    /// No hook asked to continue, or one asked to stay stopped.
    Stop,
    /// At least one hook asked to continue, and none asked to stay stopped.
    Continue,
    /// A hook resumed the process itself.
    AlreadyContinued,
  };

  /// Run \p active_hooks and \p active_unified_hooks at the process's current
  /// stop, on each thread that stopped for a reason. An attach or a core file
  /// may not say which thread stopped, so at the initial stop they run on the
  /// first thread instead.
  StopHooksVote
  RunStopHooksAtCurrentStop(llvm::ArrayRef<StopHookSP> active_hooks,
                            llvm::ArrayRef<HookSP> active_unified_hooks,
                            bool at_initial_stop);

  /// Implementing of ModuleList::Notifier.

  void NotifyModuleAdded(const ModuleList &module_list,
                         const lldb::ModuleSP &module_sp) override;

  void NotifyModuleRemoved(const ModuleList &module_list,
                           const lldb::ModuleSP &module_sp) override;

  void NotifyModuleUpdated(const ModuleList &module_list,
                           const lldb::ModuleSP &old_module_sp,
                           const lldb::ModuleSP &new_module_sp) override;

  void NotifyWillClearList(const ModuleList &module_list) override;

  void NotifyModulesRemoved(lldb_private::ModuleList &module_list) override;

  class Arch {
  public:
    explicit Arch(const ArchSpec &spec);
    const Arch &operator=(const ArchSpec &spec);

    const ArchSpec &GetSpec() const { return m_spec; }
    Architecture *GetPlugin() const { return m_plugin_up.get(); }

  private:
    ArchSpec m_spec;
    std::unique_ptr<Architecture> m_plugin_up;
  };

  // Member variables.
  Debugger &m_debugger;
  lldb::PlatformSP m_platform_sp; ///< The platform for this target.
  std::recursive_mutex m_mutex; ///< An API mutex that is used by the lldb::SB*
                                /// classes make the SB interface thread safe
  /// When the private state thread calls SB API's - usually because it is
  /// running OS plugin or Python ThreadPlan code - it should not block on the
  /// API mutex that is held by the code that kicked off the sequence of events
  /// that led us to run the code.  We hand out this mutex instead when we
  /// detect that code is running on the private state thread.
  std::recursive_mutex m_private_mutex;
  Arch m_arch;
  std::string m_label;
  ModuleList m_images; ///< The list of images for this process (shared
                       /// libraries and anything dynamically loaded).
  /// The marked main executable. Weak, so it can't outlive its image.
  lldb::ModuleWP m_executable_module_wp;
  SummaryStatisticsCache m_summary_statistics_cache;
  SectionLoadHistory m_section_load_history;
  BreakpointList m_breakpoint_list;
  BreakpointList m_internal_breakpoint_list;
  using BreakpointNameMap = llvm::StringMap<std::unique_ptr<BreakpointName>>;
  BreakpointNameMap m_breakpoint_names;

  std::map<lldb::user_id_t, BreakpointResolverOverrideUP>
      m_breakpoint_overrides;
  /// This is the ID that will be handed out for the next added breakpoint
  /// override resolver for this target.
  lldb::user_id_t m_override_id = 0;

  lldb::BreakpointSP m_last_created_breakpoint;
  WatchpointList m_watchpoint_list;
  lldb::WatchpointSP m_last_created_watchpoint;
  // We want to tightly control the process destruction process so we can
  // correctly tear down everything that we need to, so the only class that
  // knows about the process lifespan is this target class.
  lldb::ProcessSP m_process_sp;
  lldb::SearchFilterSP m_search_filter_sp;
  PathMappingList m_image_search_paths;
  TypeSystemMap m_scratch_type_system_map;
  std::map<lldb::LanguageType, bool> m_cant_make_scratch_type_system;

  /// Map of scripted frame provider descriptors for this target.
  /// Keys are the provider descriptor IDs, values are the descriptors.
  /// Insertion order is preserved so that equal-priority providers chain
  /// in registration order.
  llvm::MapVector<uint32_t, ScriptedFrameProviderDescriptor>
      m_frame_provider_descriptors;
  mutable std::recursive_mutex m_frame_provider_descriptors_mutex;
  uint32_t m_next_frame_provider_id = 1;

  typedef std::map<lldb::LanguageType, lldb::REPLSP> REPLMap;
  REPLMap m_repl_map;

  lldb::SourceManagerUP m_source_manager_up;

  typedef std::map<lldb::user_id_t, StopHookSP> StopHookCollection;
  StopHookCollection m_stop_hooks;
  lldb::user_id_t m_stop_hook_next_id;
  std::vector<StopHookSP> m_internal_stop_hooks;
  uint32_t m_latest_stop_hook_id; /// This records the last natural stop at
                                  /// which we ran a stop-hook.
  bool m_valid;
  bool m_suppress_stop_hooks; /// Used to not run stop hooks for expressions

  /// The UUIDs of the modules we auto-loaded scripts for. We keep them when a
  /// module leaves m_images, so a dynamic loader re-adding it doesn't run its
  /// scripts again.
  llvm::SmallDenseSet<UUID> m_loaded_scripts;
  std::mutex m_loaded_scripts_mutex;
  /// The stop hooks and hooks that a module's __lldb_module_added_to_target
  /// adds for this target, collected while it runs, so we can run the ones
  /// added with --at-initial-stop once it returns.
  ///
  /// One ModulesDidLoad call loads its modules' scripts one at a time, on the
  /// calling thread, after reading their symbols in parallel. But the dynamic
  /// loader on the private state thread and an SB API client, for example
  /// with SBTarget::AddModule, can each load scripts for this target at the
  /// same time, so the mutex guards the rest. We only hold it to update these
  /// fields, never while calling out.
  struct ModuleLoadedScriptHooks {
    mutable std::mutex mutex;
    bool collecting = false;
    std::vector<StopHookSP> stop_hooks;
    std::vector<HookSP> hooks;
  };
  ModuleLoadedScriptHooks m_module_added_hooks;
  bool m_is_dummy_target;

  typedef std::map<lldb::user_id_t, HookSP> HookCollection;
  HookCollection m_hooks;
  lldb::user_id_t m_hook_next_id = 0;
  unsigned m_next_persistent_variable_index = 0;
  lldb::user_id_t m_target_unique_id =
      LLDB_INVALID_GLOBALLY_UNIQUE_TARGET_ID; ///< The globally unique ID
                                              /// assigned to this target
  std::string m_target_session_name; ///< The target session name for this
                                     /// target, used to name debugging
                                     /// sessions in DAP.
  /// An optional \a lldb_private::Trace object containing processor trace
  /// information of this target.
  lldb::TraceSP m_trace_sp;
  /// Stores the frame recognizers of this target.
  lldb::StackFrameRecognizerManagerUP m_frame_recognizer_manager_up;
  /// These are used to set the signal state when you don't have a process and
  /// more usefully in the Dummy target where you can't know exactly what
  /// signals you will have.
  llvm::StringMap<DummySignalValues> m_dummy_signals;

  bool m_did_display_scratch_fallback_warning = false;

  lldb::RegisterTypeBuilderSP m_register_type_builder_sp;

  static void ImageSearchPathsChanged(const PathMappingList &path_list,
                                      void *baton);

  // Utilities for `statistics` command.
private:
  // Target metrics storage.
  TargetStats m_stats;

public:
  /// Get metrics associated with this target in JSON format.
  ///
  /// Target metrics help measure timings and information that is contained in
  /// a target. These are designed to help measure performance of a debug
  /// session as well as represent the current state of the target, like
  /// information on the currently modules, currently set breakpoints and more.
  ///
  /// \return
  ///     Returns a JSON value that contains all target metrics.
  llvm::json::Value
  ReportStatistics(const lldb_private::StatisticsOptions &options);

  void ResetStatistics();

  TargetStats &GetStatistics() { return m_stats; }

protected:
  /// Construct with optional file and arch.
  ///
  /// This member is private. Clients must use
  /// TargetList::CreateTarget(const FileSpec*, const ArchSpec*)
  /// so all targets can be tracked from the central target list.
  ///
  /// \see TargetList::CreateTarget(const FileSpec*, const ArchSpec*)
  Target(Debugger &debugger, const ArchSpec &target_arch,
         const lldb::PlatformSP &platform_sp, bool is_dummy_target);

  // Helper function.
  bool ProcessIsValid();

  // Copy breakpoints, stop hooks and so forth from the dummy target:
  void PrimeFromDummyTarget(Target &target);

  void AddBreakpoint(lldb::BreakpointSP breakpoint_sp, bool internal);

  void FinalizeFileActions(ProcessLaunchInfo &info);

  /// Return a recommended size for memory reads at \a addr, optimizing for
  /// cache usage.
  lldb::addr_t GetReasonableReadSize(const Address &addr);

  Target(const Target &) = delete;
  const Target &operator=(const Target &) = delete;

  SectionLoadList &GetSectionLoadList() {
    return m_section_load_history.GetCurrentSectionLoadList();
  }
};

} // namespace lldb_private

#endif // LLDB_TARGET_TARGET_H
