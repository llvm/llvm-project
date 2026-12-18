//===- llvm/LLVMContext.h - Class for managing "global" state ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares LLVMContext, a container of "global" state in LLVM, such
// as the global type and constant uniquing tables.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_IR_LLVMCONTEXT_H
#define LLVM_IR_LLVMCONTEXT_H

#include "llvm-c/Types.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/IR/DiagnosticHandler.h"
#include "llvm/Support/CBindingWrapping.h"
#include "llvm/Support/Compiler.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace llvm {

class DbgMarker;
class DiagnosticInfo;
enum DiagnosticSeverity : char;
class Function;
class Instruction;
class LLVMContextImpl;
class Module;
class OptPassGate;
namespace cl {
class LibraryOptionsContext;
} // namespace cl
template <typename T> class SmallVectorImpl;
template <typename T> class StringMapEntry;
class StringRef;
class Twine;
class LLVMRemarkStreamer;

namespace remarks {
class RemarkStreamer;
}

namespace vfs {
class FileSystem;
}

namespace SyncScope {

typedef uint8_t ID;

/// Known synchronization scope IDs, which always have the same value.  All
/// synchronization scope IDs that LLVM has special knowledge of are listed
/// here.  Additionally, this scheme allows LLVM to efficiently check for
/// specific synchronization scope ID without comparing strings.
enum {
  /// Synchronized with respect to signal handlers executing in the same thread.
  SingleThread = 0,

  /// Synchronized with respect to all concurrently executing threads.
  System = 1
};

} // end namespace SyncScope

/// This is an important class for using LLVM in a threaded context.  It
/// (opaquely) owns and manages the core "global" data of LLVM's core
/// infrastructure, including the type and constant uniquing tables.
/// LLVMContext itself provides no locking guarantees, so you should be careful
/// to have one context per thread.
class LLVMContext {
public:
  LLVMContextImpl *const pImpl;
  LLVM_ABI LLVMContext(const cl::LibraryOptionsContext *Options = nullptr);
  LLVMContext(const LLVMContext &) = delete;
  LLVMContext &operator=(const LLVMContext &) = delete;
  LLVM_ABI ~LLVMContext();

  // Pinned metadata names, which always have the same value.  This is a
  // compile-time performance optimization, not a correctness optimization.
  enum : unsigned {
#define LLVM_FIXED_MD_KIND(EnumID, Name, Value) EnumID = Value,
#include "llvm/IR/FixedMetadataKinds.def"
#undef LLVM_FIXED_MD_KIND
  };

  /// Known operand bundle tag IDs, which always have the same value.  All
  /// operand bundle tags that LLVM has special knowledge of are listed here.
  /// Additionally, this scheme allows LLVM to efficiently check for specific
  /// operand bundle tags without comparing strings. Keep this in sync with
  /// LLVMContext::LLVMContext().
  enum : unsigned {
#define ATTR(Name, Str, Properties) OB_##Name,
#include "llvm/IR/BundleAttributes.def"
    OB_deopt,                  // "deopt"
    OB_funclet,                // "funclet"
    OB_gc_transition,          // "gc-transition"
    OB_cfguardtarget,          // "cfguardtarget"
    OB_preallocated,           // "preallocated"
    OB_gc_live,                // "gc-live"
    OB_clang_arc_attachedcall, // "clang.arc.attachedcall"
    OB_ptrauth,                // "ptrauth"
    OB_kcfi,                   // "kcfi"
    OB_convergencectrl,        // "convergencectrl"
    OB_deactivation_symbol,    // "deactivation-symbol"
    OB_LastBundleID = OB_deactivation_symbol
  };

  /// getMDKindID - Return a unique non-zero ID for the specified metadata kind.
  /// This ID is uniqued across modules in the current LLVMContext.
  LLVM_ABI unsigned getMDKindID(StringRef Name) const;

  /// getMDKindNames - Populate client supplied SmallVector with the name for
  /// custom metadata IDs registered in this LLVMContext.
  LLVM_ABI void getMDKindNames(SmallVectorImpl<StringRef> &Result) const;

  /// getOperandBundleTags - Populate client supplied SmallVector with the
  /// bundle tags registered in this LLVMContext.  The bundle tags are ordered
  /// by increasing bundle IDs.
  /// \see LLVMContext::getOperandBundleTagID
  LLVM_ABI void getOperandBundleTags(SmallVectorImpl<StringRef> &Result) const;

  /// getOrInsertBundleTag - Returns the Tag to use for an operand bundle of
  /// name TagName.
  LLVM_ABI StringMapEntry<uint32_t> *
  getOrInsertBundleTag(StringRef TagName) const;

  /// getOperandBundleTagID - Maps a bundle tag to an integer ID.  Every bundle
  /// tag registered with an LLVMContext has an unique ID.
  LLVM_ABI uint32_t getOperandBundleTagID(StringRef Tag) const;

  /// getOrInsertSyncScopeID - Maps synchronization scope name to
  /// synchronization scope ID.  Every synchronization scope registered with
  /// LLVMContext has unique ID except pre-defined ones.
  LLVM_ABI SyncScope::ID getOrInsertSyncScopeID(StringRef SSN);

  /// getSyncScopeNames - Populates client supplied SmallVector with
  /// synchronization scope names registered with LLVMContext.  Synchronization
  /// scope names are ordered by increasing synchronization scope IDs.
  LLVM_ABI void getSyncScopeNames(SmallVectorImpl<StringRef> &SSNs) const;

  /// getSyncScopeName - Returns the name of a SyncScope::ID
  /// registered with LLVMContext, if any.
  LLVM_ABI std::optional<StringRef> getSyncScopeName(SyncScope::ID Id) const;

  /// Define the GC for a function
  LLVM_ABI void setGC(const Function &Fn, std::string GCName);

  /// Return the GC for a function
  LLVM_ABI const std::string &getGC(const Function &Fn);

  /// Remove the GC for a function
  LLVM_ABI void deleteGC(const Function &Fn);

  /// Return true if the Context runtime configuration is set to discard all
  /// value names. When true, only GlobalValue names will be available in the
  /// IR.
  LLVM_ABI bool shouldDiscardValueNames() const;

  /// Set the Context runtime configuration to discard all value name (but
  /// GlobalValue). Clients can use this flag to save memory and runtime,
  /// especially in release mode.
  LLVM_ABI void setDiscardValueNames(bool Discard);

  /// Whether there is a string map for uniquing debug info
  /// identifiers across the context.  Off by default.
  LLVM_ABI bool isODRUniquingDebugTypes() const;
  LLVM_ABI void enableDebugTypeODRUniquing();
  LLVM_ABI void disableDebugTypeODRUniquing();

  /// generateMachineFunctionNum - Get a unique number for MachineFunction
  /// that associated with the given Function.
  LLVM_ABI unsigned generateMachineFunctionNum(Function &);

  /// Defines the type of a yield callback.
  /// \see LLVMContext::setYieldCallback.
  using YieldCallbackTy = void (*)(LLVMContext *Context, void *OpaqueHandle);

  /// setDiagnosticHandlerCallBack - This method sets a handler call back
  /// that is invoked when the backend needs to report anything to the user.
  /// The first argument is a function pointer and the second is a context pointer
  /// that gets passed into the DiagHandler.  The third argument should be set to
  /// true if the handler only expects enabled diagnostics.
  ///
  /// LLVMContext doesn't take ownership or interpret either of these
  /// pointers.
  LLVM_ABI void setDiagnosticHandlerCallBack(
      DiagnosticHandler::DiagnosticHandlerTy DiagHandler,
      void *DiagContext = nullptr, bool RespectFilters = false);

  /// setDiagnosticHandler - This method sets unique_ptr to object of
  /// DiagnosticHandler to provide custom diagnostic handling. The first
  /// argument is unique_ptr of object of type DiagnosticHandler or a derived
  /// of that. The second argument should be set to true if the handler only
  /// expects enabled diagnostics.
  ///
  /// Ownership of this pointer is moved to LLVMContextImpl.
  LLVM_ABI void setDiagnosticHandler(std::unique_ptr<DiagnosticHandler> &&DH,
                                     bool RespectFilters = false);

  /// getDiagnosticHandlerCallBack - Return the diagnostic handler call back set by
  /// setDiagnosticHandlerCallBack.
  LLVM_ABI DiagnosticHandler::DiagnosticHandlerTy
  getDiagnosticHandlerCallBack() const;

  /// getDiagnosticContext - Return the diagnostic context set by
  /// setDiagnosticContext.
  LLVM_ABI void *getDiagnosticContext() const;

  /// getDiagHandlerPtr - Returns const raw pointer of DiagnosticHandler set by
  /// setDiagnosticHandler.
  LLVM_ABI const DiagnosticHandler *getDiagHandlerPtr() const;

  /// getDiagnosticHandler - transfers ownership of DiagnosticHandler unique_ptr
  /// to caller.
  LLVM_ABI std::unique_ptr<DiagnosticHandler> getDiagnosticHandler();

  /// Return if a code hotness metric should be included in optimization
  /// diagnostics.
  LLVM_ABI bool getDiagnosticsHotnessRequested() const;
  /// Set if a code hotness metric should be included in optimization
  /// diagnostics.
  LLVM_ABI void setDiagnosticsHotnessRequested(bool Requested);

  LLVM_ABI bool getMisExpectWarningRequested() const;
  LLVM_ABI void setMisExpectWarningRequested(bool Requested);
  LLVM_ABI void
  setDiagnosticsMisExpectTolerance(std::optional<uint32_t> Tolerance);
  LLVM_ABI uint32_t getDiagnosticsMisExpectTolerance() const;

  /// Return the minimum hotness value a diagnostic would need in order
  /// to be included in optimization diagnostics.
  ///
  /// Three possible return values:
  /// 0            - threshold is disabled. Everything will be printed out.
  /// positive int - threshold is set.
  /// UINT64_MAX   - threshold is not yet set, and needs to be synced from
  ///                profile summary. Note that in case of missing profile
  ///                summary, threshold will be kept at "MAX", effectively
  ///                suppresses all remarks output.
  LLVM_ABI uint64_t getDiagnosticsHotnessThreshold() const;

  /// Set the minimum hotness value a diagnostic needs in order to be
  /// included in optimization diagnostics.
  LLVM_ABI void
  setDiagnosticsHotnessThreshold(std::optional<uint64_t> Threshold);

  /// Return if hotness threshold is requested from PSI.
  LLVM_ABI bool isDiagnosticsHotnessThresholdSetFromPSI() const;

  /// The "main remark streamer" used by all the specialized remark streamers.
  /// This streamer keeps generic remark metadata in memory throughout the life
  /// of the LLVMContext. This metadata may be emitted in a section in object
  /// files depending on the format requirements.
  ///
  /// All specialized remark streamers should convert remarks to
  /// llvm::remarks::Remark and emit them through this streamer.
  LLVM_ABI remarks::RemarkStreamer *getMainRemarkStreamer();
  LLVM_ABI const remarks::RemarkStreamer *getMainRemarkStreamer() const;
  LLVM_ABI void setMainRemarkStreamer(
      std::unique_ptr<remarks::RemarkStreamer> MainRemarkStreamer);

  /// The "LLVM remark streamer" used by LLVM to serialize remark diagnostics
  /// comming from IR and MIR passes.
  ///
  /// If it does not exist, diagnostics are not saved in a file but only emitted
  /// via the diagnostic handler.
  LLVM_ABI LLVMRemarkStreamer *getLLVMRemarkStreamer();
  LLVM_ABI const LLVMRemarkStreamer *getLLVMRemarkStreamer() const;
  LLVM_ABI void
  setLLVMRemarkStreamer(std::unique_ptr<LLVMRemarkStreamer> RemarkStreamer);

  /// The virtual filesystem used for inputs.
  /// Clients that enable the IO sandbox must set one to prevent violations.
  LLVM_ABI vfs::FileSystem &getVirtualFileSystem() const;
  LLVM_ABI IntrusiveRefCntPtr<vfs::FileSystem> getVirtualFileSystemPtr() const;
  LLVM_ABI void setVirtualFileSystem(IntrusiveRefCntPtr<vfs::FileSystem> FS);

  /// Opaque, context-scoped cache used by sample profile readers to share
  /// immutable ExtBinary profile buffers and parsed tables across IR and MIR
  /// sample profile loader passes within a single compilation. Type-erased so
  /// lib/IR does not depend on lib/ProfileData.
  LLVM_ABI const std::shared_ptr<void> &getSampleProfileCache() const;
  LLVM_ABI void setSampleProfileCache(std::shared_ptr<void> Cache);

  /// Get the prefix that should be printed in front of a diagnostic of
  ///        the given \p Severity
  LLVM_ABI static const char *
  getDiagnosticMessagePrefix(DiagnosticSeverity Severity);

  /// Report a message to the currently installed diagnostic handler.
  ///
  /// This function returns, in particular in the case of error reporting
  /// (DI.Severity == \a DS_Error), so the caller should leave the compilation
  /// process in a self-consistent state, even though the generated code
  /// need not be correct.
  ///
  /// The diagnostic message will be implicitly prefixed with a severity keyword
  /// according to \p DI.getSeverity(), i.e., "error: " for \a DS_Error,
  /// "warning: " for \a DS_Warning, and "note: " for \a DS_Note.
  LLVM_ABI void diagnose(const DiagnosticInfo &DI);

  /// Registers a yield callback with the given context.
  ///
  /// The yield callback function may be called by LLVM to transfer control back
  /// to the client that invoked the LLVM compilation. This can be used to yield
  /// control of the thread, or perform periodic work needed by the client.
  /// There is no guaranteed frequency at which callbacks must occur; in fact,
  /// the client is not guaranteed to ever receive this callback. It is at the
  /// sole discretion of LLVM to do so and only if it can guarantee that
  /// suspending the thread won't block any forward progress in other LLVM
  /// contexts in the same process.
  ///
  /// At a suspend point, the state of the current LLVM context is intentionally
  /// undefined. No assumptions about it can or should be made. Only LLVM
  /// context API calls that explicitly state that they can be used during a
  /// yield callback are allowed to be used. Any other API calls into the
  /// context are not supported until the yield callback function returns
  /// control to LLVM. Other LLVM contexts are unaffected by this restriction.
  LLVM_ABI void setYieldCallback(YieldCallbackTy Callback, void *OpaqueHandle);

  /// Calls the yield callback (if applicable).
  ///
  /// This transfers control of the current thread back to the client, which may
  /// suspend the current thread. Only call this method when LLVM doesn't hold
  /// any global mutex or cannot block the execution in another LLVM context.
  LLVM_ABI void yield();

  /// emitError - Emit an error message to the currently installed error handler
  /// with optional location information.  This function returns, so code should
  /// be prepared to drop the erroneous construct on the floor and "not crash".
  /// The generated code need not be correct.  The error message will be
  /// implicitly prefixed with "error: " and should not end with a ".".
  LLVM_ABI void emitError(const Instruction *I, const Twine &ErrorStr);
  LLVM_ABI void emitError(const Twine &ErrorStr);

  /// Access the object which can disable optional passes and individual
  /// optimizations at compile time.
  LLVM_ABI OptPassGate &getOptPassGate() const;

  /// Set the object which can disable optional passes and individual
  /// optimizations at compile time.
  ///
  /// The lifetime of the object must be guaranteed to extend as long as the
  /// LLVMContext is used by compilation.
  LLVM_ABI void setOptPassGate(OptPassGate &);

  /// Update the library options used by this context. Deprecated, only for
  /// migration purposes where it is still necessary to update options during
  /// the lifetime of the context.
  LLVM_ABI void setLibraryOptions(const cl::LibraryOptionsContext &);

  /// The library options this context reads in place of their process-wide
  /// values.
  LLVM_ABI const cl::LibraryOptionsContext &getLibraryOptions() const;

  /// Get or set the current "default" target CPU (target-cpu function
  /// attribute). The intent is that compiler frontends will set this to a value
  /// that reflects the attribute that a function would get "by default" without
  /// any specific function attributes, and compiler passes will attach the
  /// attribute to newly created functions that are not associated with a
  /// particular function, such as global initializers.
  /// Function::createWithDefaultAttr() will create functions with this
  /// attribute. This function should only be called by passes that run at
  /// compile time and not by the backend or LTO passes.
  LLVM_ABI StringRef getDefaultTargetCPU();
  LLVM_ABI void setDefaultTargetCPU(StringRef CPU);

  /// Similar to {get,set}DefaultTargetCPU() but for default target-features.
  LLVM_ABI StringRef getDefaultTargetFeatures();
  LLVM_ABI void setDefaultTargetFeatures(StringRef Features);

  /// Key Instructions: update the highest number atom group emitted for any
  /// function.
  LLVM_ABI void updateDILocationAtomGroupWaterline(uint64_t G);

  /// Key Instructions: get the next free atom group number and increment
  /// the global tracker.
  LLVM_ABI uint64_t incNextDILocationAtomGroup();

private:
  // Module needs access to the add/removeModule methods.
  friend class Module;

  // For DbgMarkerTable.
  friend class Instruction;
  friend class LLVMContextImpl;

  /// LLVMContextImpl::DbgMarkers.data(), for inline marker lookup.
  DbgMarker **DbgMarkerTable = nullptr;

  /// addModule - Register a module as being instantiated in this context.  If
  /// the context is deleted, the module will be deleted as well.
  void addModule(Module*);

  /// removeModule - Unregister a module from this context.
  void removeModule(Module *);
};

// Create wrappers for C Binding types (see CBindingWrapping.h).
DEFINE_SIMPLE_CONVERSION_FUNCTIONS(LLVMContext, LLVMContextRef)

/* Specialized opaque context conversions.
 */
inline LLVMContext **unwrap(LLVMContextRef* Tys) {
  return reinterpret_cast<LLVMContext**>(Tys);
}

inline LLVMContextRef *wrap(const LLVMContext **Tys) {
  return reinterpret_cast<LLVMContextRef*>(const_cast<LLVMContext**>(Tys));
}

/// Get the deprecated global context for use by the C API.
LLVM_ABI LLVMContextRef getGlobalContextForCAPI();

} // end namespace llvm

#endif // LLVM_IR_LLVMCONTEXT_H
