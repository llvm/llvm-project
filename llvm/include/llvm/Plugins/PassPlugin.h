//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This defines the public entry point for new-PM pass plugins.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_PLUGINS_PASSPLUGIN_H
#define LLVM_PLUGINS_PASSPLUGIN_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/VirtualFileSystemFwd.h"
#include <cstdint>
#include <memory>
#include <string>

namespace llvm {
class Module;
class ModuleSummaryIndex;
class PassBuilder;
class TargetMachine;

/// A loaded pass plugin. This class is supposed to be subclassed out by plugin
/// implementors; virtual functions provide extension points that are invoked by
/// the driver. Hosts may invoke callbacks concurrently, e.g. for parallel
/// ThinLTO backends, so plugins must guard any state they share between
/// invocations.
class LLVM_ABI PassPlugin {
  StringRef Name;

public:
  /// Set a meaningful name of the plugin. -plugin-arg=<PluginName>,<arg> passes
  /// <arg> to the plugin with this name.
  PassPlugin(llvm::StringRef Name) : Name(Name) {}
  virtual ~PassPlugin();

  /// Attempts to load a pass plugin from a given file.
  ///
  /// \returns Returns an error if either the library cannot be found or loaded,
  /// there is no public entry point, or the plugin implements the wrong API
  /// version.
  static Expected<std::unique_ptr<PassPlugin>> load(StringRef Filename);

  StringRef getName() const { return Name; }

  /// The callback for registering plugin passes with a PassBuilder.
  virtual void registerPassBuilderCallbacks(PassBuilder &PB) {}

  /// Invoke the pre-codegen callback. Keep the signature in sync with
  /// llvm::runCodeGenPipeline().
  ///
  /// Callback called before running the back-end passes on the module. The
  /// callback can generate code itself by writing the expected output to OS
  /// and returning true to prevent the default pipeline and further plugin
  /// callbacks from running. DwoOS behaves the same way with respect to the
  /// return value. It is null unless the .dwo contents go to a separate file.
  ///
  /// The parameters match those of \c llvm::runCodeGenPipeline(), so the
  /// callback can forward them to run an LLVM-based pipeline of its own.
  /// Both signatures must be kept in lockstep.
  ///
  /// The callback might be invoked from a worker thread, so exiting inside the
  /// callback is unsafe. Failures should be reported through the module's
  /// context instead and return false.
  virtual bool preCodeGenCallback(TargetMachine &TM, Module &M,
                                  raw_pwrite_stream &OS,
                                  raw_pwrite_stream *DwoOS,
                                  CodeGenFileType CGFT, bool DisableVerify,
                                  bool DisableSimplifyLibCalls,
                                  const ModuleSummaryIndex *MSI,
                                  IntrusiveRefCntPtr<vfs::FileSystem> VFS) {
    return false;
  }

  /// Callback receiving the arguments given to the plugin, e.g. by
  /// -plugin-arg=<PluginName>,<arg>, in order.
  virtual Error parseArguments(ArrayRef<const char *> Args) {
    if (Args.empty())
      return Error::success();
    return createStringError("pass plugin '" + Twine(Name) +
                             "' does not accept arguments");
  }
};

/// \macro LLVM_PLUGIN_API_VERSION
#define LLVM_PLUGIN_API_VERSION (LLVM_VERSION_MAJOR * 100 + LLVM_VERSION_MINOR)

extern "C" {
/// Information about the plugin required to load its passes
struct PassPluginLibraryInfo {
  /// The LLVM API version this plugin is compiled aggainst, should be \c
  /// LLVM_PLUGIN_API_VERSION. As plugins use the C++ API, they must be compiled
  /// against the same version of LLVM. This field provides some guard rails
  /// against accidentally loading incompatible plugins, which can lead to
  /// crashes/misbehavior that could otherwise be hard to identify.
  uint32_t APIVersion;
  /// Callback to create a new instance of the PassPlugin subclass.
  std::unique_ptr<PassPlugin> (*Instantiate)();
};
}

/// Convenience function to create a PassPluginLibraryInfo for a PassPlugin
/// subclass. Intended to be returned from \c llvmGetPassPluginInfo.
template <typename T> static PassPluginLibraryInfo getPassPluginLibraryInfo() {
  return PassPluginLibraryInfo{LLVM_PLUGIN_API_VERSION,
                               []() -> std::unique_ptr<PassPlugin> {
                                 return std::unique_ptr<PassPlugin>(new T());
                               }};
}

/// Passes each "<PluginName>,<arg>" in \p Args to the \c ParseArguments
/// callback of the extension in \p Infos with that name. Two extensions with
/// the same name are an error.
LLVM_ABI Error passPluginArguments(ArrayRef<PassPlugin *> Plugins,
                                   ArrayRef<std::string> Args);
// Convenience function for unique pointer arrays.
LLVM_ABI Error passPluginArguments(
    ArrayRef<std::unique_ptr<PassPlugin>> Plugins, ArrayRef<std::string> Args);
} // namespace llvm

/// The public entry point for a pass plugin.
///
/// When a plugin is loaded by the driver, it will call this entry point to
/// obtain information about this plugin and about how to register its passes.
/// This function needs to be implemented by the plugin and should return the
/// result of \c getPassPluginLibraryInfo. Example:
///
/// ```
/// class MyPassPlugin : public PassPlugin {
/// public:
///   MyPassPlugin() : PassPlugin("MyPass") {}
///   void registerPassBuilderCallbacks(PassBuilder &PB) override { /* ... */ }
/// };
/// extern "C" ::llvm::PassPluginLibraryInfo LLVM_ATTRIBUTE_WEAK
/// llvmGetPassPluginInfo() {
///   return getPassPluginLibraryInfo<MyPassPlugin>();
/// }
/// ```
extern "C" LLVM_ABI_EXPORT ::llvm::PassPluginLibraryInfo LLVM_ATTRIBUTE_WEAK
llvmGetPassPluginInfo();

#endif /* LLVM_PLUGINS_PASSPLUGIN_H */
