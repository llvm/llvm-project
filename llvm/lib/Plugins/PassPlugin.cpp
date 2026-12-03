//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Plugins/PassPlugin.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>

using namespace llvm;

PassPlugin::~PassPlugin() = default;

Expected<std::unique_ptr<PassPlugin>> PassPlugin::load(StringRef Filename) {
  std::string Error;
  auto Library =
      sys::DynamicLibrary::getPermanentLibrary(Filename.str().c_str(), &Error);
  if (!Library.isValid())
    return make_error<StringError>(Twine("Could not load library '") +
                                       Filename + "': " + Error,
                                   inconvertibleErrorCode());

  // llvmGetPassPluginInfo should be resolved to the definition from the plugin
  // we are currently loading.
  intptr_t getDetailsFn =
      (intptr_t)Library.getAddressOfSymbol("llvmGetPassPluginInfo");

  if (!getDetailsFn)
    // If the symbol isn't found, this is probably a legacy plugin, which is an
    // error
    return make_error<StringError>(Twine("Plugin entry point not found in '") +
                                       Filename + "'. Is this a legacy plugin?",
                                   inconvertibleErrorCode());

  PassPluginLibraryInfo Info =
      reinterpret_cast<decltype(llvmGetPassPluginInfo) *>(getDetailsFn)();

  if (Info.APIVersion != LLVM_PLUGIN_API_VERSION || !Info.Instantiate)
    return make_error<StringError>(
        Twine("Wrong API version on plugin '") + Filename + "'. Got version " +
            Twine(Info.APIVersion) + ", supported version is " +
            Twine(LLVM_PLUGIN_API_VERSION) + ".",
        inconvertibleErrorCode());

  return Info.Instantiate();
}

Error llvm::passPluginArguments(ArrayRef<PassPlugin *> Plugins,
                                ArrayRef<std::string> Args) {
  DenseMap<StringRef, unsigned> Index;
  for (auto [I, Plugin] : enumerate(Plugins))
    if (!Index.try_emplace(Plugin->getName(), I).second)
      return createStringError("multiple pass plugins are named '" +
                               Twine(Plugin->getName()) + "'");
  // ParseArguments takes argv-style C strings. The argument is the suffix of
  // Arg after the first comma, so it is NUL-terminated and needs no copy.
  SmallVector<SmallVector<const char *, 0>, 0> PluginArgs(Plugins.size());
  for (const std::string &Arg : Args) {
    auto [Name, Rest] = StringRef(Arg).split(',');
    // Rest is null without a comma and empty for an empty argument.
    if (!Rest.data())
      return createStringError("expected <plugin>,<arg>, got '" + Arg + "'");
    auto It = Index.find(Name);
    if (It == Index.end())
      return createStringError("no pass plugin named '" + Name + "' is loaded");
    PluginArgs[It->second].push_back(Rest.data());
  }
  for (auto [Plugin, PArgs] : zip_equal(Plugins, PluginArgs)) {
    if (PArgs.empty())
      continue;
    if (Error E = Plugin->parseArguments(PArgs))
      return E;
  }
  return Error::success();
}

Error llvm::passPluginArguments(ArrayRef<std::unique_ptr<PassPlugin>> Plugins,
                                ArrayRef<std::string> Args) {
  return passPluginArguments(
      map_to_vector(Plugins, [](const auto &P) { return P.get(); }), Args);
}
