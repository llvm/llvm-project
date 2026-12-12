//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Host/ScriptInterpreterRuntimeLoader.h"
#include "lldb/Host/Config.h"
#include "lldb/lldb-runtime-loader.h"
#include "llvm/Support/ErrorHandling.h"

#include <map>
#include <mutex>
#include <string>

namespace lldb_private {

ScriptInterpreterRuntimeLoader::~ScriptInterpreterRuntimeLoader() = default;

#if !LLDB_ENABLE_PYTHON
llvm::Expected<ScriptInterpreterRuntimeLoader &>
ScriptInterpreterRuntimeLoader::Get(lldb::ScriptLanguage language) {
  switch (language) {
  case lldb::eScriptLanguagePython:
    return llvm::createStringError(
        "this build of LLDB does not include Python support");
  case lldb::eScriptLanguageLua:
  case lldb::eScriptLanguageNone:
  case lldb::eScriptLanguageUnknown:
    return llvm::createStringError(
        "no runtime loader for the requested script language");
  }
  llvm_unreachable("unhandled ScriptLanguage");
}
#endif

} // namespace lldb_private

const char *lldb::LoadScriptInterpreterRuntime(lldb::ScriptLanguage language) {
  static std::mutex mutex;
  static std::map<lldb::ScriptLanguage, std::string> results;

  std::lock_guard<std::mutex> guard(mutex);
  auto [it, inserted] = results.try_emplace(language);
  if (inserted) {
    llvm::Expected<lldb_private::ScriptInterpreterRuntimeLoader &> loader =
        lldb_private::ScriptInterpreterRuntimeLoader::Get(language);
    if (llvm::Error error = loader ? loader->Load() : loader.takeError())
      it->second = llvm::toString(std::move(error));
  }
  return it->second.empty() ? nullptr : it->second.c_str();
}
