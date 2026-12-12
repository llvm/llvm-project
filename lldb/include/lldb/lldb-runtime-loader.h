//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_LLDB_RUNTIME_LOADER_H
#define LLDB_LLDB_RUNTIME_LOADER_H

#include "lldb/lldb-enumerations.h"

namespace lldb {

/// Loads the runtime that the script interpreter for \p language depends on
/// (e.g. the Python shared library) into the current process.
///
/// This function is not exported from liblldb. It is provided by the
/// lldbHostScriptInterpreterRuntimeLoader static library, so that tools which
/// delay-load liblldb can call it before liblldb is loaded. liblldb may have
/// direct imports from the runtime, so this must happen before the first call
/// into liblldb for the runtime to be found through LLDB's search rules rather
/// than the platform's default library search order.
///
/// The first call for a given language performs the search, and later calls
/// return the same result. This function is thread-safe.
///
/// \param[in] language
///     The script language whose runtime should be loaded.
///
/// \return
///     nullptr if the runtime was loaded or was already present in the
///     process. Otherwise, a NUL-terminated description of the failure,
///     which remains valid for the lifetime of the process.
const char *LoadScriptInterpreterRuntime(lldb::ScriptLanguage language);

} // namespace lldb

#endif // LLDB_LLDB_RUNTIME_LOADER_H
