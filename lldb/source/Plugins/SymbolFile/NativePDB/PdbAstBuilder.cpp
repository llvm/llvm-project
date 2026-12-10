//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PdbAstBuilder.h"

#include "lldb/Symbol/TypeSystem.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <mutex>

using namespace lldb_private;
using namespace lldb_private::npdb;

char PdbAstBuilder::ID;

namespace {
/// The create callbacks of the plugins that provide PDB AST builders.
struct BuilderPlugins {
  std::mutex mutex;
  llvm::SmallVector<PdbAstBuilder::CreateInstanceCallback> create_callbacks;
};
} // namespace

static BuilderPlugins &GetBuilderPlugins() {
  static BuilderPlugins g_plugins;
  return g_plugins;
}

void PdbAstBuilder::RegisterPlugin(CreateInstanceCallback create_callback) {
  BuilderPlugins &plugins = GetBuilderPlugins();
  std::lock_guard<std::mutex> guard(plugins.mutex);
  plugins.create_callbacks.push_back(create_callback);
}

void PdbAstBuilder::UnregisterPlugin(CreateInstanceCallback create_callback) {
  BuilderPlugins &plugins = GetBuilderPlugins();
  std::lock_guard<std::mutex> guard(plugins.mutex);
  auto it = llvm::find(plugins.create_callbacks, create_callback);
  if (it != plugins.create_callbacks.end())
    plugins.create_callbacks.erase(it);
}

/// Returns a copy of the create callbacks, so that creating a builder can ask
/// for the builder of another type system without deadlocking.
static llvm::SmallVector<PdbAstBuilder::CreateInstanceCallback>
GetCreateCallbacks() {
  BuilderPlugins &plugins = GetBuilderPlugins();
  std::lock_guard<std::mutex> guard(plugins.mutex);
  return plugins.create_callbacks;
}

PdbAstBuilder *PdbAstBuilder::GetBuilder(TypeSystem &type_system) {
  return type_system.GetOrCreateSymbolFileParser<PdbAstBuilder>(
      [&]() -> std::unique_ptr<PdbAstBuilder> {
        for (CreateInstanceCallback create_callback : GetCreateCallbacks())
          if (std::unique_ptr<PdbAstBuilder> new_builder =
                  create_callback(type_system))
            return new_builder;
        return nullptr;
      });
}
