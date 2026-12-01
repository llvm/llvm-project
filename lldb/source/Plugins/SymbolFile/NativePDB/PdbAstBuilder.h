//===-- PdbAstBuilder.h -----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_SYMBOLFILE_NATIVEPDB_PDBASTBUILDER_H
#define LLDB_SOURCE_PLUGINS_SYMBOLFILE_NATIVEPDB_PDBASTBUILDER_H

#include "lldb/Symbol/CompilerDecl.h"
#include "lldb/Symbol/CompilerDeclContext.h"
#include "lldb/Symbol/CompilerType.h"
#include "lldb/Symbol/SourceModule.h"
#include "lldb/Symbol/Type.h"
#include "lldb/lldb-types.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ExtensibleRTTI.h"

#include "PdbSymUid.h"

#include <memory>
#include <string>
#include <vector>

namespace lldb_private {
class Stream;
class TypeSystem;

namespace npdb {

/// Builds the types of a type system from PDB. Plugins provide a builder for
/// their type system with RegisterPlugin(), and each type system has one
/// builder, which GetBuilder() creates on first use.
class PdbAstBuilder : public llvm::RTTIExtends<PdbAstBuilder, llvm::RTTIRoot> {
public:
  /// LLVM RTTI support
  static char ID;

  /// Returns a new builder for \p type_system, or nullptr if the plugin
  /// doesn't build the types of \p type_system.
  typedef std::unique_ptr<PdbAstBuilder> (*CreateInstanceCallback)(
      TypeSystem &type_system);

  static void RegisterPlugin(CreateInstanceCallback create_callback);

  /// Undoes one RegisterPlugin() of \p create_callback.
  static void UnregisterPlugin(CreateInstanceCallback create_callback);

  /// Returns the builder of \p type_system, or nullptr if no plugin builds
  /// the types of \p type_system. The first plugin that supports
  /// \p type_system creates the builder on first use, and may ask for the
  /// builder of another type system while it does.
  static PdbAstBuilder *GetBuilder(TypeSystem &type_system);

  virtual ~PdbAstBuilder() = default;

  virtual CompilerDecl GetOrCreateDeclForUid(PdbSymUid uid) = 0;
  virtual CompilerDeclContext GetOrCreateDeclContextForUid(PdbSymUid uid) = 0;
  virtual CompilerDeclContext GetParentDeclContext(PdbSymUid uid) = 0;

  virtual void EnsureFunction(PdbCompilandSymId func_id) = 0;
  virtual void EnsureInlinedFunction(PdbCompilandSymId inlinesite_id) = 0;
  virtual void EnsureBlock(PdbCompilandSymId block_id) = 0;
  virtual void EnsureVariable(PdbCompilandSymId scope_id,
                              PdbCompilandSymId var_id) = 0;
  virtual void EnsureVariable(PdbGlobalSymId var_id) = 0;

  virtual CompilerType GetOrCreateType(PdbTypeSymId type) = 0;
  virtual CompilerType GetOrCreateTypedefType(PdbGlobalSymId id) = 0;
  virtual bool CompleteType(CompilerType ct) = 0;

  virtual void ParseDeclsForContext(CompilerDeclContext context) = 0;

  virtual CompilerDeclContext FindNamespaceDecl(CompilerDeclContext parent_ctx,
                                                llvm::StringRef name) = 0;

  /// Convert a CodeView qualified name into the spelling used by the
  /// language of this AST (e.g. anonymous namespaces).
  virtual std::string GetQualifiedName(llvm::StringRef name) = 0;

  /// Append the modules imported by the compile unit `cu_id`.
  virtual bool
  ParseImportedModules(PdbCompilandId cu_id,
                       std::vector<SourceModule> &imported_modules) {
    return false;
  }

  virtual std::vector<CompilerContext>
  GetCompilerContextForUID(PdbCompilandSymId id) {
    return {};
  }

  virtual void Dump(Stream &stream, llvm::StringRef filter,
                    bool show_color) = 0;
};

} // namespace npdb
} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_SYMBOLFILE_NATIVEPDB_PDBASTBUILDER_H
