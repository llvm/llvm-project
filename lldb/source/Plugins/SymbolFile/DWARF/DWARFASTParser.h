//===-- DWARFASTParser.h ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_SYMBOLFILE_DWARF_DWARFASTPARSER_H
#define LLDB_SOURCE_PLUGINS_SYMBOLFILE_DWARF_DWARFASTPARSER_H

#include "DWARFDefines.h"
#include "lldb/Core/PluginInterface.h"
#include "lldb/Symbol/CompilerDecl.h"
#include "lldb/Symbol/CompilerDeclContext.h"
#include "lldb/Symbol/SymbolFile.h"
#include "lldb/lldb-enumerations.h"
#include "llvm/Support/ExtensibleRTTI.h"
#include <memory>
#include <optional>

namespace lldb_private {
class CompileUnit;
class ExecutionContext;
class TypeSystem;
}

namespace lldb_private::plugin {
namespace dwarf {
class DWARFDIE;
class SymbolFileDWARF;

/// Parses DWARF into the types of a type system. Plugins provide a parser for
/// their type system with RegisterPlugin(), and each type system has one
/// parser, which GetParser() creates on first use.
class DWARFASTParser
    : public llvm::RTTIExtends<DWARFASTParser, llvm::RTTIRoot> {
public:
  /// LLVM RTTI support
  static char ID;

  /// Returns a new parser for \p type_system, or nullptr if the plugin doesn't
  /// parse DWARF into \p type_system.
  typedef std::unique_ptr<DWARFASTParser> (*CreateInstanceCallback)(
      TypeSystem &type_system);

  static void RegisterPlugin(CreateInstanceCallback create_callback);

  /// Undoes one RegisterPlugin() of \p create_callback.
  static void UnregisterPlugin(CreateInstanceCallback create_callback);

  /// Returns the parser of \p type_system, or nullptr if no plugin parses DWARF
  /// into \p type_system. The first plugin that supports \p type_system
  /// creates the parser on first use, and may ask for the parser of another
  /// type system while it does.
  static DWARFASTParser *GetParser(TypeSystem &type_system);

  virtual ~DWARFASTParser() = default;

  virtual lldb::TypeSP ParseTypeFromDWARF(const SymbolContext &sc,
                                          const DWARFDIE &die,
                                          bool *type_is_new_ptr) = 0;

  virtual ConstString ConstructDemangledNameFromDWARF(const DWARFDIE &die) = 0;

  virtual Function *ParseFunctionFromDWARF(CompileUnit &comp_unit,
                                           const DWARFDIE &die,
                                           AddressRanges ranges) = 0;

  virtual bool CompleteTypeFromDWARF(const DWARFDIE &die, Type *type,
                                     const CompilerType &compiler_type) = 0;

  virtual CompilerDecl GetDeclForUIDFromDWARF(const DWARFDIE &die) = 0;

  virtual CompilerDeclContext
  GetDeclContextForUIDFromDWARF(const DWARFDIE &die) = 0;

  virtual CompilerDeclContext
  GetDeclContextContainingUIDFromDWARF(const DWARFDIE &die) = 0;

  virtual void EnsureAllDIEsInDeclContextHaveBeenParsed(
      CompilerDeclContext decl_context) = 0;

  virtual std::string GetDIEClassTemplateParams(DWARFDIE die) = 0;

  /// Returns true if this parser can complete \p compiler_type via an AST
  /// importer (i.e. the type was minimally imported from another AST).
  /// The type might not actually be complete in the other AST.
  virtual bool CanCompleteTypeFromImporter(const CompilerType &compiler_type) {
    return false;
  }

  /// Completes \p compiler_type via the parser's AST importer. Returns true if
  /// the type was completed. Only valid to call when
  /// CanCompleteTypeFromImporter() returned true.
  virtual bool CompleteTypeFromImporter(const CompilerType &compiler_type) {
    return false;
  }

  /// Records that \p def_die is the definition DIE for the forward-declared
  /// \p decl_die, so later lookups resolve to the definition.
  virtual void MapDeclDIEToDefDIE(const DWARFDIE &decl_die,
                                  const DWARFDIE &def_die) {}

  /// Returns the parser-specific declaration context cached for \p die, or
  /// nullptr.
  virtual void *GetCachedDeclContext(const DWARFDIE &die) { return nullptr; }

  /// Associates \p die with the opaque decl context \p decl_ctx previously
  /// obtained from GetCachedDeclContext.
  virtual void LinkCachedDeclContextToDIE(void *decl_ctx, const DWARFDIE &die) {
  }

  static std::optional<SymbolFile::ArrayInfo>
  ParseChildArrayInfo(const DWARFDIE &parent_die,
                      const ExecutionContext *exe_ctx = nullptr);

  lldb_private::Type *GetTypeForDIE(const DWARFDIE &die);

  static lldb::AccessType GetAccessTypeFromDWARF(uint32_t dwarf_accessibility);

  static DWARFDIE GetAnnotation(const DWARFDIE &die, llvm::StringRef name);
};
} // namespace dwarf
} // namespace lldb_private::plugin

#endif // LLDB_SOURCE_PLUGINS_SYMBOLFILE_DWARF_DWARFASTPARSER_H
