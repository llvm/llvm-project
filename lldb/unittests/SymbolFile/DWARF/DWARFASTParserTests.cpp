//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/SymbolFile/DWARF/DWARFASTParser.h"
#include "Plugins/SymbolFile/DWARF/DWARFASTParserClang.h"
#include "Plugins/SymbolFile/DWARF/DWARFASTParserFortran.h"
#include "Plugins/SymbolFile/DWARF/SymbolFileDWARF.h"
#include "Plugins/TypeSystem/Fortran/TypeSystemFortran.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/Symbol/ClangTestUtils.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "llvm/ADT/ScopeExit.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::plugin::dwarf;

namespace {
/// The type system whose parser MockFortranParser asks for while it creates
/// itself, or nullptr.
TypeSystem *g_other_type_system = nullptr;

/// A DWARF AST parser for TypeSystemFortran from outside SymbolFileDWARF.
class MockFortranParser
    : public llvm::RTTIExtends<MockFortranParser, DWARFASTParser> {
public:
  static char ID;

  static std::unique_ptr<DWARFASTParser>
  CreateInstance(TypeSystem &type_system) {
    if (!llvm::isa<TypeSystemFortran>(type_system))
      return nullptr;
    if (g_other_type_system)
      DWARFASTParser::GetParser(*g_other_type_system);
    return std::make_unique<MockFortranParser>();
  }

  TypeSP ParseTypeFromDWARF(const SymbolContext &sc, const DWARFDIE &die,
                            bool *type_is_new_ptr) override {
    return {};
  }
  ConstString ConstructDemangledNameFromDWARF(const DWARFDIE &die) override {
    return {};
  }
  Function *ParseFunctionFromDWARF(CompileUnit &comp_unit, const DWARFDIE &die,
                                   AddressRanges ranges) override {
    return nullptr;
  }
  bool CompleteTypeFromDWARF(const DWARFDIE &die, Type *type,
                             const CompilerType &compiler_type) override {
    return false;
  }
  CompilerDecl GetDeclForUIDFromDWARF(const DWARFDIE &die) override {
    return {};
  }
  CompilerDeclContext
  GetDeclContextForUIDFromDWARF(const DWARFDIE &die) override {
    return {};
  }
  CompilerDeclContext
  GetDeclContextContainingUIDFromDWARF(const DWARFDIE &die) override {
    return {};
  }
  void EnsureAllDIEsInDeclContextHaveBeenParsed(
      CompilerDeclContext decl_context) override {}
  std::string GetDIEClassTemplateParams(DWARFDIE die) override { return {}; }
  bool CanCompleteTypeFromImporter(const CompilerType &compiler_type) override {
    return false;
  }
  bool CompleteTypeFromImporter(const CompilerType &compiler_type) override {
    return false;
  }
  void MapDeclDIEToDefDIE(const DWARFDIE &decl_die,
                          const DWARFDIE &def_die) override {}
  void *GetCachedDeclContext(const DWARFDIE &die) override { return nullptr; }
  void LinkCachedDeclContextToDIE(void *decl_ctx,
                                  const DWARFDIE &die) override {}
};

char MockFortranParser::ID;
} // namespace

TEST(DWARFASTParserTest, GetParser) {
  SubsystemRAII<FileSystem, HostInfo, SymbolFileDWARF> subsystems;

  // SymbolFileDWARF provides the parsers for TypeSystemClang and
  // TypeSystemFortran, and each type system has one parser.
  clang_utils::TypeSystemClangHolder holder("ast");
  DWARFASTParser *clang_parser = DWARFASTParser::GetParser(*holder.GetAST());
  EXPECT_TRUE(llvm::isa_and_nonnull<DWARFASTParserClang>(clang_parser));
  EXPECT_EQ(DWARFASTParser::GetParser(*holder.GetAST()), clang_parser);
  auto fortran = std::make_shared<TypeSystemFortran>();
  EXPECT_TRUE(llvm::isa_and_nonnull<DWARFASTParserFortran>(
      DWARFASTParser::GetParser(*fortran)));

  // Without a plugin for it, a type system has no parser.
  DWARFASTParser::UnregisterPlugin(DWARFASTParserFortran::CreateInstance);
  fortran = std::make_shared<TypeSystemFortran>();
  EXPECT_EQ(DWARFASTParser::GetParser(*fortran), nullptr);

  // A plugin outside SymbolFileDWARF can provide the parser.
  DWARFASTParser::RegisterPlugin(MockFortranParser::CreateInstance);
  llvm::scope_exit cleanup{[] {
    DWARFASTParser::UnregisterPlugin(MockFortranParser::CreateInstance);
  }};
  DWARFASTParser *fortran_parser = DWARFASTParser::GetParser(*fortran);
  EXPECT_TRUE(llvm::isa_and_nonnull<MockFortranParser>(fortran_parser));
  EXPECT_EQ(DWARFASTParser::GetParser(*fortran), fortran_parser);
  EXPECT_EQ(DWARFASTParser::GetParser(*holder.GetAST()), clang_parser);

  // Unregistering a plugin undoes one registration of it, so that nested
  // initializations of SymbolFileDWARF keep the parsers registered.
  DWARFASTParser::RegisterPlugin(MockFortranParser::CreateInstance);
  DWARFASTParser::UnregisterPlugin(MockFortranParser::CreateInstance);
  fortran = std::make_shared<TypeSystemFortran>();
  EXPECT_TRUE(llvm::isa_and_nonnull<MockFortranParser>(
      DWARFASTParser::GetParser(*fortran)));
}

TEST(DWARFASTParserTest, GetParserWhileCreatingParser) {
  SubsystemRAII<FileSystem, HostInfo, SymbolFileDWARF> subsystems;
  DWARFASTParser::UnregisterPlugin(DWARFASTParserFortran::CreateInstance);
  DWARFASTParser::RegisterPlugin(MockFortranParser::CreateInstance);
  clang_utils::TypeSystemClangHolder holder("ast");
  g_other_type_system = holder.GetAST();
  llvm::scope_exit cleanup{[] {
    g_other_type_system = nullptr;
    DWARFASTParser::UnregisterPlugin(MockFortranParser::CreateInstance);
  }};

  // Creating the parser of one type system can create the parser of another.
  auto fortran = std::make_shared<TypeSystemFortran>();
  EXPECT_EQ(holder.GetAST()->GetSymbolFileParser<DWARFASTParser>(), nullptr);
  EXPECT_TRUE(llvm::isa_and_nonnull<MockFortranParser>(
      DWARFASTParser::GetParser(*fortran)));
  EXPECT_TRUE(llvm::isa_and_nonnull<DWARFASTParserClang>(
      holder.GetAST()->GetSymbolFileParser<DWARFASTParser>()));
}
