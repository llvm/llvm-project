//===-- FormatManagerTests.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "Plugins/ScriptInterpreter/None/ScriptInterpreterNone.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "TestingSupport/SubsystemRAII.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/DataFormatters/FormatManager.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/Language.h"
#include "lldb/Target/Platform.h"
#include "lldb/ValueObject/ValueObject.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"

#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;

namespace {
/// A language plugin for Ada 83 whose formatters also apply to Ada 95 values.
class MockAda83Language : public Language {
public:
  static Language *CreateInstance(LanguageType language) {
    if (language == eLanguageTypeAda83)
      return new MockAda83Language();
    return nullptr;
  }

  LanguageType GetLanguageType() const override { return eLanguageTypeAda83; }
  bool IsSourceFile(llvm::StringRef file_path) const override { return false; }
  llvm::StringRef GetPluginName() override { return "mock-ada83"; }

  std::vector<LanguageType>
  GetFormatterLanguages(LanguageType language) const override {
    if (language == eLanguageTypeAda95)
      return {eLanguageTypeAda83};
    return Language::GetFormatterLanguages(language);
  }
};

/// A language plugin for COBOL 74 that lets its own formatters and those of
/// Ada 83 apply to Ada 95 values.
class MockCobol74Language : public Language {
public:
  static Language *CreateInstance(LanguageType language) {
    if (language == eLanguageTypeCobol74)
      return new MockCobol74Language();
    return nullptr;
  }

  LanguageType GetLanguageType() const override { return eLanguageTypeCobol74; }
  bool IsSourceFile(llvm::StringRef file_path) const override { return false; }
  llvm::StringRef GetPluginName() override { return "mock-cobol74"; }

  std::vector<LanguageType>
  GetFormatterLanguages(LanguageType language) const override {
    if (language == eLanguageTypeAda95)
      return {eLanguageTypeCobol74, eLanguageTypeAda83};
    return Language::GetFormatterLanguages(language);
  }
};
} // namespace

TEST(FormatManagerTests, CandidateLanguages) {
  ASSERT_TRUE(PluginManager::RegisterPlugin("mock-ada83", "",
                                            MockAda83Language::CreateInstance));
  ASSERT_TRUE(PluginManager::RegisterPlugin(
      "mock-cobol74", "", MockCobol74Language::CreateInstance));
  llvm::scope_exit cleanup{[] {
    PluginManager::UnregisterPlugin(MockAda83Language::CreateInstance);
    PluginManager::UnregisterPlugin(MockCobol74Language::CreateInstance);
  }};

  // By default, a language's formatters apply to its own values.
  std::vector<LanguageType> candidates = {eLanguageTypeAda83};
  EXPECT_EQ(FormatManager::GetCandidateLanguages(eLanguageTypeAda83),
            candidates);

  // The languages come in the order in which Language::ForEach() visits the
  // plugins, and each one only once.
  candidates = {eLanguageTypeAda83, eLanguageTypeCobol74};
  EXPECT_EQ(FormatManager::GetCandidateLanguages(eLanguageTypeAda95),
            candidates);

  // No formatters apply to values of a language that no plugin claims.
  EXPECT_TRUE(
      FormatManager::GetCandidateLanguages(eLanguageTypeFortran77).empty());
}

TEST(FormatManagerTests, CandidateLanguagesFollowPluginChanges) {
  ASSERT_TRUE(PluginManager::RegisterPlugin("mock-ada83", "",
                                            MockAda83Language::CreateInstance));
  llvm::scope_exit cleanup{[] {
    PluginManager::UnregisterPlugin(MockAda83Language::CreateInstance);
    PluginManager::UnregisterPlugin(MockCobol74Language::CreateInstance);
  }};

  std::vector<LanguageType> candidates = {eLanguageTypeAda83};
  EXPECT_EQ(FormatManager::GetCandidateLanguages(eLanguageTypeAda95),
            candidates);

  ASSERT_TRUE(PluginManager::RegisterPlugin(
      "mock-cobol74", "", MockCobol74Language::CreateInstance));
  candidates = {eLanguageTypeAda83, eLanguageTypeCobol74};
  EXPECT_EQ(FormatManager::GetCandidateLanguages(eLanguageTypeAda95),
            candidates);

  ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled("mock-ada83", false));
  candidates = {eLanguageTypeCobol74, eLanguageTypeAda83};
  EXPECT_EQ(FormatManager::GetCandidateLanguages(eLanguageTypeAda95),
            candidates);
  ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled("mock-ada83", true));
  candidates = {eLanguageTypeAda83, eLanguageTypeCobol74};
  EXPECT_EQ(FormatManager::GetCandidateLanguages(eLanguageTypeAda95),
            candidates);

  ASSERT_TRUE(
      PluginManager::UnregisterPlugin(MockCobol74Language::CreateInstance));
  candidates = {eLanguageTypeAda83};
  EXPECT_EQ(FormatManager::GetCandidateLanguages(eLanguageTypeAda95),
            candidates);
}

namespace {
/// A TypeSystemClang whose data formatters also match display names.
class DisplayNameTypeSystem : public TypeSystemClang {
public:
  using TypeSystemClang::TypeSystemClang;
  bool MatchFormattersByDisplayTypeName() const override { return true; }
};
} // namespace

/// Returns a complete struct named Foo in an anonymous namespace.
static CompilerType MakeAnonymousNamespaceStruct(TypeSystemClang &ts) {
  clang::NamespaceDecl *anonymous_namespace = ts.GetUniqueNamespaceDeclaration(
      nullptr, ts.GetTranslationUnitDecl(), OptionalClangModuleID());
  CompilerType type =
      ts.CreateRecordType(anonymous_namespace, OptionalClangModuleID(), "Foo",
                          llvm::to_underlying(clang::TagTypeKind::Struct),
                          lldb::eLanguageTypeC_plus_plus, std::nullopt);
  TypeSystemClang::StartTagDeclarationDefinition(type);
  TypeSystemClang::CompleteTagDeclarationDefinition(type);
  return type;
}

/// Returns the type names that FormatManager looks up formatters for when it
/// formats a value of \p type.
static std::vector<std::string> GetMatchNames(Target &target,
                                              CompilerType type) {
  Scalar value;
  ValueObjectSP valobj = ValueObject::CreateValueObjectFromScalar(
      ExecutionContext(&target, false), value, type, "value");
  std::vector<std::string> names;
  for (const FormattersMatchCandidate &candidate :
       FormatManager::GetPossibleMatches(*valobj, eNoDynamicValues))
    names.push_back(candidate.GetTypeName().str());
  return names;
}

TEST(FormatManagerTests, MatchFormattersByDisplayTypeName) {
  SubsystemRAII<FileSystem, HostInfo, platform_linux::PlatformLinux,
                ScriptInterpreterNone>
      subsystems;
  ArchSpec arch("x86_64-pc-linux");
  Platform::SetHostPlatform(
      platform_linux::PlatformLinux::CreateInstance(true, &arch));
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);
  llvm::scope_exit cleanup{[&] { Debugger::Destroy(debugger_sp); }};
  TargetSP target_sp;
  PlatformSP platform_sp;
  debugger_sp->GetTargetList().CreateTarget(
      *debugger_sp, "", arch, eLoadDependentsNo, platform_sp, target_sp);
  ASSERT_TRUE(target_sp);

  // The display name of the struct leaves out the anonymous namespace.
  auto clang = std::make_shared<TypeSystemClang>("clang", arch.GetTriple());
  CompilerType type = MakeAnonymousNamespaceStruct(*clang);
  ASSERT_EQ(type.GetTypeName(), "(anonymous namespace)::Foo");
  ASSERT_EQ(type.GetDisplayTypeName(), "Foo");

  // By default, formatters only match the type name.
  EXPECT_FALSE(llvm::is_contained(GetMatchNames(*target_sp, type), "Foo"));

  // A type system can let them match the display name too.
  auto display =
      std::make_shared<DisplayNameTypeSystem>("display", arch.GetTriple());
  EXPECT_TRUE(llvm::is_contained(
      GetMatchNames(*target_sp, MakeAnonymousNamespaceStruct(*display)),
      "Foo"));
}
