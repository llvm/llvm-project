//===------- ReexportsTest.cpp - Unit tests for symbol aliases/reexports --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/Reexports.h"
#include "OrcTestCommon.h"
#include "llvm/ExecutionEngine/Orc/AbsoluteSymbols.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::orc;

class ReexportsMUTest : public CoreAPIsBasedStandardTest {};
class ReexportsHelpersTest : public CoreAPIsBasedStandardTest {};
class ReexportsGeneratorTest : public CoreAPIsBasedStandardTest {};

namespace {

TEST_F(ReexportsMUTest, BasicWithinJITDylib) {
  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}, {Bar, BarSym}})));
  cantFail(JD.define(symbolAliases({{Baz, {Foo, JITSymbolFlags::Exported}},
                                    {Qux, {Bar, JITSymbolFlags::Weak}}})));
  cantFail(JD.define(absoluteSymbols({{Qux, QuxSym}})));

  auto Result =
      ES.lookup(makeJITDylibSearchOrder(&JD), SymbolLookupSet({Baz, Qux}));
  EXPECT_TRUE(!!Result) << "Unexpected lookup failure";
  EXPECT_EQ(Result->count(Baz), 1U) << "No result for \"baz\"";
  EXPECT_EQ(Result->count(Qux), 1U) << "No result for \"qux\"";
  EXPECT_EQ((*Result)[Baz].getAddress(), FooSym.getAddress())
      << "\"Baz\"'s address should match \"Foo\"'s";
  EXPECT_EQ((*Result)[Qux].getAddress(), QuxSym.getAddress())
      << "The \"Qux\" alias should have been overriden";
}

TEST_F(ReexportsMUTest, BasicAcrossJITDylibs) {
  // Test that the basic use case of re-exporting a single symbol from another
  // JITDylib works.
  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}})));

  auto &JD2 = ES.createBareJITDylib("JD2");

  cantFail(JD2.define(reexports(JD, {{Bar, {Foo, BarSym.getFlags()}}})));

  auto Result = cantFail(ES.lookup(makeJITDylibSearchOrder(&JD2), Bar));
  EXPECT_EQ(Result.getAddress(), FooSym.getAddress())
      << "Re-export Bar for symbol Foo should match FooSym's address";
}

TEST_F(ReexportsMUTest, ChainedAliasesWithinJITDylib) {
  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}})));
  cantFail(JD.define(symbolAliases(
      {{Baz, {Bar, BazSym.getFlags()}}, {Bar, {Foo, BarSym.getFlags()}}})));

  auto Result =
      ES.lookup(makeJITDylibSearchOrder(&JD), SymbolLookupSet({Bar, Baz}));
  EXPECT_TRUE(!!Result) << "Unexpected lookup failure";
  EXPECT_EQ(Result->count(Bar), 1U) << "No result for \"bar\"";
  EXPECT_EQ(Result->count(Baz), 1U) << "No result for \"baz\"";
  EXPECT_EQ((*Result)[Bar].getAddress(), FooSym.getAddress())
      << "\"Bar\"'s address should match \"Foo\"'s";
  EXPECT_EQ((*Result)[Baz].getAddress(), FooSym.getAddress())
      << "\"Baz\"'s address should match \"Foo\"'s";
}

TEST_F(ReexportsMUTest, UnrequestedAliaseesAreNotMaterialized) {
  // Test that re-exports do not materialize symbols that have not been queried
  // for.
  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}})));

  bool BarMaterialized = false;
  auto BarMU = std::make_unique<SimpleMaterializationUnit>(
      SymbolFlagsMap({{Bar, BarSym.getFlags()}}),
      [&](std::unique_ptr<MaterializationResponsibility> R) {
        BarMaterialized = true;
        cantFail(R->notifyResolved({{Bar, BarSym}}));
        cantFail(R->notifyEmitted({}));
      });

  cantFail(JD.define(BarMU));

  auto &JD2 = ES.createBareJITDylib("JD2");

  cantFail(JD2.define(reexports(
      JD, {{Baz, {Foo, BazSym.getFlags()}}, {Qux, {Bar, QuxSym.getFlags()}}})));

  auto Result = cantFail(ES.lookup(makeJITDylibSearchOrder(&JD2), Baz));
  EXPECT_EQ(Result.getAddress(), FooSym.getAddress())
      << "Re-export Baz for symbol Foo should match FooSym's address";

  EXPECT_FALSE(BarMaterialized) << "Bar should not have been materialized";
}

TEST_F(ReexportsMUTest, ReinstatedAliasesKeepLookupFlags) {
  // Test that when a ReexportsMaterializationUnit is partially materialized,
  // the unit that it reinstates for the unrequested aliases uses the original
  // unit's lookup flags.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  cantFail(JD.define(absoluteSymbols(
      {{Foo, FooSym}, {Bar, {BarAddr, JITSymbolFlags::None}}})));
  cantFail(JD.define(symbolAliases(
      {{Baz, {Foo, BazSym.getFlags()}}, {Qux, {Bar, QuxSym.getFlags()}}},
      JITDylibLookupFlags::MatchExportedSymbolsOnly)));

  // Materialize Baz only, so that Qux is returned to JD.
  EXPECT_THAT_EXPECTED(ES.lookup(makeJITDylibSearchOrder(&JD), Baz),
                       Succeeded());

  // Qux's aliasee is hidden, so Qux should still fail to materialize.
  EXPECT_THAT_EXPECTED(ES.lookup(makeJITDylibSearchOrder(&JD), Qux),
                       Failed<FailedToMaterialize>())
      << "Reinstated alias matched a hidden aliasee";
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<SymbolsNotFound>());
}

TEST_F(ReexportsHelpersTest, SymbolAliasesRespectLookupFlags) {
  // Test that symbolAliases creates units that match non-exported aliasees by
  // default, and that it honors an explicit MatchExportedSymbolsOnly.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  cantFail(
      JD.define(absoluteSymbols({{Foo, {FooAddr, JITSymbolFlags::None}}})));

  cantFail(
      JD.define(symbolAliases({{Bar, {Foo, BarSym.getFlags()}}},
                              JITDylibLookupFlags::MatchExportedSymbolsOnly)));
  EXPECT_THAT_EXPECTED(ES.lookup(makeJITDylibSearchOrder(&JD), Bar),
                       Failed<FailedToMaterialize>())
      << "Alias with MatchExportedSymbolsOnly matched hidden symbol";
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<SymbolsNotFound>());

  cantFail(JD.define(symbolAliases({{Baz, {Foo, BazSym.getFlags()}}})));
  auto Result = ES.lookup(makeJITDylibSearchOrder(&JD), Baz);
  ASSERT_THAT_EXPECTED(Result, Succeeded());
  EXPECT_EQ(Result->getAddress(), FooAddr)
      << "Alias with default lookup flags did not match hidden symbol";
}

TEST_F(ReexportsGeneratorTest, GeneratesFilteredReexports) {
  // Test that a re-exports generator can dynamically generate reexports.

  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(absoluteSymbols({{Foo, FooSym}, {Bar, BarSym}})));

  auto Filter = [this](SymbolStringPtr Name) { return Name != Bar; };

  JD.addGenerator(std::make_unique<ReexportsGenerator>(
      JD2, JITDylibLookupFlags::MatchExportedSymbolsOnly, Filter));

  auto Flags = cantFail(ES.lookupFlags(
      LookupKind::Static,
      {{&JD, JITDylibLookupFlags::MatchExportedSymbolsOnly}},
      SymbolLookupSet({Foo, Bar, Baz},
                      SymbolLookupFlags::WeaklyReferencedSymbol)));
  EXPECT_EQ(Flags.size(), 1U) << "Unexpected number of results";
  EXPECT_EQ(Flags[Foo], FooSym.getFlags()) << "Unexpected flags for Foo";

  auto Result = cantFail(ES.lookup(makeJITDylibSearchOrder(&JD), Foo));

  EXPECT_EQ(Result.getAddress(), FooSym.getAddress())
      << "Incorrect reexported symbol address";
}

} // namespace
