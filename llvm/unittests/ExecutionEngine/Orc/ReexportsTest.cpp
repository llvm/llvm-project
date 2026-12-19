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

TEST_F(ReexportsMUTest, AliasesWithSharedAliasee) {
  // Test that several aliases of the same aliasee can be materialized
  // together, and that none of them reaches the Ready state before the
  // aliasee.
  std::unique_ptr<MaterializationResponsibility> FooR;
  cantFail(JD.define(std::make_unique<SimpleMaterializationUnit>(
      SymbolFlagsMap({{Foo, FooSym.getFlags()}}),
      [&](std::unique_ptr<MaterializationResponsibility> R) {
        FooR = std::move(R);
      })));

  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(reexports(
      JD, {{Bar, {Foo, BarSym.getFlags()}}, {Baz, {Foo, BazSym.getFlags()}}})));

  std::optional<SymbolMap> Result;
  ES.lookup(
      LookupKind::Static, makeJITDylibSearchOrder(&JD2),
      SymbolLookupSet({Bar, Baz}), SymbolState::Ready,
      [&](Expected<SymbolMap> LookupResult) {
        if (LookupResult)
          Result = std::move(*LookupResult);
        else
          ADD_FAILURE() << "Unexpected lookup error: "
                        << toString(LookupResult.takeError());
      },
      NoDependenciesToRegister);

  ASSERT_TRUE(FooR) << "Lookup did not trigger materialization of Foo";

  cantFail(FooR->notifyResolved({{Foo, FooSym}}));
  EXPECT_FALSE(Result) << "Bar/Baz became ready before Foo was emitted";

  cantFail(FooR->notifyEmitted({}));
  ASSERT_TRUE(Result) << "Bar/Baz did not become ready after Foo was emitted";
  EXPECT_EQ((*Result)[Bar].getAddress(), FooAddr);
  EXPECT_EQ((*Result)[Baz].getAddress(), FooAddr);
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

TEST_F(ReexportsMUTest, ChainedAliasesSeeOverriddenWeakAliases) {
  // Test that a chain of aliases is followed through the JITDylib's current
  // definitions: if a weak alias in the middle of the chain (Bar) is overridden
  // before the chain is materialized, an alias that refers to it (Baz) resolves
  // to the overriding definition.
  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}})));
  cantFail(JD.define(symbolAliases(
      {{Baz, {Bar, BazSym.getFlags()}},
       {Bar, {Foo, JITSymbolFlags::Exported | JITSymbolFlags::Weak}}})));

  // Override the weak alias Bar with a strong definition.
  cantFail(JD.define(absoluteSymbols({{Bar, BarSym}})));

  auto Result = ES.lookup(makeJITDylibSearchOrder(&JD), Baz);
  ASSERT_THAT_EXPECTED(Result, Succeeded());
  EXPECT_EQ(Result->getAddress(), BarAddr)
      << "Baz should resolve to the strong definition of Bar";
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

  // Check that the unrequested re-export (Qux) remains available. A full
  // lookup is used (rather than lookupFlags) to check that the re-exports
  // returned to JD2 still resolve against JD.
  auto QuxResult = ES.lookup(makeJITDylibSearchOrder(&JD2), Qux);
  ASSERT_THAT_EXPECTED(QuxResult, Succeeded());
  EXPECT_EQ(QuxResult->getAddress(), BarAddr);
  EXPECT_TRUE(BarMaterialized) << "Bar should have been materialized";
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

TEST_F(ReexportsMUTest, NotReadyUntilAliaseeIsReady) {
  // Test that a ReexportsMaterializationUnit records a dependence on the
  // aliasee in the source JITDylib, so that an alias does not reach the Ready
  // state before its aliasee. The source JITDylib is distinct from the target
  // so that a dependence recorded against the wrong JITDylib is caught.
  std::unique_ptr<MaterializationResponsibility> FooR;
  cantFail(JD.define(std::make_unique<SimpleMaterializationUnit>(
      SymbolFlagsMap({{Foo, FooSym.getFlags()}}),
      [&](std::unique_ptr<MaterializationResponsibility> R) {
        FooR = std::move(R);
      })));

  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(reexports(JD, {{Bar, {Foo, BarSym.getFlags()}}})));

  std::optional<SymbolMap> Result;
  ES.lookup(
      LookupKind::Static, makeJITDylibSearchOrder(&JD2), SymbolLookupSet(Bar),
      SymbolState::Ready,
      [&](Expected<SymbolMap> LookupResult) {
        if (LookupResult)
          Result = std::move(*LookupResult);
        else
          ADD_FAILURE() << "Unexpected lookup error: "
                        << toString(LookupResult.takeError());
      },
      NoDependenciesToRegister);

  ASSERT_TRUE(FooR) << "Lookup did not trigger materialization of Foo";

  cantFail(FooR->notifyResolved({{Foo, FooSym}}));
  EXPECT_FALSE(Result) << "Bar became ready before Foo was emitted";

  cantFail(FooR->notifyEmitted({}));
  ASSERT_TRUE(Result) << "Bar did not become ready after Foo was emitted";
  EXPECT_EQ((*Result)[Bar].getAddress(), FooAddr);
}

TEST_F(ReexportsMUTest, ChainedAliasesNotReadyUntilAliaseeIsReady) {
  // Test that no alias in a chain of aliases within a JITDylib
  // (Baz -> Bar -> Foo) reaches the Ready state before the aliasee at the end
  // of the chain (Foo).
  std::unique_ptr<MaterializationResponsibility> FooR;
  cantFail(JD.define(std::make_unique<SimpleMaterializationUnit>(
      SymbolFlagsMap({{Foo, FooSym.getFlags()}}),
      [&](std::unique_ptr<MaterializationResponsibility> R) {
        FooR = std::move(R);
      })));

  cantFail(JD.define(symbolAliases(
      {{Baz, {Bar, BazSym.getFlags()}}, {Bar, {Foo, BarSym.getFlags()}}})));

  std::optional<SymbolMap> Result;
  ES.lookup(
      LookupKind::Static, makeJITDylibSearchOrder(&JD),
      SymbolLookupSet({Bar, Baz}), SymbolState::Ready,
      [&](Expected<SymbolMap> LookupResult) {
        if (LookupResult)
          Result = std::move(*LookupResult);
        else
          ADD_FAILURE() << "Unexpected lookup error: "
                        << toString(LookupResult.takeError());
      },
      NoDependenciesToRegister);

  ASSERT_TRUE(FooR) << "Lookup did not trigger materialization of Foo";

  cantFail(FooR->notifyResolved({{Foo, FooSym}}));
  EXPECT_FALSE(Result) << "Bar/Baz became ready before Foo was emitted";

  cantFail(FooR->notifyEmitted({}));
  ASSERT_TRUE(Result) << "Bar/Baz did not become ready after Foo was emitted";
  EXPECT_EQ((*Result)[Bar].getAddress(), FooAddr);
  EXPECT_EQ((*Result)[Baz].getAddress(), FooAddr);
}

TEST_F(ReexportsMUTest, SideEffectsOnlyAliasNotReadyUntilAliaseeIsReady) {
  // Test that a materialization-side-effects-only alias doesn't reach the
  // Ready state before its aliasee.
  //
  // An ordinary aliasee is used, since it can be resolved (completing the
  // alias's lookup of it) before it is Ready. (A side-effects-only aliasee is
  // never resolved, so the alias's lookup of it can't complete until it is
  // Ready, and the ordering would hold trivially.)
  std::unique_ptr<MaterializationResponsibility> FooR;
  cantFail(JD.define(std::make_unique<SimpleMaterializationUnit>(
      SymbolFlagsMap({{Foo, FooSym.getFlags()}}),
      [&](std::unique_ptr<MaterializationResponsibility> R) {
        FooR = std::move(R);
      })));

  JITSymbolFlags SideEffectsOnlyFlags =
      JITSymbolFlags::Exported | JITSymbolFlags::MaterializationSideEffectsOnly;
  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(reexports(JD, {{Bar, {Foo, SideEffectsOnlyFlags}}})));

  std::optional<SymbolMap> Result;
  ES.lookup(
      LookupKind::Static, makeJITDylibSearchOrder(&JD2),
      SymbolLookupSet(Bar, SymbolLookupFlags::WeaklyReferencedSymbol),
      SymbolState::Ready,
      [&](Expected<SymbolMap> LookupResult) {
        if (LookupResult)
          Result = std::move(*LookupResult);
        else
          ADD_FAILURE() << "Unexpected lookup error: "
                        << toString(LookupResult.takeError());
      },
      NoDependenciesToRegister);

  ASSERT_TRUE(FooR) << "Lookup did not trigger materialization of Foo";

  cantFail(FooR->notifyResolved({{Foo, FooSym}}));
  EXPECT_FALSE(Result) << "Bar became ready before Foo was emitted";

  cantFail(FooR->notifyEmitted({}));
  ASSERT_TRUE(Result) << "Bar did not become ready after Foo was emitted";
  EXPECT_TRUE(Result->empty()) << "Side-effects-only alias was resolved";
}

TEST_F(ReexportsMUTest, UsesAliasFlags) {
  // Test that aliases take their flags from the alias map, rather than from
  // the aliasee.
  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}})));

  // FooSym's flags are just Exported, so BarFlags differs from them.
  JITSymbolFlags BarFlags = JITSymbolFlags::Exported | JITSymbolFlags::Callable;

  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(reexports(JD, {{Bar, {Foo, BarFlags}}})));

  auto Flags = ES.lookupFlags(LookupKind::Static, makeJITDylibSearchOrder(&JD2),
                              SymbolLookupSet(Bar));
  ASSERT_THAT_EXPECTED(Flags, Succeeded());
  EXPECT_EQ((*Flags)[Bar], BarFlags)
      << "Unexpected flags for unmaterialized Bar";

  auto Result = ES.lookup(makeJITDylibSearchOrder(&JD2), Bar);
  ASSERT_THAT_EXPECTED(Result, Succeeded());
  EXPECT_EQ(Result->getAddress(), FooAddr);
  EXPECT_EQ(Result->getFlags(), BarFlags)
      << "Unexpected flags for materialized Bar";
}

TEST_F(ReexportsMUTest, MaterializationSideEffectsOnlyAliases) {
  // Test that looking up a materialization-side-effects-only alias triggers
  // materialization of its aliasee, but that the alias itself is not resolved.
  JITSymbolFlags MSEOFlags =
      JITSymbolFlags::Exported | JITSymbolFlags::MaterializationSideEffectsOnly;

  bool FooMaterialized = false;
  cantFail(JD.define(std::make_unique<SimpleMaterializationUnit>(
      SymbolFlagsMap({{Foo, MSEOFlags}}),
      [&](std::unique_ptr<MaterializationResponsibility> R) {
        FooMaterialized = true;
        cantFail(R->notifyEmitted({}));
      })));

  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(reexports(JD, {{Bar, {Foo, MSEOFlags}}})));

  auto Result = ES.lookup(
      makeJITDylibSearchOrder(&JD2),
      SymbolLookupSet(Bar, SymbolLookupFlags::WeaklyReferencedSymbol));
  ASSERT_THAT_EXPECTED(Result, Succeeded());
  EXPECT_TRUE(FooMaterialized) << "Lookup of Bar did not materialize Foo";
  EXPECT_TRUE(Result->empty()) << "Side-effects-only re-export was resolved";
}

TEST_F(ReexportsMUTest, SideEffectsOnlyAliasOfMissingAliasee) {
  // Test that a materialization-side-effects-only alias of a missing aliasee
  // materializes without error: side-effects-only aliases perform a weak
  // lookup of their aliasee.
  JITSymbolFlags SideEffectsOnlyFlags =
      JITSymbolFlags::Exported | JITSymbolFlags::MaterializationSideEffectsOnly;
  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(reexports(JD, {{Bar, {Foo, SideEffectsOnlyFlags}}})));

  auto Result = ES.lookup(
      makeJITDylibSearchOrder(&JD2),
      SymbolLookupSet(Bar, SymbolLookupFlags::WeaklyReferencedSymbol));
  ASSERT_THAT_EXPECTED(Result, Succeeded());
  EXPECT_TRUE(Result->empty()) << "Side-effects-only alias was resolved";
}

TEST_F(ReexportsMUTest, MissingAliaseeFailsToMaterialize) {
  // Test that an alias whose aliasee is not defined in the source JITDylib
  // fails to materialize, and that the underlying lookup error is reported to
  // the session.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(reexports(JD, {{Bar, {Foo, BarSym.getFlags()}}})));

  EXPECT_THAT_EXPECTED(ES.lookup(makeJITDylibSearchOrder(&JD2), Bar),
                       Failed<FailedToMaterialize>());
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<SymbolsNotFound>());
}

TEST_F(ReexportsMUTest, MissingSharedAliaseeFailsToMaterialize) {
  // Test that an aliasee shared by an ordinary alias and a
  // materialization-side-effects-only alias is still required: if it's
  // missing, materialization fails. Both assignments of the two roles to Bar
  // and Baz are tested, so that the result doesn't depend on the order in
  // which the aliases are processed.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  JITSymbolFlags SideEffectsOnlyFlags =
      JITSymbolFlags::Exported | JITSymbolFlags::MaterializationSideEffectsOnly;
  JITSymbolFlags OrdinaryFlags = JITSymbolFlags::Exported;

  for (auto [BarFlags, BazFlags] :
       {std::pair(SideEffectsOnlyFlags, OrdinaryFlags),
        std::pair(OrdinaryFlags, SideEffectsOnlyFlags)}) {
    auto &TargetJD = ES.createBareJITDylib(
        BarFlags.hasMaterializationSideEffectsOnly() ? "JD2" : "JD3");
    cantFail(TargetJD.define(
        reexports(JD, {{Bar, {Foo, BarFlags}}, {Baz, {Foo, BazFlags}}})));

    auto lookupFlagsFor = [](JITSymbolFlags Flags) {
      return Flags.hasMaterializationSideEffectsOnly()
                 ? SymbolLookupFlags::WeaklyReferencedSymbol
                 : SymbolLookupFlags::RequiredSymbol;
    };
    SymbolLookupSet LookupSet;
    LookupSet.add(Bar, lookupFlagsFor(BarFlags));
    LookupSet.add(Baz, lookupFlagsFor(BazFlags));
    EXPECT_THAT_EXPECTED(
        ES.lookup(makeJITDylibSearchOrder(&TargetJD), LookupSet),
        Failed<FailedToMaterialize>())
        << "In " << TargetJD.getName();
    EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<SymbolsNotFound>())
        << "In " << TargetJD.getName();
  }
}

TEST_F(ReexportsMUTest, ChainedAliasesRespectLookupFlags) {
  // Test that an alias chained through a non-exported alias within the same
  // JITDylib fails to materialize if the unit was created with
  // MatchExportedSymbolsOnly, just as an alias of any other non-exported
  // symbol would.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}})));
  cantFail(JD.define(symbolAliases(
      {{Baz, {Bar, BazSym.getFlags()}}, {Bar, {Foo, JITSymbolFlags::None}}},
      JITDylibLookupFlags::MatchExportedSymbolsOnly)));

  // Look up both aliases (Bar is hidden, so MatchAllSymbols is needed to find
  // it), so that the whole chain is materialized together.
  EXPECT_THAT_EXPECTED(ES.lookup({{&JD, JITDylibLookupFlags::MatchAllSymbols}},
                                 SymbolLookupSet({Bar, Baz})),
                       Failed<FailedToMaterialize>())
      << "Alias chained through a hidden alias should not have materialized";
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<SymbolsNotFound>());

  // Only Baz's chain is invalid: Bar should still have been materialized.
  auto BarResult =
      ES.lookup({{&JD, JITDylibLookupFlags::MatchAllSymbols}}, Bar);
  ASSERT_THAT_EXPECTED(BarResult, Succeeded());
  EXPECT_EQ(BarResult->getAddress(), FooAddr);
}

TEST_F(ReexportsMUTest, ChainThroughSideEffectsOnlyAliasFails) {
  // Test that an ordinary alias chained through a
  // materialization-side-effects-only alias fails to materialize: the
  // side-effects-only alias has no address for it to resolve to. The chain
  // ends at an ordinary symbol, so that the failure has to come from the
  // side-effects-only link in the middle of the chain, rather than from the
  // lookup of the symbol at the end.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  JITSymbolFlags SideEffectsOnlyFlags =
      JITSymbolFlags::Exported | JITSymbolFlags::MaterializationSideEffectsOnly;
  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}})));
  cantFail(JD.define(symbolAliases(
      {{Bar, {Foo, SideEffectsOnlyFlags}}, {Baz, {Bar, BazSym.getFlags()}}})));

  // Look up both aliases, so that the whole chain is materialized together.
  SymbolLookupSet LookupSet;
  LookupSet.add(Bar, SymbolLookupFlags::WeaklyReferencedSymbol);
  LookupSet.add(Baz);
  EXPECT_THAT_EXPECTED(ES.lookup(makeJITDylibSearchOrder(&JD), LookupSet),
                       Failed<FailedToMaterialize>())
      << "Alias chained through a side-effects-only alias should not have "
         "materialized";
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<SymbolsNotFound>());
}

TEST_F(ReexportsMUTest, CyclicAliasesFailToMaterialize) {
  // Test that a cycle of aliases that are materialized together fails to
  // materialize, and that the cycle is reported to the session.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  cantFail(JD.define(symbolAliases(
      {{Foo, {Bar, FooSym.getFlags()}}, {Bar, {Foo, BarSym.getFlags()}}})));

  EXPECT_THAT_EXPECTED(
      ES.lookup(makeJITDylibSearchOrder(&JD), SymbolLookupSet({Foo, Bar})),
      Failed<FailedToMaterialize>());
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<StringError>());
}

TEST_F(ReexportsMUTest, CycleThroughUnrequestedAliasFailsToMaterialize) {
  // Test that a cycle that passes through an alias that wasn't requested
  // (Bar) is reported as an error, rather than deadlocking.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  cantFail(JD.define(symbolAliases(
      {{Foo, {Bar, FooSym.getFlags()}}, {Bar, {Foo, BarSym.getFlags()}}})));

  EXPECT_THAT_EXPECTED(ES.lookup(makeJITDylibSearchOrder(&JD), Foo),
                       Failed<FailedToMaterialize>());
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<StringError>());

  // Bar is part of the cycle, so it should have failed too.
  EXPECT_THAT_EXPECTED(ES.lookup(makeJITDylibSearchOrder(&JD), Bar),
                       Failed<FailedToMaterialize>());
}

TEST_F(ReexportsMUTest, RuleViolationReportedBeforeCycle) {
  // Test that when a chain contains a link that breaks a rule (here an
  // ordinary alias, Baz, of a materialization-side-effects-only alias, Bar)
  // before a cycle (Bar -> Qux -> Bar), the rule violation is reported, and
  // the aliases beyond it are left alone. The cycle is only reported once one
  // of the aliases on it is materialized.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  JITSymbolFlags SideEffectsOnlyFlags =
      JITSymbolFlags::Exported | JITSymbolFlags::MaterializationSideEffectsOnly;
  cantFail(JD.define(symbolAliases({{Baz, {Bar, BazSym.getFlags()}},
                                    {Bar, {Qux, SideEffectsOnlyFlags}},
                                    {Qux, {Bar, SideEffectsOnlyFlags}}})));

  EXPECT_THAT_EXPECTED(ES.lookup(makeJITDylibSearchOrder(&JD), Baz),
                       Failed<FailedToMaterialize>());
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<SymbolsNotFound>())
      << "Rule violation should have been reported (and not the cycle)";

  EXPECT_THAT_EXPECTED(
      ES.lookup(
          makeJITDylibSearchOrder(&JD),
          SymbolLookupSet(Bar, SymbolLookupFlags::WeaklyReferencedSymbol)),
      Failed<FailedToMaterialize>());
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<StringError>())
      << "Cycle should have been reported once Bar was materialized";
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

TEST_F(ReexportsHelpersTest, ReexportsRespectSourceJDLookupFlags) {
  // Test that reexports creates units that match only exported aliasees by
  // default, and that it honors an explicit MatchAllSymbols.
  Error ReportedErr = Error::success();
  ES.setErrorReporter([&](Error Err) {
    ReportedErr = joinErrors(std::move(ReportedErr), std::move(Err));
  });

  cantFail(
      JD.define(absoluteSymbols({{Foo, {FooAddr, JITSymbolFlags::None}}})));

  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(reexports(JD, {{Bar, {Foo, BarSym.getFlags()}}})));
  EXPECT_THAT_EXPECTED(ES.lookup(makeJITDylibSearchOrder(&JD2), Bar),
                       Failed<FailedToMaterialize>())
      << "Re-export with MatchExportedSymbolsOnly matched hidden symbol";
  EXPECT_THAT_ERROR(std::move(ReportedErr), Failed<SymbolsNotFound>());

  auto &JD3 = ES.createBareJITDylib("JD3");
  cantFail(JD3.define(reexports(JD, {{Bar, {Foo, BarSym.getFlags()}}},
                                JITDylibLookupFlags::MatchAllSymbols)));
  auto Result = ES.lookup(makeJITDylibSearchOrder(&JD3), Bar);
  ASSERT_THAT_EXPECTED(Result, Succeeded());
  EXPECT_EQ(Result->getAddress(), FooAddr)
      << "Re-export with MatchAllSymbols did not match hidden symbol";
}

TEST_F(ReexportsHelpersTest, BuildSimpleReexportsAliasMap) {
  // Test that buildSimpleReexportsAliasMap builds an identity alias map that
  // preserves the source symbols' flags (including for non-exported symbols).
  ExecutorSymbolDef HiddenBarSym(BarAddr, JITSymbolFlags::None);
  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}, {Bar, HiddenBarSym}})));

  auto Aliases = buildSimpleReexportsAliasMap(JD, {Foo, Bar});
  ASSERT_THAT_EXPECTED(Aliases, Succeeded());
  EXPECT_EQ(Aliases->size(), 2U);
  EXPECT_EQ((*Aliases)[Foo].Aliasee, Foo);
  EXPECT_EQ((*Aliases)[Foo].AliasFlags, FooSym.getFlags());
  EXPECT_EQ((*Aliases)[Bar].Aliasee, Bar);
  EXPECT_EQ((*Aliases)[Bar].AliasFlags, HiddenBarSym.getFlags());
}

TEST_F(ReexportsHelpersTest, BuildSimpleReexportsAliasMapMissingSymbol) {
  // Test that buildSimpleReexportsAliasMap fails if any requested symbol is
  // missing from the source JITDylib.
  cantFail(JD.define(absoluteSymbols({{Foo, FooSym}})));
  EXPECT_THAT_EXPECTED(buildSimpleReexportsAliasMap(JD, {Foo, Bar}),
                       Failed<SymbolsNotFound>());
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

TEST_F(ReexportsGeneratorTest, SkipsMissingSymbols) {
  // Test that a ReexportsGenerator does not fail lookups of symbols that are
  // missing from its source JITDylib, so that those symbols can be found later
  // in the search order.
  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(JD2.define(absoluteSymbols({{Foo, FooSym}})));
  JD.addGenerator(std::make_unique<ReexportsGenerator>(
      JD2, JITDylibLookupFlags::MatchExportedSymbolsOnly));

  auto &JD3 = ES.createBareJITDylib("JD3");
  cantFail(JD3.define(absoluteSymbols({{Bar, BarSym}})));

  auto Result = ES.lookup(makeJITDylibSearchOrder({&JD, &JD3}),
                          SymbolLookupSet({Foo, Bar}));
  ASSERT_THAT_EXPECTED(Result, Succeeded());
  EXPECT_EQ((*Result)[Foo].getAddress(), FooAddr)
      << "Foo should have been re-exported from JD2";
  EXPECT_EQ((*Result)[Bar].getAddress(), BarAddr)
      << "Bar should have been found in JD3";
}

TEST_F(ReexportsGeneratorTest, RespectsSourceJDLookupFlags) {
  // Test that a ReexportsGenerator built with MatchExportedSymbolsOnly does not
  // generate re-exports of hidden symbols, even if the JITDylib that it is
  // attached to is searched with MatchAllSymbols. (Such re-exports would fail
  // to materialize, since the aliasee lookup would not match the hidden
  // symbol.)
  auto &JD2 = ES.createBareJITDylib("JD2");
  cantFail(
      JD2.define(absoluteSymbols({{Foo, {FooAddr, JITSymbolFlags::None}}})));
  JD.addGenerator(std::make_unique<ReexportsGenerator>(
      JD2, JITDylibLookupFlags::MatchExportedSymbolsOnly));

  // Use a distinct address for JD3's Foo so that we can tell which Foo the
  // lookup found.
  ExecutorSymbolDef JD3FooSym(ExecutorAddr(0x100), JITSymbolFlags::Exported);
  auto &JD3 = ES.createBareJITDylib("JD3");
  cantFail(JD3.define(absoluteSymbols({{Foo, JD3FooSym}})));

  auto Result =
      ES.lookup({{&JD, JITDylibLookupFlags::MatchAllSymbols},
                 {&JD3, JITDylibLookupFlags::MatchExportedSymbolsOnly}},
                Foo);
  ASSERT_THAT_EXPECTED(Result, Succeeded());
  EXPECT_EQ(Result->getAddress(), JD3FooSym.getAddress())
      << "Foo should have been found in JD3";
}

TEST_F(ReexportsGeneratorTest, FiltersBeforeProbing) {
  // Test that a ReexportsGenerator applies its Allow predicate before probing
  // the source JITDylib, so that disallowed symbols are never looked up there
  // (and so can't trigger the source JITDylib's own generators).
  class RecordingGenerator : public DefinitionGenerator {
  public:
    RecordingGenerator(SymbolNameSet &Requested) : Requested(Requested) {}
    Error tryToGenerate(LookupState &LS, LookupKind K, JITDylib &JD,
                        JITDylibLookupFlags JDLookupFlags,
                        const SymbolLookupSet &LookupSet) override {
      for (auto &[Name, SymLookupFlags] : LookupSet)
        Requested.insert(Name);
      return Error::success();
    }

  private:
    SymbolNameSet &Requested;
  };

  SymbolNameSet RequestedFromJD2;
  auto &JD2 = ES.createBareJITDylib("JD2");
  JD2.addGenerator(std::make_unique<RecordingGenerator>(RequestedFromJD2));

  auto Allow = [this](SymbolStringPtr Name) { return Name != Bar; };
  JD.addGenerator(std::make_unique<ReexportsGenerator>(
      JD2, JITDylibLookupFlags::MatchExportedSymbolsOnly, Allow));

  auto Result = ES.lookup(
      makeJITDylibSearchOrder(&JD),
      SymbolLookupSet({Foo, Bar}, SymbolLookupFlags::WeaklyReferencedSymbol));
  ASSERT_THAT_EXPECTED(Result, Succeeded());
  EXPECT_TRUE(Result->empty()) << "No symbols should have been found";

  EXPECT_TRUE(RequestedFromJD2.count(Foo))
      << "Allowed symbol Foo should have been looked up in JD2";
  EXPECT_FALSE(RequestedFromJD2.count(Bar))
      << "Disallowed symbol Bar should not have been looked up in JD2";
}

} // namespace
