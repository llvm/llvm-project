//===---- Reexports.h -- Symbol alias and re-export utilities ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for defining symbol aliases and re-exporting symbols from other
// JITDylibs.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_EXECUTIONENGINE_ORC_REEXPORTS_H
#define LLVM_EXECUTIONENGINE_ORC_REEXPORTS_H

#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/Support/Compiler.h"

#include <functional>

namespace llvm::orc {

struct SymbolAliasMapEntry {
  SymbolAliasMapEntry() = default;
  SymbolAliasMapEntry(SymbolStringPtr Aliasee, JITSymbolFlags AliasFlags)
      : Aliasee(std::move(Aliasee)), AliasFlags(AliasFlags) {}

  SymbolStringPtr Aliasee;
  JITSymbolFlags AliasFlags;
};

/// A map of Symbols to (Symbol, Flags) pairs.
using SymbolAliasMap = DenseMap<SymbolStringPtr, SymbolAliasMapEntry>;

/// A materialization unit for symbol aliases. Allows existing symbols to be
/// aliased with alternate flags.
///
/// Each alias is materialized by looking up its aliasee in the source
/// JITDylib:
///   - An ordinary alias resolves to its aliasee's address, with the alias's
///     own flags. If the aliasee can't be found, or has no address because it
///     is materialization-side-effects-only, the alias fails to materialize.
///   - A materialization-side-effects-only alias performs a weak lookup of its
///     aliasee: materializing the alias triggers materialization of the
///     aliasee (if it exists), and the alias doesn't become Ready until the
///     aliasee does. The alias itself is never resolved.
class LLVM_ABI ReexportsMaterializationUnit : public MaterializationUnit {
public:
  /// SourceJD is allowed to be nullptr, in which case the source JITDylib is
  /// taken to be whatever JITDylib these definitions are materialized in. This
  /// is useful for defining aliases within a JITDylib.
  ///
  /// SourceJDLookupFlags is used when looking up aliasees in the source
  /// JITDylib (including when SourceJD is null).
  ///
  /// Aliases may refer to other aliases in the same JITDylib (e.g.
  /// Baz -> Bar -> Foo). Materializing an alias also materializes any other
  /// aliases in this unit that it refers to, directly or indirectly. A cycle
  /// among this unit's aliases is reported as an error when an alias on, or
  /// leading into, the cycle is materialized. A cycle that passes through
  /// aliases defined by another unit will deadlock when any symbol in the cycle
  /// is resolved, so care must be taken that no such cycles are formed.
  ReexportsMaterializationUnit(JITDylib *SourceJD,
                               JITDylibLookupFlags SourceJDLookupFlags,
                               SymbolAliasMap Aliases);

  StringRef getName() const override;

private:
  void materialize(std::unique_ptr<MaterializationResponsibility> R) override;
  void discard(const JITDylib &JD, const SymbolStringPtr &Name) override;
  static MaterializationUnit::Interface
  extractFlags(const SymbolAliasMap &Aliases);

  JITDylib *SourceJD = nullptr;
  JITDylibLookupFlags SourceJDLookupFlags;
  SymbolAliasMap Aliases;
};

/// Create a ReexportsMaterializationUnit with the given aliases.
/// Useful for defining symbol aliases.: E.g., given a JITDylib JD containing
/// symbols "foo" and "bar", we can define aliases "baz" (for "foo") and "qux"
/// (for "bar") with: \code{.cpp}
///   SymbolStringPtr Baz = ...;
///   SymbolStringPtr Qux = ...;
///   if (auto Err = JD.define(symbolAliases({
///       {Baz, { Foo, JITSymbolFlags::Exported }},
///       {Qux, { Bar, JITSymbolFlags::Weak }}}))
///     return Err;
/// \endcode
///
/// By default all symbols in the JITDylib, both hidden and exported, can be
/// aliased. Clients can pass MatchExportedSymbolsOnly to restrict aliases to
/// match only against the exported interface.
inline std::unique_ptr<ReexportsMaterializationUnit>
symbolAliases(SymbolAliasMap Aliases,
              JITDylibLookupFlags SourceJDLookupFlags =
                  JITDylibLookupFlags::MatchAllSymbols) {
  return std::make_unique<ReexportsMaterializationUnit>(
      nullptr, SourceJDLookupFlags, std::move(Aliases));
}

/// Create a materialization unit for re-exporting symbols from another JITDylib
/// with alternative names/flags.
/// SourceJD will be searched using the given JITDylibLookupFlags.
inline std::unique_ptr<ReexportsMaterializationUnit>
reexports(JITDylib &SourceJD, SymbolAliasMap Aliases,
          JITDylibLookupFlags SourceJDLookupFlags =
              JITDylibLookupFlags::MatchExportedSymbolsOnly) {
  return std::make_unique<ReexportsMaterializationUnit>(
      &SourceJD, SourceJDLookupFlags, std::move(Aliases));
}

/// Build a SymbolAliasMap for the common case where you want to re-export
/// symbols from another JITDylib with the same linkage/flags.
LLVM_ABI Expected<SymbolAliasMap>
buildSimpleReexportsAliasMap(JITDylib &SourceJD, const SymbolNameSet &Symbols);

/// ReexportsGenerator can be used with JITDylib::addGenerator to automatically
/// re-export a subset of the source JITDylib's symbols in the target.
class LLVM_ABI ReexportsGenerator : public DefinitionGenerator {
public:
  using SymbolPredicate = std::function<bool(SymbolStringPtr)>;

  /// Create a reexports generator. If an Allow predicate is passed, only
  /// symbols for which the predicate returns true will be reexported. If no
  /// Allow predicate is passed, all symbols will be exported.
  ReexportsGenerator(JITDylib &SourceJD,
                     JITDylibLookupFlags SourceJDLookupFlags,
                     SymbolPredicate Allow = SymbolPredicate());

  Error tryToGenerate(LookupState &LS, LookupKind K, JITDylib &JD,
                      JITDylibLookupFlags JDLookupFlags,
                      const SymbolLookupSet &LookupSet) override;

private:
  JITDylib &SourceJD;
  JITDylibLookupFlags SourceJDLookupFlags;
  SymbolPredicate Allow;
};

} // namespace llvm::orc

#endif // LLVM_EXECUTIONENGINE_ORC_REEXPORTS_H
