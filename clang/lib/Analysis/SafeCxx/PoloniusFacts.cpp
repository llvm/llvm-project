//===- PoloniusFacts.cpp - Safe C++ borrow facts for Polonius ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The file format: one file per relation, named after it with the extension
// .facts, one fact per line, its fields as decimal numbers separated by tabs,
// in the order Polonius's AllFacts lists them. The fork's verdict is in
// fork_loan_errors.facts (Start points) and fork_subset_errors.facts (pairs
// of origins); point_locs.txt, origins.txt and function.txt are for people.
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/SafeCxx/PoloniusFacts.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/Analysis/Analyses/SafeCxx/BorrowCheck.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <atomic>
#include <map>

using namespace clang;
using namespace clang::safecxx::mir;

namespace {
/// The facts of one relation, written as tab-separated numbers.
class Relation {
public:
  void add(std::initializer_list<unsigned> Fields) {
    bool First = true;
    for (unsigned F : Fields) {
      if (!First)
        Text += '\t';
      Text += std::to_string(F);
      First = false;
    }
    Text += '\n';
  }
  const std::string &text() const { return Text; }

private:
  std::string Text;
};

class FactWriter {
public:
  FactWriter(const ASTContext &Ctx, const RegionInference &RI)
      : Ctx(Ctx), RI(RI), B(RI.getBody()) {}

  void collect(const ForkVerdict &Verdict);
  std::string write(llvm::StringRef Dir) const;

private:
  const ASTContext &Ctx;
  const RegionInference &RI;
  const Body &B;
  std::map<std::string, Relation> Relations;
  std::string PointLocs, Origins;

  static unsigned start(PointId P) { return 2 * P; }
  static unsigned mid(PointId P) { return 2 * P + 1; }
  Relation &rel(const char *Name) { return Relations[Name]; }
  std::string describe(SourceLocation Loc) const;
};
} // namespace

std::string FactWriter::describe(SourceLocation Loc) const {
  if (Loc.isInvalid())
    return "<unknown>";
  PresumedLoc PLoc = Ctx.getSourceManager().getPresumedLoc(Loc);
  if (PLoc.isInvalid())
    return "<unknown>";
  return (llvm::sys::path::filename(PLoc.getFilename()) + ":" +
          llvm::Twine(PLoc.getLine()) + ":" + llvm::Twine(PLoc.getColumn()))
      .str();
}

void FactWriter::collect(const ForkVerdict &Verdict) {
  unsigned NumPoints = RI.getNumPoints();
  unsigned NumLoans = RI.getLoans().size();

  // Make every relation exist, so an empty one is written as an empty file.
  for (const char *Name :
       {"cfg_edge", "loan_issued_at", "loan_killed_at", "loan_invalidated_at",
        "subset_base", "universal_region", "placeholder",
        "known_placeholder_subset", "var_used_at", "var_defined_at",
        "var_dropped_at", "use_of_var_derefs_origin",
        "drop_of_var_derefs_origin", "path_is_var", "path_assigned_at_base",
        "path_moved_at_base", "fork_loan_errors", "fork_subset_errors"})
    rel(Name);

  // The control flow graph.
  llvm::SmallVector<PointId, 4> Succs;
  for (PointId P = 0; P < NumPoints; ++P) {
    rel("cfg_edge").add({start(P), mid(P)});
    Succs.clear();
    RI.getSuccessors(P, Succs);
    for (PointId S : Succs)
      rel("cfg_edge").add({mid(P), start(S)});
    PointLocs += std::to_string(P) + "\t" +
                 describe(RI.getSourceLocation(P)) + "\n";
  }

  // Loans: issued and ended at Mid, conflicted with at Start. A loan is not
  // ended by the statement that issues it.
  for (LoanId L = 0; L < NumLoans; ++L) {
    if (isLoanIgnored(RI, L))
      continue;
    const Loan &Ln = RI.getLoans()[L];
    PointId Issue = RI.point(Ln.Where);
    rel("loan_issued_at").add({Ln.Region, L, mid(Issue)});
    for (PointId P = 0; P < NumPoints; ++P)
      if (P != Issue && RI.killsLoan(P, L))
        rel("loan_killed_at").add({L, mid(P)});
  }
  llvm::DenseSet<std::pair<PointId, LoanId>> Invalidated;
  forEachInvalidation(RI, [&](PointId P, LoanId L) {
    if (Invalidated.insert({P, L}).second)
      rel("loan_invalidated_at").add({start(P), L});
  });

  // Outlives-constraints: 'Longer : Shorter' puts the loans of Longer in
  // Shorter. A constraint of the signature holds at every point.
  for (const OutlivesConstraint &C : RI.getConstraints()) {
    if (C.Where.Block != OutlivesConstraint::NoBlock) {
      rel("subset_base").add({C.Longer, C.Shorter, mid(RI.point(C.Where))});
      continue;
    }
    for (PointId P = 0; P < NumPoints; ++P) {
      rel("subset_base").add({C.Longer, C.Shorter, start(P)});
      rel("subset_base").add({C.Longer, C.Shorter, mid(P)});
    }
  }

  // A call that overwrites a whole local through a borrow of it defines the
  // local, and the value it stores reaches the local's regions only through
  // the borrow, whose regions the borrow's statement ties to the local's.
  // The checker's constraints hold at every point of a region, so that tie
  // still holds at the call; Polonius's hold at their point only, and the
  // local is dead in between. So each constraint between a region of the
  // local and a region of a local the call uses is stated at the call too.
  llvm::SmallVector<LocalId, 4> CallUses, CallDefs, CallDrops;
  for (PointId P = 0; P < NumPoints; ++P) {
    Location Loc = RI.location(P);
    const BasicBlock &Block = B.Blocks[Loc.Block];
    if (Loc.Index >= Block.Statements.size())
      continue;
    const Statement &S = Block.Statements[Loc.Index];
    if (S.K != Statement::Call || !S.Overwritten)
      continue;
    const auto &Written = B.Locals[*S.Overwritten].Regions;
    if (Written.empty())
      continue;
    CallUses.clear();
    CallDefs.clear();
    CallDrops.clear();
    RI.getLivenessEffects(P, CallUses, CallDefs, CallDrops);
    llvm::DenseSet<RegionId> Used;
    for (LocalId L : CallUses)
      Used.insert(B.Locals[L].Regions.begin(), B.Locals[L].Regions.end());
    auto InWritten = [&](RegionId R) { return llvm::is_contained(Written, R); };
    for (const OutlivesConstraint &C : RI.getConstraints())
      if ((InWritten(C.Longer) && Used.contains(C.Shorter)) ||
          (Used.contains(C.Longer) && InWritten(C.Shorter)))
        rel("subset_base").add({C.Longer, C.Shorter, mid(P)});
  }

  // Universal regions: live everywhere; each with a placeholder loan, and
  // the relations between them that the signature declares or implies
  // (isDeclaredOutlives is transitive). Polonius treats every universal
  // region as a placeholder whose relations must be declared, so the
  // regions of the parameters, the result and globals, which the checker
  // also counts as universal, are not marked: they are tied to their
  // universal region both ways at every point by the signature's
  // constraints, which carries their loans there.
  auto Universals = RI.getUniversalRegions();
  for (unsigned U = 0; U < Universals.size(); ++U) {
    rel("universal_region").add({Universals[U].Region});
    rel("placeholder").add({Universals[U].Region, NumLoans + U});
    Origins += std::to_string(Universals[U].Region) + "\t" +
               Universals[U].Name + "\n";
    for (unsigned V = 0; V < Universals.size(); ++V)
      if (U != V && RI.isDeclaredOutlives(U, V))
        rel("known_placeholder_subset")
            .add({Universals[U].Region, Universals[V].Region});
  }

  // Liveness of the locals with regions, and the regions their uses and
  // destructions need.
  llvm::SmallVector<bool, 4> DropUses;
  for (LocalId L = 0; L < B.Locals.size(); ++L) {
    const auto &Regions = B.Locals[L].Regions;
    if (Regions.empty())
      continue;
    DropUses.clear();
    RI.getDropUses(L, DropUses);
    for (size_t I = 0; I < Regions.size(); ++I) {
      rel("use_of_var_derefs_origin").add({L, Regions[I]});
      if (DropUses[I])
        rel("drop_of_var_derefs_origin").add({L, Regions[I]});
    }
    // Whether a local may hold a value decides whether its destruction
    // uses its regions. Every local may hold one on entry, as the checker
    // assumes.
    rel("path_is_var").add({L, L});
    rel("path_assigned_at_base").add({L, start(0)});
  }
  auto Tracked = [&](LocalId L) { return !B.Locals[L].Regions.empty(); };
  llvm::SmallVector<LocalId, 4> Uses, Defs, Drops, Assigned, Moved;
  for (PointId P = 0; P < NumPoints; ++P) {
    Uses.clear();
    Defs.clear();
    Drops.clear();
    RI.getLivenessEffects(P, Uses, Defs, Drops);
    for (LocalId L : Uses)
      if (Tracked(L))
        rel("var_used_at").add({L, mid(P)});
    for (LocalId L : Defs)
      if (Tracked(L))
        rel("var_defined_at").add({L, mid(P)});
    for (LocalId L : Drops)
      if (Tracked(L))
        rel("var_dropped_at").add({L, mid(P)});
    Assigned.clear();
    Moved.clear();
    RI.getInitEffects(P, Assigned, Moved);
    for (LocalId L : Assigned)
      if (Tracked(L))
        rel("path_assigned_at_base").add({L, mid(P)});
    for (LocalId L : Moved)
      if (Tracked(L))
        rel("path_moved_at_base").add({L, mid(P)});
  }

  // The verdict.
  for (PointId P : Verdict.LoanErrors)
    rel("fork_loan_errors").add({start(P)});
  for (auto [U, V] : Verdict.SubsetErrors)
    rel("fork_subset_errors").add({Universals[U].Region, Universals[V].Region});
}

std::string FactWriter::write(llvm::StringRef Dir) const {
  if (std::error_code EC = llvm::sys::fs::create_directories(Dir))
    return "cannot create '" + Dir.str() + "': " + EC.message();
  auto WriteFile = [&](llvm::StringRef Name,
                       llvm::StringRef Text) -> std::string {
    llvm::SmallString<128> Path(Dir);
    llvm::sys::path::append(Path, Name);
    std::error_code EC;
    llvm::raw_fd_ostream OS(Path, EC, llvm::sys::fs::OF_Text);
    if (EC)
      return "cannot write '" + Path.str().str() + "': " + EC.message();
    OS << Text;
    return std::string();
  };
  for (const auto &[Name, R] : Relations)
    if (std::string Err = WriteFile(Name + ".facts", R.text()); !Err.empty())
      return Err;
  std::string Function = "<unknown>";
  if (const FunctionDecl *FD = B.Function)
    Function = FD->getQualifiedNameAsString() + "\t" +
               describe(FD->getLocation());
  Function += "\n";
  for (auto [Name, Text] :
       {std::pair<llvm::StringRef, llvm::StringRef>{"point_locs.txt", PointLocs},
        {"origins.txt", Origins},
        {"function.txt", Function}})
    if (std::string Err = WriteFile(Name, Text); !Err.empty())
      return Err;
  return std::string();
}

std::string clang::safecxx::mir::writePoloniusFacts(
    const ASTContext &Ctx, const RegionInference &RI,
    const ForkVerdict &Verdict, llvm::StringRef Root) {
  // One directory per function, numbered in the order they are checked,
  // with a name that people can recognize.
  static std::atomic<unsigned> Counter{0};
  std::string Name = "function";
  if (const FunctionDecl *FD = RI.getBody().Function)
    Name = FD->getQualifiedNameAsString();
  for (char &C : Name)
    if (!llvm::isAlnum(C))
      C = '_';
  if (Name.size() > 60)
    Name.resize(60);
  llvm::SmallString<128> Dir(Root);
  llvm::sys::path::append(Dir, llvm::Twine(Counter++) + "-" + Name);

  FactWriter W(Ctx, RI);
  W.collect(Verdict);
  return W.write(Dir);
}
