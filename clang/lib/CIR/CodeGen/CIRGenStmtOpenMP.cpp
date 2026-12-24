//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Emit OpenMP Stmt nodes as CIR code.
//
//===----------------------------------------------------------------------===//

#include "CIRGenBuilder.h"
#include "CIRGenFunction.h"
#include "CIRGenOpenMPClause.h"
#include "CIRGenOpenMPConstructDecomposition.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "clang/AST/OpenMPClause.h"
#include "clang/AST/StmtOpenMP.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Frontend/OpenMP/OMP.h"
#include "llvm/Frontend/OpenMP/OMPConstants.h"
#include "llvm/Support/SaveAndRestore.h"
#include <type_traits>
using namespace clang;
using namespace clang::CIRGen;

mlir::LogicalResult
CIRGenFunction::emitOMPScopeDirective(const OMPScopeDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPScopeDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPErrorDirective(const OMPErrorDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPErrorDirective");
  return mlir::failure();
}

/// Report \p item's synthesized clauses as not-yet-implemented: having no AST
/// node, they cannot go through the clause emitters.
static mlir::LogicalResult
checkSynthesizedClauses(CIRGenFunction &cgf, const OMPExecutableDirective &s,
                        omp::ConstructQueue::const_iterator item) {
  mlir::LogicalResult res = mlir::success();
  for (llvm::omp::Clause synth : item->synthesized) {
    cgf.getCIRGenModule().errorNYI(s.getSourceRange(),
                                   (llvm::Twine("OpenMP synthesized '") +
                                    llvm::omp::getOpenMPClauseName(synth) +
                                    "' clause from construct decomposition")
                                       .str());
    res = mlir::failure();
  }
  return res;
}

/// Returns \p s's nested OpenMP directive -- its body after unwrapping any
/// single-statement compounds -- or null if the body isn't itself a single
/// OpenMP directive.
static const OMPExecutableDirective *
getSingleNestedOMPDirective(const OMPExecutableDirective &s) {
  const Stmt *body =
      s.getInnermostCapturedStmt()->getCapturedStmt()->IgnoreContainers(
          /*IgnoreCaptured=*/true);
  return dyn_cast<OMPExecutableDirective>(body);
}

/// Returns true if \p dir is a leaf construct kind that participates in
/// CIR's "combined" op marking (see hasCombinableNestedLeaf).
static bool isCombinableLeaf(llvm::omp::Directive dir) {
  switch (dir) {
  case llvm::omp::OMPD_target:
  case llvm::omp::OMPD_parallel:
  case llvm::omp::OMPD_teams:
  case llvm::omp::OMPD_for:
  case llvm::omp::OMPD_distribute:
    return true;
  default:
    return false;
  }
}

/// Returns true if \p s's body is itself an OpenMP directive that combines
/// with \p s for codegen purposes, e.g. explicitly-nested `target` +
/// `parallel` written as separate pragmas rather than `target parallel`.
static bool hasCombinableNestedLeaf(const OMPExecutableDirective &s) {
  const OMPExecutableDirective *nested = getSingleNestedOMPDirective(s);
  if (!nested)
    return false;
  return isCombinableLeaf(
      llvm::omp::getLeafConstructsOrSelf(nested->getDirectiveKind()).front());
}

/// Finds the loop directive nested (possibly transitively) inside \p s.
static const OMPLoopDirective *
findNestedOMPLoopDirective(const OMPExecutableDirective &s) {
  const OMPExecutableDirective *nested = getSingleNestedOMPDirective(s);
  if (!nested)
    return nullptr;
  if (const auto *loopDir = dyn_cast<OMPLoopDirective>(nested))
    return loopDir;
  return findNestedOMPLoopDirective(*nested);
}

/// Returns true if \p s is a target SPMD construct: a combined
/// `target parallel for` or `target teams distribute parallel for`, or the
/// same construct written with explicitly nested directives, e.g. a `target`
/// whose body is a `parallel` whose body is a `for`.
static bool isTargetSPMD(const OMPExecutableDirective &s) {
  switch (s.getDirectiveKind()) {
  case llvm::omp::OMPD_target_parallel_for:
  case llvm::omp::OMPD_target_teams_distribute_parallel_for:
    return true;
  case llvm::omp::OMPD_target: {
    const OMPExecutableDirective *nested = getSingleNestedOMPDirective(s);
    if (!nested)
      return false;
    if (nested->getDirectiveKind() == llvm::omp::OMPD_parallel_for ||
        nested->getDirectiveKind() ==
            llvm::omp::OMPD_teams_distribute_parallel_for)
      return true;
    if (nested->getDirectiveKind() == llvm::omp::OMPD_parallel) {
      const OMPExecutableDirective *loop = getSingleNestedOMPDirective(*nested);
      return loop && loop->getDirectiveKind() == llvm::omp::OMPD_for;
    }
    if (nested->getDirectiveKind() != llvm::omp::OMPD_teams)
      return false;
    const OMPExecutableDirective *distribute =
        getSingleNestedOMPDirective(*nested);
    return distribute && distribute->getDirectiveKind() ==
                             llvm::omp::OMPD_distribute_parallel_for;
  }
  case llvm::omp::OMPD_target_teams: {
    // `target teams` (combined) with a separately, explicitly nested
    // `distribute parallel for` (composite, split off).
    const OMPExecutableDirective *distribute = getSingleNestedOMPDirective(s);
    return distribute && distribute->getDirectiveKind() ==
                             llvm::omp::OMPD_distribute_parallel_for;
  }
  default:
    return false;
  }
}

/// Returns true if \p s is (or is equivalent to) a `target teams distribute`
/// construct: the combined form, or any mix of explicit nesting and
/// combined forms of `target`, `teams`, and `distribute`.
static bool isTargetTeamsDistribute(const OMPExecutableDirective &s) {
  if (s.getDirectiveKind() == llvm::omp::OMPD_target_teams_distribute)
    return true;

  const OMPExecutableDirective *teams = nullptr;
  if (s.getDirectiveKind() == llvm::omp::OMPD_target_teams) {
    teams = &s;
  } else if (s.getDirectiveKind() == llvm::omp::OMPD_target) {
    teams = getSingleNestedOMPDirective(s);
    if (!teams)
      return false;
    if (teams->getDirectiveKind() == llvm::omp::OMPD_teams_distribute)
      return true;
    if (teams->getDirectiveKind() != llvm::omp::OMPD_teams)
      return false;
  } else {
    return false;
  }

  const OMPExecutableDirective *distribute =
      getSingleNestedOMPDirective(*teams);
  return distribute &&
         distribute->getDirectiveKind() == llvm::omp::OMPD_distribute;
}

static mlir::LogicalResult
emitParallelClauses(CIRGenFunction &cgf, CIRGenModule &cgm,
                    CIRGenBuilderTy &builder, mlir::Location loc,
                    llvm::ArrayRef<const OMPClause *> clauses,
                    mlir::omp::ParallelOperands &clauseOps) {
  OpenMPClauseEmitter ce(cgf, cgm, builder, loc, clauses);
  ce.emitIf(clauseOps, llvm::omp::Directive::OMPD_parallel);
  ce.emitNumThreads(clauseOps);
  ce.emitProcBind(clauseOps);
  return ce.emitNYI</*supported=*/OMPIfClause, OMPNumThreadsClause,
                    OMPProcBindClause, OMPSharedClause>(
      /*nyi=*/OpenMPNYIClauseList<OMPAllocateClause, OMPCopyinClause,
                                  OMPDefaultClause, OMPFirstprivateClause,
                                  OMPPrivateClause, OMPReductionClause>{},
      llvm::omp::Directive::OMPD_parallel);
}

/// Emits the contents of an OpenMP region op's \p block in a new lexical scope
/// and terminates the block with a \p TermOp. The scope's cleanups (e.g.
/// lifetime markers of locals declared in the region) are emitted before the
/// terminator; destroying the scope instead would make it terminate the block
/// with a cir.yield.
template <typename TermOp>
static mlir::LogicalResult
emitOMPRegionBody(CIRGenFunction &cgf, mlir::Block &block, mlir::Location begin,
                  mlir::Location end,
                  llvm::function_ref<mlir::LogicalResult()> emitBody) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(&block);

  CIRGenFunction::LexicalScope ls{cgf, begin, &block};
  mlir::LogicalResult res = emitBody();
  ls.forceCleanup();
  TermOp::create(builder, end);
  return res;
}

/// Emits an omp.parallel op. When \p isComposite is set, this omp.parallel is
/// a leaf of a composite construct, e.g. the `parallel` in `distribute
/// parallel for`, and gets the `composite` attribute set. \p counterMolds is
/// only used by composite callers. Used to create privatized induction
/// variable(s) that can be used inside the loop nest.
template <typename DirectiveTy>
static mlir::LogicalResult emitParallelOp(
    CIRGenFunction &cgf, const DirectiveTy &s, const omp::ConstructQueue &queue,
    omp::ConstructQueue::const_iterator item, mlir::Location begin,
    mlir::Location end, const mlir::omp::ParallelOperands &clauseOps,
    llvm::function_ref<mlir::LogicalResult()> emitBody,
    bool isComposite = false,
    llvm::ArrayRef<std::pair<const VarDecl *, Address>> counterMolds = {}) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  CIRGenModule &cgm = cgf.getCIRGenModule();

  // hasCancel() reports a nested cancel/cancellation point directive in the
  // body, not a clause on `parallel`, so it can't be an emitParallelClauses()
  // NYI check.
  // OMPParallelMasterDirective does not expose a cancellation flag.
  if constexpr (!std::is_same_v<DirectiveTy, OMPParallelMasterDirective>) {
    if (s.hasCancel()) {
      cgm.errorNYI(s.getBeginLoc(),
                   "OpenMP 'cancel' or 'cancellation point' inside a parallel "
                   "region");
      return mlir::failure();
    }
  }
  // Only set for reduction(task: ...), already rejected as NYI above.
  assert(!s.getTaskReductionRefExpr() &&
         "reduction(task: ...) should already be rejected as NYI");

  auto parallelOp = mlir::omp::ParallelOp::create(builder, begin, clauseOps);

  mlir::Block &block = parallelOp.getRegion().emplaceBlock();
  for (auto &counterMold : counterMolds)
    block.addArgument(counterMold.second.getPointer().getType(), begin);

  mlir::LogicalResult res = emitOMPRegionBody<mlir::omp::TerminatorOp>(
      cgf, block, begin, end, [&]() -> mlir::LogicalResult {
        // Bind each composite loop counter to its private block argument.
        for (auto [idx, counterMold] : llvm::enumerate(counterMolds)) {
          const VarDecl *vd = counterMold.first;
          Address moldAddr = counterMold.second;
          Address privAddr(block.getArgument(idx), moldAddr.getElementType(),
                           moldAddr.getAlignment());
          cgf.replaceAddrOfLocalVar(vd, privAddr);
          cgf.symbolTable.insert(vd, privAddr.getPointer());
        }
        return emitBody();
      });

  // omp.composite/omp.combined describe the nested leaves emitted by the body
  // above, so they are only attached once that succeeded: a body that bailed
  // out leaves an empty region, which omp.composite's verifier rejects with
  // an error that would mask the original diagnostic.
  if (res.succeeded()) {
    if (isComposite)
      parallelOp.setComposite(true);
    else if (!omp::isLastItemInQueue(item, queue) ||
             hasCombinableNestedLeaf(
                 static_cast<const OMPExecutableDirective &>(s)))
      parallelOp.setCombined(true);
  }
  return res;
}

/// Checks, emits clauses for, and emits an omp.parallel for the `parallel`
/// directive at \p parallelItem, deferring to \p emitBody for the region's
/// contents.
template <typename DirectiveTy>
static mlir::LogicalResult emitParallel(
    CIRGenFunction &cgf, const DirectiveTy &s, const omp::ConstructQueue &queue,
    omp::ConstructQueue::const_iterator parallelItem, mlir::Location begin,
    mlir::Location end, llvm::function_ref<mlir::LogicalResult()> emitBody) {
  if (mlir::failed(checkSynthesizedClauses(cgf, s, parallelItem)))
    return mlir::failure();

  mlir::omp::ParallelOperands parallelOps;
  if (mlir::failed(emitParallelClauses(cgf, cgf.getCIRGenModule(),
                                       cgf.getBuilder(), begin,
                                       parallelItem->clauses, parallelOps)))
    return mlir::failure();

  return emitParallelOp(cgf, s, queue, parallelItem, begin, end, parallelOps,
                        emitBody);
}

/// Evaluates the clauses allowed on an omp.teams leaf; none are supported
/// yet, so every eligible clause is reported as NYI.
static mlir::LogicalResult
emitTeamsClauses(CIRGenFunction &cgf, CIRGenModule &cgm,
                 CIRGenBuilderTy &builder, mlir::Location loc,
                 llvm::ArrayRef<const OMPClause *> clauses,
                 mlir::omp::TeamsOperands &clauseOps) {
  OpenMPClauseEmitter ce(cgf, cgm, builder, loc, clauses);
  return ce.emitNYI</*supported=*/>(
      /*nyi=*/OpenMPNYIClauseList<
          OMPAllocateClause, OMPDefaultClause, OMPDynGroupprivateClause,
          OMPFirstprivateClause, OMPIfClause, OMPMessageClause,
          OMPNumTeamsClause, OMPPrivateClause, OMPReductionClause,
          OMPSharedClause, OMPThreadLimitClause, OMPXAttributeClause>{},
      llvm::omp::Directive::OMPD_teams);
}

template <typename DirectiveTy>
static mlir::LogicalResult
emitTeamsOp(CIRGenFunction &cgf, const DirectiveTy &s,
            const omp::ConstructQueue &queue,
            omp::ConstructQueue::const_iterator item, mlir::Location begin,
            mlir::Location end, const mlir::omp::TeamsOperands &clauseOps,
            llvm::function_ref<mlir::LogicalResult()> emitBody) {
  CIRGenBuilderTy &builder = cgf.getBuilder();

  auto teamsOp = mlir::omp::TeamsOp::create(builder, begin, clauseOps);
  if (!omp::isLastItemInQueue(item, queue) ||
      hasCombinableNestedLeaf(static_cast<const OMPExecutableDirective &>(s)))
    teamsOp.setCombined(true);

  mlir::Block &block = teamsOp.getRegion().emplaceBlock();
  return emitOMPRegionBody<mlir::omp::TerminatorOp>(cgf, block, begin, end,
                                                    emitBody);
}

/// Checks, emits clauses for, and emits an omp.teams for the `teams`
/// directive at \p teamsItem, deferring to \p emitBody for the region's
/// contents.
template <typename DirectiveTy>
static mlir::LogicalResult emitTeams(
    CIRGenFunction &cgf, const DirectiveTy &s, const omp::ConstructQueue &queue,
    omp::ConstructQueue::const_iterator teamsItem, mlir::Location begin,
    mlir::Location end, llvm::function_ref<mlir::LogicalResult()> emitBody) {
  if (mlir::failed(checkSynthesizedClauses(cgf, s, teamsItem)))
    return mlir::failure();

  mlir::omp::TeamsOperands teamsOps;
  if (mlir::failed(emitTeamsClauses(cgf, cgf.getCIRGenModule(),
                                    cgf.getBuilder(), begin, teamsItem->clauses,
                                    teamsOps)))
    return mlir::failure();

  return emitTeamsOp(cgf, s, queue, teamsItem, begin, end, teamsOps, emitBody);
}

mlir::LogicalResult
CIRGenFunction::emitOMPParallelDirective(const OMPParallelDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator item = queue.begin();

  return emitParallel(
      *this, s, queue, item, begin, end, [&]() -> mlir::LogicalResult {
        // emitStmt() rejects CapturedStmt directly; the
        // parent construct must unwrap it, so emit the
        // inner statement instead.
        const CapturedStmt *cs = s.getCapturedStmt(llvm::omp::OMPD_parallel);
        return emitStmt(cs->getCapturedStmt(),
                        /*useCurrentScope=*/true);
      });
}

void CIRGenFunction::emitOMPNoLifetimeVarDecl(const VarDecl &d) {
  llvm::SaveAndRestore<bool> noLifetimeMarkers(shouldEmitLifetimeMarkers,
                                               false);
  emitVarDecl(d);
}

/// Emits a single Sema-generated pre-init statement for an OpenMP loop
/// directive: a VarDecl's DeclStmt is lowered directly (it has no
/// initializer CIRGenFunction::emitStmt can handle on its own), everything
/// else goes through the general statement emitter.
static mlir::LogicalResult emitLoopPreInit(CIRGenFunction &cgf,
                                           const Stmt *preInit) {
  if (const auto *declStmt = dyn_cast<DeclStmt>(preInit)) {
    for (const Decl *d : declStmt->decls())
      cgf.emitOMPNoLifetimeVarDecl(cast<VarDecl>(*d));
    return mlir::success();
  }
  return cgf.emitStmt(preInit, /*useCurrentScope=*/true);
}

/// Emits the Sema-generated pre-init statements for an OpenMP loop directive.
static mlir::LogicalResult emitLoopPreInits(CIRGenFunction &cgf,
                                            const Stmt *preInits) {
  if (!preInits)
    return mlir::success();

  if (const auto *compound = dyn_cast<CompoundStmt>(preInits)) {
    for (const Stmt *stmt : compound->body())
      if (emitLoopPreInit(cgf, stmt).failed())
        return mlir::failure();
    return mlir::success();
  }

  return emitLoopPreInit(cgf, preInits);
}

/// Emits the Sema-generated pre-init statements of \p s's clauses, which
/// declare the `.capture_expr.` temporaries their expressions refer to.
static mlir::LogicalResult emitClausePreInits(CIRGenFunction &cgf,
                                              const OMPExecutableDirective &s) {
  for (const OMPClause *c : s.clauses())
    if (const auto *withPreInit = OMPClauseWithPreInit::get(c))
      if (emitLoopPreInits(cgf, withPreInit->getPreInitStmt()).failed())
        return mlir::failure();
  return mlir::success();
}

/// Returns the variables declared by the Sema-generated pre-init statements
/// of an OpenMP loop directive (see emitLoopPreInits).
static llvm::SmallVector<const VarDecl *>
getLoopPreInitVars(const Stmt *preInits) {
  llvm::SmallVector<const VarDecl *> vars;
  auto addVars = [&](const Stmt *stmt) {
    if (const auto *declStmt = dyn_cast<DeclStmt>(stmt))
      for (const Decl *d : declStmt->decls())
        vars.push_back(cast<VarDecl>(d));
  };
  if (!preInits)
    return vars;
  if (const auto *compound = dyn_cast<CompoundStmt>(preInits))
    llvm::for_each(compound->body(), addVars);
  else
    addVars(preInits);
  return vars;
}

/// Returns the first `continue` in \p s that is not nested in an inner loop,
/// i.e. one that targets the loop whose body is \p s.
static const ContinueStmt *findLoopBodyContinue(const Stmt *s) {
  if (!s || isa<ForStmt, WhileStmt, DoStmt, CXXForRangeStmt>(s))
    return nullptr;
  if (const auto *continueStmt = dyn_cast<ContinueStmt>(s))
    return continueStmt;
  for (const Stmt *child : s->children())
    if (const ContinueStmt *continueStmt = findLoopBodyContinue(child))
      return continueStmt;
  return nullptr;
}

/// Emits an omp.loop_nest that iterates a normalized `[0, tripCount)` range
/// and recomputes the real induction variable each iteration using the given
/// update expression.
static mlir::LogicalResult
emitOMPLoopNest(CIRGenFunction &cgf, const ForStmt &forStmt, mlir::Value lb,
                mlir::Value ub, mlir::Value step, const VarDecl *ivDecl,
                const Expr *update) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Location loc = cgf.getLoc(forStmt.getSourceRange());

  auto loopNestOp = mlir::omp::LoopNestOp::create(
      builder, loc, /*collapse_num_loops=*/1, lb, ub, step,
      /*loop_inclusive=*/false, /*tile_sizes=*/nullptr);
  mlir::Block &block = loopNestOp.getRegion().emplaceBlock();
  block.addArgument(lb.getType(), loc);

  return emitOMPRegionBody<mlir::omp::YieldOp>(
      cgf, block, loc, cgf.getLoc(forStmt.getEndLoc()),
      [&]() -> mlir::LogicalResult {
        // Store the normalized counter block argument into the normalized
        // loop variable's storage location, then let Sema's update expression
        // recompute the real induction variable from it.
        mlir::Value iv = block.getArgument(0);
        Address ivAddr = cgf.getAddrOfLocalVar(ivDecl);
        mlir::Value civVal =
            builder.createBuiltinIntCast(loc, iv, ivAddr.getElementType());
        builder.createStore(loc, civVal, ivAddr);
        cgf.emitIgnoredExpr(update);

        if (!forStmt.getBody())
          return mlir::success();
        return cgf.emitStmt(forStmt.getBody(), /*useCurrentScope=*/true);
      });
}

/// Evaluates the clauses allowed on the `for` directive; none are supported
/// yet, so every eligible clause is reported as NYI.
static mlir::LogicalResult
emitWsloopClauses(CIRGenFunction &cgf, CIRGenModule &cgm,
                  CIRGenBuilderTy &builder, mlir::Location loc,
                  llvm::ArrayRef<const OMPClause *> clauses,
                  mlir::omp::WsloopOperands &clauseOps) {
  OpenMPClauseEmitter ce(cgf, cgm, builder, loc, clauses);
  return ce.emitNYI</*supported=*/>(
      /*nyi=*/OpenMPNYIClauseList<
          OMPAllocateClause, OMPCollapseClause, OMPFirstprivateClause,
          OMPLastprivateClause, OMPLinearClause, OMPNowaitClause,
          OMPOrderClause, OMPOrderedClause, OMPPrivateClause,
          OMPReductionClause, OMPScheduleClause>{},
      llvm::omp::Directive::OMPD_for);
}

/// Creates a module-level `omp.private` op (a "privatizer") for a scalar
/// of CIR type elemTy.
static mlir::omp::PrivateClauseOp emitScalarPrivatizer(CIRGenModule &cgm,
                                                       mlir::Location loc,
                                                       llvm::StringRef baseName,
                                                       mlir::Type elemTy) {
  // getGlobalValue() is an O(1) cache lookup, unlike
  // mlir::SymbolTable::lookupSymbolIn()'s O(n) module scan.
  unsigned uniquingCounter = 0;
  llvm::SmallString<64> name = mlir::SymbolTable::generateSymbolName<64>(
      (baseName + ".privatizer").str(),
      [&](llvm::StringRef candidate) {
        return cgm.getGlobalValue(candidate) != nullptr;
      },
      uniquingCounter);

  mlir::ModuleOp mod = cgm.getModule();
  mlir::OpBuilder b(mod.getContext());
  b.setInsertionPointToEnd(mod.getBody());
  auto privatizer = mlir::omp::PrivateClauseOp::create(
      b, loc, mlir::TypeRange{}, b.getStringAttr(name),
      mlir::TypeAttr::get(elemTy));
  cgm.insertGlobalSymbol(privatizer);
  return privatizer;
}

/// Registers a loop counter as predetermined-private on the associated loop
/// wrapper op.
static Address emitLoopPrivateCounter(CIRGenFunction &cgf, CIRGenModule &cgm,
                                      mlir::Location loc,
                                      const VarDecl *privateVd,
                                      mlir::omp::PrivateClauseOps &clauseOps) {
  cgf.emitOMPNoLifetimeVarDecl(*privateVd);
  Address moldAddr = cgf.getAddrOfLocalVar(privateVd);

  mlir::omp::PrivateClauseOp privatizer = emitScalarPrivatizer(
      cgm, loc, privateVd->getName(), moldAddr.getElementType());

  clauseOps.privateVars.push_back(moldAddr.getPointer());
  clauseOps.privateSyms.push_back(
      mlir::FlatSymbolRefAttr::get(privatizer.getSymNameAttr()));
  return moldAddr;
}

/// Returns the `for` loop associated with \p s, or reports NYI and returns
/// null if the loop can't be emitted yet. Checked before any op is created,
/// so that a failure doesn't leave behind a loop wrapper or SPMD target
/// without its omp.loop_nest.
static const ForStmt *getSupportedLoopForStmt(CIRGenFunction &cgf,
                                              const OMPLoopDirective &s) {
  CIRGenModule &cgm = cgf.getCIRGenModule();
  const Stmt *loopStmt = s.getInnermostCapturedStmt()->getCapturedStmt();
  const auto *forStmt = dyn_cast<ForStmt>(loopStmt);
  if (!forStmt) {
    assert(isa<CXXForRangeStmt>(loopStmt) &&
           "expected a for or range-based for loop");
    cgm.errorNYI(loopStmt->getSourceRange(),
                 "range-based for loop in an OpenMP loop directive");
    return nullptr;
  }

  // A `continue` lowers to cir.continue, which must be nested in a CIR loop,
  // and omp.loop_nest is not one.
  if (const ContinueStmt *continueStmt =
          findLoopBodyContinue(forStmt->getBody())) {
    cgm.errorNYI(continueStmt->getSourceRange(),
                 "continue in an OpenMP loop body");
    return nullptr;
  }
  return forStmt;
}

/// Emits the trip count of the loop associated with \p s: Sema's iteration
/// count if the loop's precondition holds, and zero otherwise. The iteration
/// count is only meaningful when the loop runs at least once; e.g. for
/// `for (unsigned i = 10; i < 0; i += 2)` its arithmetic wraps to a positive
/// value.
static mlir::Value emitLoopTripCount(CIRGenFunction &cgf,
                                     const OMPLoopDirective &s) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Location loc = cgf.getLoc(s.getBeginLoc());
  mlir::Value preCond = cgf.evaluateExprAsBool(s.getPreCond());
  mlir::Value numIterations = cgf.emitScalarExpr(s.getNumIterations());
  mlir::Value zero = builder.getConstInt(
      loc, mlir::cast<cir::IntType>(numIterations.getType()), 0);
  return builder.createSelect(loc, preCond, numIterations, zero);
}

/// Returns true if the trip count of the loop associated with \p s can be
/// computed on the host and forwarded via host_eval (see
/// emitHostEvalLoopBounds). The host evaluates the loop's bounds and step
/// outside the omp.target, while the loop evaluates them again in its own
/// context, e.g. inside a nested parallel region. Both only agree if none of
/// these expressions has side effects; e.g. a step of omp_get_num_threads()
/// differs between the two.
static bool canHostEvalTripCount(CIRGenFunction &cgf,
                                 const OMPLoopDirective &s) {
  const ASTContext &ctx = cgf.getContext();
  for (const VarDecl *vd : getLoopPreInitVars(s.getPreInits()))
    if (const Expr *init = vd->getInit(); init && init->HasSideEffects(ctx))
      return false;
  return !s.getPreCond()->HasSideEffects(ctx) &&
         !s.getNumIterations()->HasSideEffects(ctx);
}

/// Computes a target SPMD loop's normalized `[0, tripCount)` bounds at the
/// host insertion point, as builtin-integer values for the enclosing
/// omp.target's host_eval operands. All three are forwarded even though
/// only the trip count is runtime-dependent, since the dialect requires an
/// SPMD loop_nest's bounds to be host-evaluated in full.
///
/// The pre-init variables emitted here are only visible to the trip count
/// computation. The loop inside the omp.target emits them again, since its
/// isolated region can't use values defined outside of it.
static std::optional<CIRGenFunction::OMPHostEvalBounds>
emitHostEvalLoopBounds(CIRGenFunction &cgf, const OMPLoopDirective &s) {
  llvm::SmallVector<const VarDecl *> preInitVars =
      getLoopPreInitVars(s.getPreInits());
  llvm::SmallVector<CIRGenFunction::DeclMapRevertingRAII, 4> preInitShadows;
  preInitShadows.reserve(preInitVars.size());
  for (const VarDecl *vd : preInitVars)
    preInitShadows.emplace_back(cgf, vd);
  CIRGenFunction::SymTableScopeTy preInitScope(cgf.symbolTable);

  if (emitLoopPreInits(cgf, s.getPreInits()).failed())
    return std::nullopt;
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Location loc = cgf.getLoc(s.getBeginLoc());
  mlir::Value tripCountCir = emitLoopTripCount(cgf, s);
  auto cirIntType = mlir::cast<cir::IntType>(tripCountCir.getType());
  CIRGenFunction::OMPHostEvalBounds hev;
  hev.zero = builder.createBuiltinIntCast(
      loc, builder.getConstInt(loc, cirIntType, 0));
  hev.tripCount = builder.createBuiltinIntCast(loc, tripCountCir);
  hev.one = builder.createBuiltinIntCast(
      loc, builder.getConstInt(loc, cirIntType, 1));
  return hev;
}

/// Computes an OMPLoopDirective's normalized `[0, tripCount)` bounds, as
/// builtin-integer values ready for an omp.loop_nest.
///
/// If \p consumingHostEval is true, the enclosing omp.target already
/// host_eval'd this loop's trip count, so that value is reused here instead
/// of re-emitting the trip-count expression. Otherwise, the caller must have
/// already run preinits (see emitLoopPreInits) before calling this function.
static void emitOMPLoopNestBounds(CIRGenFunction &cgf,
                                  const OMPLoopDirective &s,
                                  bool consumingHostEval, mlir::Value &zero,
                                  mlir::Value &tripCount, mlir::Value &one) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Location loc = cgf.getLoc(s.getBeginLoc());

  if (consumingHostEval) {
    // Consume the host_eval bounds forwarded by the enclosing omp.target.
    cgf.ompHostEvalBounds->applied = true;
    zero = cgf.ompHostEvalBounds->zero;
    tripCount = cgf.ompHostEvalBounds->tripCount;
    one = cgf.ompHostEvalBounds->one;
  } else {
    mlir::Value tripCountCir = emitLoopTripCount(cgf, s);
    auto cirIntType = mlir::cast<cir::IntType>(tripCountCir.getType());
    zero = builder.createBuiltinIntCast(
        loc, builder.getConstInt(loc, cirIntType, 0));
    one = builder.createBuiltinIntCast(loc,
                                       builder.getConstInt(loc, cirIntType, 1));
    tripCount = builder.createBuiltinIntCast(loc, tripCountCir);
  }
}

/// Lowers an OMPLoopDirective to an omp.loop_nest wrapped by an \p OpTy
/// (omp.wsloop or omp.distribute).
template <typename OpTy, typename OperandsTy>
static mlir::LogicalResult emitOMPLoop(CIRGenFunction &cgf,
                                       const OMPLoopDirective &s,
                                       OperandsTy &clauseOps) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  CIRGenModule &cgm = cgf.getCIRGenModule();
  mlir::Location loc = cgf.getLoc(s.getBeginLoc());

  const ForStmt *forStmt = getSupportedLoopForStmt(cgf, s);
  if (!forStmt)
    return mlir::failure();

  if (emitLoopPreInits(cgf, s.getPreInits()).failed())
    return mlir::failure();

  // True when the enclosing omp.target already computed this loop's trip
  // count (see emitHostEvalLoopBounds) and forwarded it via
  // cgf.ompHostEvalBounds.
  bool consumingHostEval =
      cgf.ompHostEvalBounds && !cgf.ompHostEvalBounds->applied;

  // Allocate storage for Sema's normalized 0-based loop counter.
  const auto *ivDecl =
      cast<VarDecl>(cast<DeclRefExpr>(s.getIterationVariable())->getDecl());
  cgf.emitOMPNoLifetimeVarDecl(*ivDecl);
  // Each counter is rebound below to the loop wrapper's private block
  // argument; these restore the counters' original addresses when this
  // function returns, so code after the loop doesn't refer to the region.
  llvm::SmallVector<CIRGenFunction::DeclMapRevertingRAII, 4> counterShadows;
  llvm::SmallVector<std::pair<const VarDecl *, Address>, 4> counterMolds;
  counterShadows.reserve(s.counters().size());
  counterMolds.reserve(s.counters().size());
  for (auto [counter, privateCounter] :
       llvm::zip_equal(s.counters(), s.private_counters())) {
    const auto *vd = cast<VarDecl>(cast<DeclRefExpr>(counter)->getDecl());
    const auto *privateVd =
        cast<VarDecl>(cast<DeclRefExpr>(privateCounter)->getDecl());
    counterShadows.emplace_back(cgf, vd);
    counterMolds.emplace_back(
        vd, emitLoopPrivateCounter(cgf, cgm, loc, privateVd, clauseOps));
  }

  mlir::Value zero, tripCount, one;
  emitOMPLoopNestBounds(cgf, s, consumingHostEval, zero, tripCount, one);

  auto loopOp = OpTy::create(builder, loc, clauseOps);
  mlir::Block *innerBlock = new mlir::Block();
  // Ensures the block arguments match BlockArgOpenMPOpInterface's expected
  // order.
  for (auto &counterMold : counterMolds)
    innerBlock->addArgument(counterMold.second.getPointer().getType(), loc);
  loopOp.getRegion().push_back(innerBlock);

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(innerBlock);

  // Bind each counter to its private block argument.
  for (unsigned idx = 0; idx < counterMolds.size(); ++idx) {
    const VarDecl *vd = counterMolds[idx].first;
    Address moldAddr = counterMolds[idx].second;
    Address privAddr(innerBlock->getArgument(idx), moldAddr.getElementType(),
                     moldAddr.getAlignment());
    cgf.replaceAddrOfLocalVar(vd, privAddr);
    cgf.symbolTable.insert(vd, privAddr.getPointer());
  }

  return emitOMPLoopNest(cgf, *forStmt, zero, tripCount, one, ivDecl,
                         s.updates()[0]);
}

/// Lowers an OMPLoopDirective's `for` directive to an omp.wsloop +
/// omp.loop_nest.
static mlir::LogicalResult
emitOMPWorksharingLoop(CIRGenFunction &cgf, const OMPLoopDirective &s,
                       omp::ConstructQueue::const_iterator item) {
  if (mlir::failed(checkSynthesizedClauses(cgf, s, item)))
    return mlir::failure();

  mlir::omp::WsloopOperands clauseOps;
  if (emitWsloopClauses(cgf, cgf.getCIRGenModule(), cgf.getBuilder(),
                        cgf.getLoc(s.getBeginLoc()), item->clauses, clauseOps)
          .failed())
    return mlir::failure();

  return emitOMPLoop<mlir::omp::WsloopOp>(cgf, s, clauseOps);
}

/// Evaluates the clauses allowed on the `distribute` directive; none are
/// supported yet, so every eligible clause is reported as NYI.
static mlir::LogicalResult
emitDistributeClauses(CIRGenFunction &cgf, CIRGenModule &cgm,
                      CIRGenBuilderTy &builder, mlir::Location loc,
                      llvm::ArrayRef<const OMPClause *> clauses,
                      mlir::omp::DistributeOperands &clauseOps) {
  OpenMPClauseEmitter ce(cgf, cgm, builder, loc, clauses);
  return ce.emitNYI</*supported=*/>(
      /*nyi=*/OpenMPNYIClauseList<OMPAllocateClause, OMPCollapseClause,
                                  OMPDistScheduleClause, OMPFirstprivateClause,
                                  OMPLastprivateClause, OMPOrderClause,
                                  OMPPrivateClause>{},
      llvm::omp::Directive::OMPD_distribute);
}

/// Lowers an OMPLoopDirective's `distribute` directive to an omp.distribute +
/// omp.loop_nest, sharing the canonical loop lowering with the worksharing
/// loop (see emitOMPLoop).
static mlir::LogicalResult
emitOMPDistributeLoop(CIRGenFunction &cgf, const OMPLoopDirective &s,
                      omp::ConstructQueue::const_iterator item) {
  if (mlir::failed(checkSynthesizedClauses(cgf, s, item)))
    return mlir::failure();

  mlir::omp::DistributeOperands clauseOps;
  if (emitDistributeClauses(cgf, cgf.getCIRGenModule(), cgf.getBuilder(),
                            cgf.getLoc(s.getBeginLoc()), item->clauses,
                            clauseOps)
          .failed())
    return mlir::failure();

  return emitOMPLoop<mlir::omp::DistributeOp>(cgf, s, clauseOps);
}

/// Lowers the `distribute parallel for` composite construct's loop leaves
/// into the stacked omp.distribute + omp.wsloop sharing a single
/// omp.loop_nest, with both wrappers marked composite. This runs inside the
/// composite omp.parallel created by the caller (emitOMPDistributeParallelFor
/// below), which privatizes the shared loop counter(s) on itself (matching
/// Flang -- see distribute-parallel-do.f90): the two loop wrappers here stay
/// bare, consuming the same private block argument(s) already bound by the
/// enclosing omp.parallel.
static mlir::LogicalResult emitOMPDistributeParallelForLoop(
    CIRGenFunction &cgf, const OMPLoopDirective &s,
    const mlir::omp::DistributeOperands &distributeClauseOps,
    const mlir::omp::WsloopOperands &wsloopClauseOps) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Location loc = cgf.getLoc(s.getBeginLoc());

  const CapturedStmt *capturedStmt = s.getInnermostCapturedStmt();
  const auto *forStmt = cast<ForStmt>(capturedStmt->getCapturedStmt());

  // Allocate storage for Sema's synthetic 0-based loop counter here, inside
  // the composite omp.parallel's region (whose insertion point the caller
  // has already switched to): like the real per-thread counter(s) bound by
  // the enclosing omp.parallel, this storage must live inside the parallel
  // region to get a per-thread copy once the region is outlined, rather
  // than racing across threads if it were hoisted outside like the
  // counter(s)' mold allocas are.
  const auto *ivDecl =
      cast<VarDecl>(cast<DeclRefExpr>(s.getIterationVariable())->getDecl());
  cgf.emitOMPNoLifetimeVarDecl(*ivDecl);

  // The counter(s) were already privatized on the enclosing omp.parallel by
  // the caller, so unlike emitOMPLoop this never runs preinits
  // itself: that already happened before this composite's omp.parallel was
  // created.
  bool consumingHostEval =
      cgf.ompHostEvalBounds && !cgf.ompHostEvalBounds->applied;
  mlir::Value zero, tripCount, one;
  emitOMPLoopNestBounds(cgf, s, consumingHostEval, zero, tripCount, one);

  // Stack the composite loop wrappers around a single shared omp.loop_nest:
  // omp.distribute {composite} > omp.wsloop {composite} > omp.loop_nest.
  mlir::OpBuilder::InsertionGuard guard(builder);
  auto distributeOp =
      mlir::omp::DistributeOp::create(builder, loc, distributeClauseOps);
  distributeOp.getRegion().push_back(new mlir::Block());
  builder.setInsertionPointToStart(&distributeOp.getRegion().front());

  auto wsloopOp = mlir::omp::WsloopOp::create(builder, loc, wsloopClauseOps);
  wsloopOp.getRegion().push_back(new mlir::Block());
  builder.setInsertionPointToStart(&wsloopOp.getRegion().front());

  // Composite is only attached once the loop body has been emitted: a body
  // that bailed out leaves an empty region, which omp.composite's verifier
  // rejects with an error that would mask the original diagnostic.
  mlir::LogicalResult res = emitOMPLoopNest(cgf, *forStmt, zero, tripCount, one,
                                            ivDecl, s.updates()[0]);
  if (res.succeeded()) {
    distributeOp.setComposite(/*val=*/true);
    wsloopOp.setComposite(/*val=*/true);
  }
  return res;
}

/// Emits the `distribute parallel for` composite construct's `distribute`,
/// `parallel` and `for` leaves: \p distributeItem (the first of the three,
/// located in \p queue) and the two leaves following it. Lowers to a
/// composite omp.parallel wrapping the composite omp.distribute + omp.wsloop
/// + omp.loop_nest stack (see emitOMPDistributeParallelForLoop). Shared by
/// emitOMPDistributeParallelForDirective and its `teams`/`target teams`
/// combinations below, which call this once they've peeled off their own
/// (non-composite) outer wrapper(s).
///
/// Templated on \p DirectiveTy (rather than just taking an OMPLoopDirective,
/// like emitOMPDistributeParallelForLoop below does) so the concrete
/// directive type reaches emitParallelOp, which needs it: hasCancel() and
/// getTaskReductionRefExpr() are declared per-concrete-class, not on the
/// common OMPLoopDirective base.
template <typename DirectiveTy>
static mlir::LogicalResult
emitOMPDistributeParallelFor(CIRGenFunction &cgf, const DirectiveTy &s,
                             const omp::ConstructQueue &queue,
                             omp::ConstructQueue::const_iterator distributeItem,
                             mlir::Location begin, mlir::Location end) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  CIRGenModule &cgm = cgf.getCIRGenModule();
  mlir::Location loc = cgf.getLoc(s.getBeginLoc());

  assert(distributeItem->id == llvm::omp::OMPD_distribute &&
         "expected 'distribute' to be the first directive of the composite "
         "construct");
  omp::ConstructQueue::const_iterator parallelItem = std::next(distributeItem);
  assert(parallelItem != queue.end() &&
         parallelItem->id == llvm::omp::OMPD_parallel &&
         "expected a 'parallel' directive nested in 'distribute'");
  omp::ConstructQueue::const_iterator forItem = std::next(parallelItem);
  assert(forItem != queue.end() && forItem->id == llvm::omp::OMPD_for &&
         "expected a 'for' directive nested in 'parallel'");

  if (mlir::failed(checkSynthesizedClauses(cgf, s, distributeItem)))
    return mlir::failure();
  if (mlir::failed(emitClausePreInits(cgf, s)))
    return mlir::failure();
  mlir::omp::DistributeOperands distributeOps;
  if (emitDistributeClauses(cgf, cgm, builder, loc, distributeItem->clauses,
                            distributeOps)
          .failed())
    return mlir::failure();

  if (mlir::failed(checkSynthesizedClauses(cgf, s, parallelItem)))
    return mlir::failure();
  mlir::omp::ParallelOperands parallelOps;
  if (mlir::failed(emitParallelClauses(cgf, cgm, builder, loc,
                                       parallelItem->clauses, parallelOps)))
    return mlir::failure();

  if (mlir::failed(checkSynthesizedClauses(cgf, s, forItem)))
    return mlir::failure();
  mlir::omp::WsloopOperands wsloopOps;
  if (emitWsloopClauses(cgf, cgm, builder, loc, forItem->clauses, wsloopOps)
          .failed())
    return mlir::failure();

  if (!getSupportedLoopForStmt(cgf, s))
    return mlir::failure();

  if (emitLoopPreInits(cgf, s.getPreInits()).failed())
    return mlir::failure();

  // The composite loop's shared counter(s) are privatized on the enclosing
  // omp.parallel (matching Flang: see distribute-parallel-do.f90), not on
  // the omp.distribute/omp.wsloop stack below, which stays bare. (The
  // synthetic 0-based `.omp.iv` counter is allocated separately, inside the
  // omp.parallel region -- see emitOMPDistributeParallelForLoop.)
  llvm::SmallVector<CIRGenFunction::DeclMapRevertingRAII, 4> counterShadows;
  llvm::SmallVector<std::pair<const VarDecl *, Address>, 4> counterMolds;
  counterShadows.reserve(s.counters().size());
  counterMolds.reserve(s.counters().size());
  for (auto [counter, privateCounter] :
       llvm::zip_equal(s.counters(), s.private_counters())) {
    const auto *vd = cast<VarDecl>(cast<DeclRefExpr>(counter)->getDecl());
    const auto *privateVd =
        cast<VarDecl>(cast<DeclRefExpr>(privateCounter)->getDecl());
    counterShadows.emplace_back(cgf, vd);
    counterMolds.emplace_back(
        vd, emitLoopPrivateCounter(cgf, cgm, loc, privateVd, parallelOps));
  }

  return emitParallelOp(
      cgf, s, queue, parallelItem, begin, end, parallelOps,
      [&]() -> mlir::LogicalResult {
        return emitOMPDistributeParallelForLoop(cgf, s, distributeOps,
                                                wsloopOps);
      },
      /*isComposite=*/true, counterMolds);
}

mlir::LogicalResult
CIRGenFunction::emitOMPTaskwaitDirective(const OMPTaskwaitDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPTaskwaitDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPTaskyieldDirective(const OMPTaskyieldDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTaskyieldDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPBarrierDirective(const OMPBarrierDirective &s) {
  mlir::omp::BarrierOp::create(builder, getLoc(s.getBeginLoc()));
  assert(s.clauses().empty() && "omp barrier doesn't support clauses");
  return mlir::success();
}
mlir::LogicalResult
CIRGenFunction::emitOMPMetaDirective(const OMPMetaDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPMetaDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPCanonicalLoop(const OMPCanonicalLoop &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPCanonicalLoop");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPSimdDirective(const OMPSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPTileDirective(const OMPTileDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPTileDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPUnrollDirective(const OMPUnrollDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPUnrollDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPFuseDirective(const OMPFuseDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPFuseDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPForDirective(const OMPForDirective &s) {
  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  return emitOMPWorksharingLoop(*this, s, queue.begin());
}
mlir::LogicalResult
CIRGenFunction::emitOMPForSimdDirective(const OMPForSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPForSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPSectionsDirective(const OMPSectionsDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPSectionsDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPSectionDirective(const OMPSectionDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPSectionDirective");
  return mlir::failure();
}
static mlir::LogicalResult
emitSingleClauses(CIRGenFunction &cgf, CIRGenModule &cgm,
                  CIRGenBuilderTy &builder, mlir::Location loc,
                  llvm::ArrayRef<const OMPClause *> clauses,
                  mlir::omp::SingleOperands &clauseOps) {
  OpenMPClauseEmitter ce(cgf, cgm, builder, loc, clauses);
  ce.emitNowait(clauseOps);
  return ce.emitNYI</*supported=*/OMPNowaitClause>(
      /*nyi=*/OpenMPNYIClauseList<OMPAllocateClause, OMPCopyprivateClause,
                                  OMPFirstprivateClause, OMPPrivateClause>{},
      llvm::omp::Directive::OMPD_single);
}

mlir::LogicalResult
CIRGenFunction::emitOMPSingleDirective(const OMPSingleDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator item = queue.begin();

  if (mlir::failed(checkSynthesizedClauses(*this, s, item)))
    return mlir::failure();

  mlir::omp::SingleOperands clauseOps;
  if (mlir::failed(emitSingleClauses(*this, getCIRGenModule(), builder, begin,
                                     item->clauses, clauseOps)))
    return mlir::failure();

  auto singleOp = mlir::omp::SingleOp::create(builder, begin, clauseOps);
  mlir::Block &block = singleOp.getRegion().emplaceBlock();
  const CapturedStmt *cs = s.getInnermostCapturedStmt();
  return emitOMPRegionBody<mlir::omp::TerminatorOp>(
      *this, block, begin, end, [&] {
        return emitStmt(cs->getCapturedStmt(), /*useCurrentScope=*/true);
      });
}
static mlir::LogicalResult emitMasterOp(CIRGenFunction &cgf,
                                        mlir::Location begin,
                                        mlir::Location end, const Stmt *body) {
  auto masterOp = mlir::omp::MasterOp::create(cgf.getBuilder(), begin);
  mlir::Block &block = masterOp.getRegion().emplaceBlock();
  return emitOMPRegionBody<mlir::omp::TerminatorOp>(
      cgf, block, begin, end,
      [&] { return cgf.emitStmt(body, /*useCurrentScope=*/true); });
}

mlir::LogicalResult
CIRGenFunction::emitOMPMasterDirective(const OMPMasterDirective &s) {
  return emitMasterOp(*this, getLoc(s.getBeginLoc()), getLoc(s.getEndLoc()),
                      s.getAssociatedStmt());
}

/// Emit the 'hint' clause of \p s, if any, into \p hintAttr. Returns failure,
/// after emitting an error, if the hint cannot be represented. \p directive
/// is the directive's name, for the diagnostic.
static mlir::LogicalResult emitHintClause(CIRGenFunction &cgf,
                                          const OMPExecutableDirective &s,
                                          llvm::StringRef directive,
                                          mlir::IntegerAttr &hintAttr) {
  const auto *hint = s.getSingleClause<OMPHintClause>();
  if (!hint)
    return mlir::success();

  uint64_t value =
      hint->getHint()->EvaluateKnownConstInt(cgf.getContext()).getZExtValue();
  // Sema accepts hints that combine uncontended (1) with contended (2), or
  // nonspeculative (4) with speculative (8), but the omp dialect rejects
  // them. OpenMP 5.0 [2.17.12] forbids these combinations, so Sema should
  // diagnose them; once it does, this check can become an assertion.
  if ((value & 0x3) == 0x3 || (value & 0xC) == 0xC) {
    cgf.getCIRGenModule().errorNYI(hint->getBeginLoc(),
                                   (llvm::Twine("OpenMP ") + directive +
                                    " 'hint' combining conflicting sync hints")
                                       .str());
    return mlir::failure();
  }
  hintAttr = mlir::IntegerAttr::get(
      mlir::IntegerType::get(&cgf.getMLIRContext(), 64), value);
  return mlir::success();
}

/// Find or create the module-level declaration of the critical section \p name.
/// Returns null, after emitting an error, if the name is already used by
/// another symbol or the hint cannot be represented.
static mlir::omp::CriticalDeclareOp
getOrCreateCriticalDeclare(CIRGenFunction &cgf, const OMPCriticalDirective &s,
                           llvm::StringRef name, mlir::Location loc) {
  CIRGenModule &cgm = cgf.getCIRGenModule();
  mlir::ModuleOp mod = cgm.getModule();

  if (mlir::Operation *sym = mlir::SymbolTable::lookupSymbolIn(mod, name)) {
    if (auto declareOp = mlir::dyn_cast<mlir::omp::CriticalDeclareOp>(sym))
      return declareOp;
    cgm.errorNYI(s.getBeginLoc(),
                 "OpenMP critical name that clashes with another symbol");
    return nullptr;
  }

  mlir::omp::CriticalDeclareOperands clauseOps;
  clauseOps.symName = mlir::StringAttr::get(&cgf.getMLIRContext(), name);
  if (mlir::failed(emitHintClause(cgf, s, "critical", clauseOps.hint)))
    return nullptr;

  mlir::OpBuilder modBuilder(mod.getBodyRegion());
  return mlir::omp::CriticalDeclareOp::create(modBuilder, loc, clauseOps);
}

mlir::LogicalResult
CIRGenFunction::emitOMPCriticalDirective(const OMPCriticalDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator item = queue.begin();

  if (mlir::failed(checkSynthesizedClauses(*this, s, item)))
    return mlir::failure();

  OpenMPClauseEmitter ce(*this, getCIRGenModule(), builder, begin,
                         item->clauses);
  // The hint is consumed when the named critical section is declared.
  if (mlir::failed(ce.emitNYI</*supported=*/OMPHintClause>(
          /*nyi=*/OpenMPNYIClauseList<>{},
          llvm::omp::Directive::OMPD_critical)))
    return mlir::failure();

  mlir::FlatSymbolRefAttr nameAttr;
  std::string name = s.getDirectiveName().getAsString();
  if (!name.empty()) {
    if (!getOrCreateCriticalDeclare(*this, s, name, begin))
      return mlir::failure();
    nameAttr = mlir::FlatSymbolRefAttr::get(&getMLIRContext(), name);
  }

  mlir::LogicalResult res = mlir::success();
  mlir::omp::CriticalOp::create(
      builder, begin, nameAttr,
      /*bodyBuilder=*/[&](mlir::OpBuilder &b, mlir::Location loc) {
        LexicalScope ls{*this, loc, b.getInsertionBlock()};
        res = emitStmt(s.getAssociatedStmt(), /*useCurrentScope=*/true);
        ls.forceCleanup();
        mlir::omp::TerminatorOp::create(b, end);
      });
  return res;
}
mlir::LogicalResult
CIRGenFunction::emitOMPParallelForDirective(const OMPParallelForDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator parallelItem = queue.begin();
  assert(parallelItem->id == llvm::omp::OMPD_parallel &&
         "expected 'parallel' to be the outermost directive");

  return emitParallel(
      *this, s, queue, parallelItem, begin, end, [&]() -> mlir::LogicalResult {
        omp::ConstructQueue::const_iterator forItem = std::next(parallelItem);
        assert(forItem != queue.end() && forItem->id == llvm::omp::OMPD_for &&
               "expected a 'for' directive nested in 'parallel'");
        return emitOMPWorksharingLoop(*this, s, forItem);
      });
}
mlir::LogicalResult CIRGenFunction::emitOMPParallelForSimdDirective(
    const OMPParallelForSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPParallelForSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPParallelMasterDirective(
    const OMPParallelMasterDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator parallelItem = queue.begin();
  assert(parallelItem != queue.end() &&
         parallelItem->id == llvm::omp::OMPD_parallel &&
         "expected 'parallel' to be the outermost leaf");

  [[maybe_unused]] omp::ConstructQueue::const_iterator masterItem =
      std::next(parallelItem);
  assert(masterItem != queue.end() &&
         masterItem->id == llvm::omp::OMPD_master &&
         omp::isLastItemInQueue(masterItem, queue) &&
         "expected 'master' to be the innermost leaf");

  if (mlir::failed(checkSynthesizedClauses(*this, s, parallelItem)))
    return mlir::failure();

  mlir::omp::ParallelOperands clauseOps;
  if (mlir::failed(emitParallelClauses(*this, getCIRGenModule(), builder, begin,
                                       parallelItem->clauses, clauseOps)))
    return mlir::failure();

  return emitParallelOp(
      *this, s, queue, parallelItem, begin, end, clauseOps,
      [&]() -> mlir::LogicalResult {
        const CapturedStmt *cs = s.getCapturedStmt(llvm::omp::OMPD_parallel);
        return emitMasterOp(*this, begin, end, cs->getCapturedStmt());
      });
}
mlir::LogicalResult CIRGenFunction::emitOMPParallelSectionsDirective(
    const OMPParallelSectionsDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPParallelSectionsDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPTaskDirective(const OMPTaskDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPTaskDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPTaskgroupDirective(const OMPTaskgroupDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTaskgroupDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPTaskgraphDirective(const OMPTaskgraphDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTaskgraphDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPFlushDirective(const OMPFlushDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPFlushDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPDepobjDirective(const OMPDepobjDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPDepobjDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPScanDirective(const OMPScanDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPScanDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPOrderedStandaloneDirective(
    const OMPOrderedStandaloneDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPOrderedStandaloneDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPOrderedBlockAssocDirective(
    const OMPOrderedBlockAssocDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPOrderedBlockAssocDirective");
  return mlir::failure();
}
/// Emit the lvalue of 'x' or 'v' of an atomic construct. Only scalar types
/// with a simple lvalue map onto the single pointer the atomic ops take.
static mlir::FailureOr<LValue>
emitAtomicLValue(CIRGenFunction &cgf, const Expr *e, llvm::StringRef kind) {
  if (!CIRGenFunction::hasScalarEvaluationKind(e->getType())) {
    cgf.getCIRGenModule().errorNYI(
        e->getSourceRange(),
        (llvm::Twine("OpenMP atomic ") + kind + " of non-scalar type").str());
    return mlir::failure();
  }
  LValue lv = cgf.emitLValue(e);
  if (!lv.isSimple()) {
    cgf.getCIRGenModule().errorNYI(
        e->getSourceRange(),
        (llvm::Twine("OpenMP atomic ") + kind + " of non-simple lvalue").str());
    return mlir::failure();
  }
  return lv;
}

/// Emit 'atomic read', which is 'v = x;'.
static mlir::LogicalResult emitAtomicRead(CIRGenFunction &cgf,
                                          const OMPAtomicDirective &s,
                                          mlir::Location begin,
                                          mlir::IntegerAttr hintAttr) {
  CIRGenBuilderTy &builder = cgf.getBuilder();

  mlir::FailureOr<LValue> xLValue = emitAtomicLValue(cgf, s.getX(), "read");
  mlir::FailureOr<LValue> vLValue = emitAtomicLValue(cgf, s.getV(), "read");

  if (mlir::failed(xLValue) || mlir::failed(vLValue))
    return mlir::failure();

  mlir::Value x = xLValue->getAddress().getPointer();
  mlir::Value v = vLValue->getAddress().getPointer();

  mlir::Type x_type = xLValue->getAddress().getElementType();
  mlir::TypeAttr elemTypeAttr = mlir::TypeAttr::get(x_type);

  mlir::omp::AtomicReadOp::create(builder, begin, x, v, elemTypeAttr, hintAttr,
                                  mlir::omp::ClauseMemoryOrderKindAttr{});

  return mlir::success();
}

static mlir::LogicalResult emitAtomicWrite(CIRGenFunction &cgf,
                                           const OMPAtomicDirective &s,
                                           mlir::Location begin,
                                           mlir::IntegerAttr hintAttr) {
  CIRGenBuilderTy &builder = cgf.getBuilder();

  mlir::FailureOr<LValue> xLValue = emitAtomicLValue(cgf, s.getX(), "write");
  if (mlir::failed(xLValue))
    return mlir::failure();

  RValue exprRValue = cgf.emitAnyExpr(s.getExpr());

  mlir::Value x = xLValue->getAddress().getPointer();
  mlir::Value expr = exprRValue.getValue();
  mlir::omp::AtomicWriteOp::create(builder, begin, x, expr, hintAttr,
                                   mlir::omp::ClauseMemoryOrderKindAttr{});

  return mlir::success();
}

/// Emit 'atomic update', which is also the default clause when none are passed.
static mlir::LogicalResult emitAtomicUpdate(CIRGenFunction &cgf,
                                            const OMPAtomicDirective &s,
                                            mlir::Location begin,
                                            mlir::Location end,
                                            mlir::IntegerAttr hintAttr) {
  CIRGenBuilderTy &builder = cgf.getBuilder();

  const Expr *xExpr = s.getX();
  mlir::FailureOr<LValue> xLValue = emitAtomicLValue(cgf, xExpr, "update");
  if (mlir::failed(xLValue))
    return mlir::failure();
  mlir::Value x = xLValue->getPointer();

  // 'expr' in 'x binop= expr' is evaluated once, outside the atomic region.
  RValue exprRValue = cgf.emitAnyExpr(s.getExpr());

  const LangOptions &langOpts = cgf.getContext().getLangOpts();
  mlir::omp::AtomicControlAttr atomicControl =
      mlir::omp::AtomicControlAttr::get(
          &cgf.getMLIRContext(), langOpts.AtomicIgnoreDenormalMode,
          langOpts.AtomicFineGrainedMemory, langOpts.AtomicRemoteMemory);

  auto atomicOp = mlir::omp::AtomicUpdateOp::create(
      builder, begin, x, atomicControl, hintAttr,
      mlir::omp::ClauseMemoryOrderKindAttr{});

  mlir::Block &block = atomicOp.getRegion().emplaceBlock();
  mlir::Value oldValue =
      block.addArgument(cgf.convertType(xExpr->getType()), begin);
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(&block);

  // The update expression is 'OVE(x) binop OVE(expr)' or the reverse.
  const auto *updateExpr = s.getUpdateExpr();
  const auto *binOp = cast<BinaryOperator>(updateExpr->IgnoreImpCasts());
  const auto *lhs = cast<OpaqueValueExpr>(binOp->getLHS()->IgnoreImpCasts());
  const auto *rhs = cast<OpaqueValueExpr>(binOp->getRHS()->IgnoreImpCasts());
  const OpaqueValueExpr *xOVE;
  const OpaqueValueExpr *exprOVE;
  if (s.isXLHSInRHSPart()) {
    xOVE = lhs;
    exprOVE = rhs;
  } else {
    xOVE = rhs;
    exprOVE = lhs;
  }

  CIRGenFunction::OpaqueValueMapping mapExpr(cgf, exprOVE, exprRValue);
  CIRGenFunction::OpaqueValueMapping mapX(cgf, xOVE, RValue::get(oldValue));
  RValue newValue = cgf.emitAnyExpr(updateExpr);
  mlir::omp::YieldOp::create(builder, end, newValue.getValue());
  return mlir::success();
}

mlir::LogicalResult
CIRGenFunction::emitOMPAtomicDirective(const OMPAtomicDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator item = queue.begin();

  if (mlir::failed(checkSynthesizedClauses(*this, s, item)))
    return mlir::failure();

  OpenMPClauseEmitter ce(*this, getCIRGenModule(), builder, begin,
                         item->clauses);
  // Read and write are handled by separate emitters below, so their clauses
  // are listed as supported here.
  if (mlir::failed(ce.emitNYI</*supported=*/OMPUpdateClause, OMPReadClause,
                              OMPWriteClause, OMPHintClause>(
          /*nyi=*/OpenMPNYIClauseList<
              OMPCaptureClause, OMPCompareClause, OMPSeqCstClause,
              OMPAcqRelClause, OMPAcquireClause, OMPReleaseClause,
              OMPRelaxedClause, OMPWeakClause, OMPFailClause>{},
          llvm::omp::Directive::OMPD_atomic)))
    return mlir::failure();

  mlir::IntegerAttr hintAttr;
  if (mlir::failed(emitHintClause(*this, s, "atomic", hintAttr)))
    return mlir::failure();

  if (s.hasClausesOfKind<OMPReadClause>())
    return emitAtomicRead(*this, s, begin, hintAttr);
  if (s.hasClausesOfKind<OMPWriteClause>())
    return emitAtomicWrite(*this, s, begin, hintAttr);
  return emitAtomicUpdate(*this, s, begin, end, hintAttr);
}

/// Check for unsupported implicit captures in a target region.
static mlir::LogicalResult
emitOMPTargetImplicitCaptures(CIRGenFunction &cgf,
                              const OMPExecutableDirective &s,
                              llvm::ArrayRef<const VarDecl *> mapSyms) {
  const CapturedStmt *cs = s.getCapturedStmt(llvm::omp::OMPD_target);
  mlir::LogicalResult res = mlir::success();
  for (const auto &capture : cs->captures()) {
    if (capture.capturesThis()) {
      cgf.getCIRGenModule().errorNYI(s.getBeginLoc(),
                                     "OpenMP target capture of 'this' pointer");
      res = mlir::failure();
      continue;
    }
    if (capture.capturesVariableByCopy()) {
      cgf.getCIRGenModule().errorNYI(s.getBeginLoc(),
                                     "OpenMP target capture by copy");
      res = mlir::failure();
      continue;
    }
    if (capture.capturesVariableArrayType()) {
      cgf.getCIRGenModule().errorNYI(
          s.getBeginLoc(),
          "OpenMP target capture of variable-length array type");
      res = mlir::failure();
      continue;
    }
    if (capture.capturesVariable()) {
      const VarDecl *vd = capture.getCapturedVar();
      if (llvm::is_contained(mapSyms, vd))
        continue;

      cgf.getCIRGenModule().errorNYI(s.getBeginLoc(),
                                     "OpenMP target implicit by-ref capture");
      res = mlir::failure();
    }
  }
  return res;
}

static mlir::LogicalResult
emitTargetClauses(CIRGenFunction &cgf, CIRGenModule &cgm,
                  CIRGenBuilderTy &builder, mlir::Location loc,
                  llvm::ArrayRef<const OMPClause *> clauses,
                  mlir::omp::TargetExtOperands &clauseOps,
                  llvm::SmallVectorImpl<const VarDecl *> &mapSyms) {
  OpenMPClauseEmitter ce(cgf, cgm, builder, loc, clauses);
  ce.emitMap(clauseOps, &mapSyms);
  return ce.emitNYI</*supported=*/OMPMapClause>(
      /*nyi=*/OpenMPNYIClauseList<
          OMPAllocateClause, OMPDefaultClause, OMPDefaultmapClause,
          OMPDependClause, OMPDeviceClause, OMPFirstprivateClause,
          OMPHasDeviceAddrClause, OMPIfClause, OMPInReductionClause,
          OMPIsDevicePtrClause, OMPNowaitClause, OMPPrivateClause,
          OMPThreadLimitClause, OMPUsesAllocatorsClause, OMPXBareClause>{},
      llvm::omp::Directive::OMPD_target);
}

template <typename DirectiveTy>
static mlir::LogicalResult
emitTargetOp(CIRGenFunction &cgf, const DirectiveTy &s,
             const omp::ConstructQueue &queue,
             omp::ConstructQueue::const_iterator item, mlir::Location begin,
             mlir::Location end, mlir::omp::TargetExtOperands &clauseOps,
             llvm::ArrayRef<const VarDecl *> mapSyms,
             llvm::function_ref<mlir::LogicalResult()> emitBody) {
  CIRGenBuilderTy &builder = cgf.getBuilder();

  if (mlir::failed(emitOMPTargetImplicitCaptures(cgf, s, mapSyms)))
    return mlir::failure();

  const auto &execDir = static_cast<const OMPExecutableDirective &>(s);
  bool isSPMD = isTargetSPMD(execDir);
  bool isTeamsDistribute = isTargetTeamsDistribute(execDir);

  const OMPLoopDirective *loopDir = nullptr;
  if (isSPMD || isTeamsDistribute) {
    loopDir = dyn_cast<OMPLoopDirective>(&execDir);
    if (!loopDir)
      loopDir = findNestedOMPLoopDirective(execDir);
    if (loopDir && !getSupportedLoopForStmt(cgf, *loopDir))
      return mlir::failure();
    if (loopDir && !canHostEvalTripCount(cgf, *loopDir)) {
      // A generic kernel lets the loop compute its own trip count, except for
      // a `distribute` loop, whose trip count is always host-evaluated.
      if (isOpenMPDistributeDirective(loopDir->getDirectiveKind())) {
        cgf.getCIRGenModule().errorNYI(
            loopDir->getSourceRange(),
            "OpenMP target distribute loop bounds with side effects");
        return mlir::failure();
      }
      isSPMD = false;
    }
  }
  bool needsHostEvalTripCount = isSPMD || isTeamsDistribute;

  std::optional<CIRGenFunction::OMPHostEvalBounds> hostEval;
  if (needsHostEvalTripCount &&
      !cgf.getCIRGenModule().getLangOpts().OpenMPIsTargetDevice) {
    if (!loopDir || !(hostEval = emitHostEvalLoopBounds(cgf, *loopDir))) {
      cgf.getCIRGenModule().errorNYI(
          s.getSourceRange(), "OpenMP target host-evaluated loop bounds");
      return mlir::failure();
    }
    clauseOps.hostEvalVars.push_back(hostEval->zero);
    clauseOps.hostEvalVars.push_back(hostEval->tripCount);
    clauseOps.hostEvalVars.push_back(hostEval->one);
  }

  clauseOps.kernelType = mlir::omp::TargetExecModeAttr::get(
      &cgf.getMLIRContext(), isSPMD ? mlir::omp::TargetExecMode::spmd
                                    : mlir::omp::TargetExecMode::generic);

  auto targetOp = mlir::omp::TargetOp::create(builder, begin, clauseOps);
  if (!omp::isLastItemInQueue(item, queue) || hasCombinableNestedLeaf(execDir))
    targetOp.setCombined(true);

  // Block arguments must be added in the order BlockArgOpenMPOpInterface
  // expects: host_eval arguments precede map arguments.
  mlir::Block &block = targetOp.getRegion().emplaceBlock();
  for (mlir::Value hostEvalVar : clauseOps.hostEvalVars)
    block.addArgument(hostEvalVar.getType(), begin);
  for (mlir::Value mapVar : clauseOps.mapVars)
    block.addArgument(mapVar.getType(), begin);

  auto argIface = mlir::cast<mlir::omp::BlockArgOpenMPOpInterface>(*targetOp);
  llvm::MutableArrayRef<mlir::BlockArgument> mapBlockArgs =
      argIface.getMapBlockArgs();
  llvm::SmallVector<std::pair<const VarDecl *, Address>> savedAddrs;
  for (auto [idx, vd] : llvm::enumerate(mapSyms)) {
    Address origAddr = cgf.getAddrOfLocalVar(vd);
    savedAddrs.push_back({vd, origAddr});
    cgf.replaceAddrOfLocalVar(
        vd, Address(mapBlockArgs[idx], origAddr.getAlignment()));
  }

  // Forward the host_eval block arguments to the nested loop's emission.
  std::optional<CIRGenFunction::OMPHostEvalBounds> newHostEvalBounds;
  if (hostEval) {
    llvm::MutableArrayRef<mlir::BlockArgument> hostEvalBlockArgs =
        argIface.getHostEvalBlockArgs();
    newHostEvalBounds = CIRGenFunction::OMPHostEvalBounds{
        hostEvalBlockArgs[0], hostEvalBlockArgs[1], hostEvalBlockArgs[2],
        /*applied=*/false};
  }
  CIRGenFunction::OMPHostEvalBoundsRAII hostEvalGuard(
      cgf, std::move(newHostEvalBounds));

  mlir::LogicalResult res = emitOMPRegionBody<mlir::omp::TerminatorOp>(
      cgf, block, begin, end, emitBody);

  for (auto &[vd, addr] : savedAddrs)
    cgf.replaceAddrOfLocalVar(vd, addr);

  return res;
}

/// Checks, emits clauses for, and emits an omp.target for the `target`
/// directive at \p targetItem, deferring to \p emitBody for the region's
/// contents.
template <typename DirectiveTy>
static mlir::LogicalResult emitTarget(
    CIRGenFunction &cgf, const DirectiveTy &s, const omp::ConstructQueue &queue,
    omp::ConstructQueue::const_iterator targetItem, mlir::Location begin,
    mlir::Location end, llvm::function_ref<mlir::LogicalResult()> emitBody) {
  if (mlir::failed(checkSynthesizedClauses(cgf, s, targetItem)))
    return mlir::failure();

  mlir::omp::TargetExtOperands targetOps;
  llvm::SmallVector<const VarDecl *> mapSyms;
  if (mlir::failed(emitTargetClauses(cgf, cgf.getCIRGenModule(),
                                     cgf.getBuilder(), begin,
                                     targetItem->clauses, targetOps, mapSyms)))
    return mlir::failure();

  return emitTargetOp(cgf, s, queue, targetItem, begin, end, targetOps, mapSyms,
                      emitBody);
}

mlir::LogicalResult
CIRGenFunction::emitOMPTargetDirective(const OMPTargetDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator item = queue.begin();

  return emitTarget(
      *this, s, queue, item, begin, end, [&]() -> mlir::LogicalResult {
        const CapturedStmt *cs = s.getCapturedStmt(llvm::omp::OMPD_target);
        return emitStmt(cs->getCapturedStmt(),
                        /*useCurrentScope=*/true);
      });
}
mlir::LogicalResult
CIRGenFunction::emitOMPTeamsDirective(const OMPTeamsDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator item = queue.begin();

  return emitTeams(
      *this, s, queue, item, begin, end, [&]() -> mlir::LogicalResult {
        const CapturedStmt *cs = s.getCapturedStmt(llvm::omp::OMPD_teams);
        return emitStmt(cs->getCapturedStmt(),
                        /*useCurrentScope=*/true);
      });
}
mlir::LogicalResult CIRGenFunction::emitOMPCancellationPointDirective(
    const OMPCancellationPointDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPCancellationPointDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPCancelDirective(const OMPCancelDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPCancelDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPTargetDataDirective(const OMPTargetDataDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTargetDataDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetEnterDataDirective(
    const OMPTargetEnterDataDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTargetEnterDataDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetExitDataDirective(
    const OMPTargetExitDataDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTargetExitDataDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetParallelDirective(
    const OMPTargetParallelDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator targetItem = queue.begin();
  assert(targetItem->id == llvm::omp::OMPD_target &&
         "expected 'target' to be the outermost directive");

  return emitTarget(
      *this, s, queue, targetItem, begin, end, [&]() -> mlir::LogicalResult {
        omp::ConstructQueue::const_iterator parallelItem =
            std::next(targetItem);
        assert(parallelItem != queue.end() &&
               parallelItem->id == llvm::omp::OMPD_parallel &&
               "expected a 'parallel' directive nested in 'target'");

        return emitParallel(*this, s, queue, parallelItem, begin, end,
                            [&]() -> mlir::LogicalResult {
                              const CapturedStmt *cs =
                                  s.getCapturedStmt(llvm::omp::OMPD_parallel);
                              return emitStmt(cs->getCapturedStmt(),
                                              /*useCurrentScope=*/true);
                            });
      });
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetParallelForDirective(
    const OMPTargetParallelForDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator targetItem = queue.begin();
  assert(targetItem->id == llvm::omp::OMPD_target &&
         "expected 'target' to be the outermost directive");

  return emitTarget(
      *this, s, queue, targetItem, begin, end, [&]() -> mlir::LogicalResult {
        omp::ConstructQueue::const_iterator parallelItem =
            std::next(targetItem);
        assert(parallelItem != queue.end() &&
               parallelItem->id == llvm::omp::OMPD_parallel &&
               "expected a 'parallel' directive nested in 'target'");

        return emitParallel(
            *this, s, queue, parallelItem, begin, end,
            [&]() -> mlir::LogicalResult {
              omp::ConstructQueue::const_iterator forItem =
                  std::next(parallelItem);
              assert(forItem != queue.end() &&
                     forItem->id == llvm::omp::OMPD_for &&
                     "expected a 'for' directive nested in 'parallel'");
              return emitOMPWorksharingLoop(*this, s, forItem);
            });
      });
}
mlir::LogicalResult
CIRGenFunction::emitOMPTaskLoopDirective(const OMPTaskLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPTaskLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTaskLoopSimdDirective(
    const OMPTaskLoopSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTaskLoopSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPMaskedTaskLoopDirective(
    const OMPMaskedTaskLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPMaskedTaskLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPMaskedTaskLoopSimdDirective(
    const OMPMaskedTaskLoopSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPMaskedTaskLoopSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPMasterTaskLoopDirective(
    const OMPMasterTaskLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPMasterTaskLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPMasterTaskLoopSimdDirective(
    const OMPMasterTaskLoopSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPMasterTaskLoopSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPParallelGenericLoopDirective(
    const OMPParallelGenericLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPParallelGenericLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPParallelMaskedDirective(
    const OMPParallelMaskedDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPParallelMaskedDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPParallelMaskedTaskLoopDirective(
    const OMPParallelMaskedTaskLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPParallelMaskedTaskLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPParallelMaskedTaskLoopSimdDirective(
    const OMPParallelMaskedTaskLoopSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPParallelMaskedTaskLoopSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPParallelMasterTaskLoopDirective(
    const OMPParallelMasterTaskLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPParallelMasterTaskLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPParallelMasterTaskLoopSimdDirective(
    const OMPParallelMasterTaskLoopSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPParallelMasterTaskLoopSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPDistributeDirective(const OMPDistributeDirective &s) {
  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  return emitOMPDistributeLoop(*this, s, queue.begin());
}
mlir::LogicalResult CIRGenFunction::emitOMPDistributeParallelForDirective(
    const OMPDistributeParallelForDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  // `distribute parallel for` is a composite construct: a composite
  // omp.parallel wrapping the composite omp.distribute + omp.wsloop stack.
  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  return emitOMPDistributeParallelFor(*this, s, queue, queue.begin(), begin,
                                      end);
}
mlir::LogicalResult CIRGenFunction::emitOMPDistributeParallelForSimdDirective(
    const OMPDistributeParallelForSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPDistributeParallelForSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPDistributeSimdDirective(
    const OMPDistributeSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPDistributeSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetParallelGenericLoopDirective(
    const OMPTargetParallelGenericLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTargetParallelGenericLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetGenericLoopDirective(
    const OMPTargetGenericLoopDirective &s) {
  cgm.errorNYI(s.getSourceRange(), "OpenMP OMPTargetGenericLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetParallelForSimdDirective(
    const OMPTargetParallelForSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTargetParallelForSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPTargetSimdDirective(const OMPTargetSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTargetSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetTeamsGenericLoopDirective(
    const OMPTargetTeamsGenericLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTargetTeamsGenericLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetUpdateDirective(
    const OMPTargetUpdateDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTargetUpdateDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTeamsDistributeDirective(
    const OMPTeamsDistributeDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator teamsItem = queue.begin();
  assert(teamsItem->id == llvm::omp::OMPD_teams &&
         "expected 'teams' to be the outermost directive");

  return emitTeams(*this, s, queue, teamsItem, begin, end,
                   [&]() -> mlir::LogicalResult {
                     omp::ConstructQueue::const_iterator distributeItem =
                         std::next(teamsItem);
                     assert(distributeItem != queue.end() &&
                            distributeItem->id == llvm::omp::OMPD_distribute &&
                            "expected a 'distribute' directive nested in "
                            "'teams'");
                     return emitOMPDistributeLoop(*this, s, distributeItem);
                   });
}
mlir::LogicalResult CIRGenFunction::emitOMPTeamsDistributeSimdDirective(
    const OMPTeamsDistributeSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTeamsDistributeSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPTeamsDistributeParallelForSimdDirective(
    const OMPTeamsDistributeParallelForSimdDirective &s) {
  getCIRGenModule().errorNYI(
      s.getSourceRange(), "OpenMP OMPTeamsDistributeParallelForSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTeamsDistributeParallelForDirective(
    const OMPTeamsDistributeParallelForDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  // `teams distribute parallel for` nests the composite `distribute parallel
  // for` stack inside an omp.teams.
  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator teamsItem = queue.begin();
  assert(teamsItem->id == llvm::omp::OMPD_teams &&
         "expected 'teams' to be the outermost directive");

  return emitTeams(*this, s, queue, teamsItem, begin, end,
                   [&]() -> mlir::LogicalResult {
                     omp::ConstructQueue::const_iterator distributeItem =
                         std::next(teamsItem);
                     return emitOMPDistributeParallelFor(
                         *this, s, queue, distributeItem, begin, end);
                   });
}
mlir::LogicalResult CIRGenFunction::emitOMPTeamsGenericLoopDirective(
    const OMPTeamsGenericLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTeamsGenericLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPTargetTeamsDirective(const OMPTargetTeamsDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator targetItem = queue.begin();
  assert(targetItem->id == llvm::omp::OMPD_target &&
         "expected 'target' to be the outermost directive");

  return emitTarget(
      *this, s, queue, targetItem, begin, end, [&]() -> mlir::LogicalResult {
        omp::ConstructQueue::const_iterator teamsItem = std::next(targetItem);
        assert(teamsItem != queue.end() &&
               teamsItem->id == llvm::omp::OMPD_teams &&
               "expected a 'teams' directive nested in 'target'");

        return emitTeams(*this, s, queue, teamsItem, begin, end,
                         [&]() -> mlir::LogicalResult {
                           const CapturedStmt *cs =
                               s.getCapturedStmt(llvm::omp::OMPD_teams);
                           return emitStmt(cs->getCapturedStmt(),
                                           /*useCurrentScope=*/true);
                         });
      });
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetTeamsDistributeDirective(
    const OMPTargetTeamsDistributeDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator targetItem = queue.begin();
  assert(targetItem->id == llvm::omp::OMPD_target &&
         "expected 'target' to be the outermost directive");

  return emitTarget(
      *this, s, queue, targetItem, begin, end, [&]() -> mlir::LogicalResult {
        omp::ConstructQueue::const_iterator teamsItem = std::next(targetItem);
        assert(teamsItem != queue.end() &&
               teamsItem->id == llvm::omp::OMPD_teams &&
               "expected a 'teams' directive nested in 'target'");

        return emitTeams(
            *this, s, queue, teamsItem, begin, end,
            [&]() -> mlir::LogicalResult {
              omp::ConstructQueue::const_iterator distributeItem =
                  std::next(teamsItem);
              assert(distributeItem != queue.end() &&
                     distributeItem->id == llvm::omp::OMPD_distribute &&
                     "expected a 'distribute' directive nested in 'teams'");
              return emitOMPDistributeLoop(*this, s, distributeItem);
            });
      });
}
mlir::LogicalResult
CIRGenFunction::emitOMPTargetTeamsDistributeParallelForDirective(
    const OMPTargetTeamsDistributeParallelForDirective &s) {
  mlir::Location begin = getLoc(s.getBeginLoc());
  mlir::Location end = getLoc(s.getEndLoc());

  // `target teams distribute parallel for` nests the composite `distribute
  // parallel for` stack inside omp.teams inside an (SPMD) omp.target.
  omp::ConstructQueue queue =
      omp::buildConstructQueue(getContext().getLangOpts().OpenMP, s);
  omp::ConstructQueue::const_iterator targetItem = queue.begin();
  assert(targetItem->id == llvm::omp::OMPD_target &&
         "expected 'target' to be the outermost directive");

  return emitTarget(
      *this, s, queue, targetItem, begin, end, [&]() -> mlir::LogicalResult {
        omp::ConstructQueue::const_iterator teamsItem = std::next(targetItem);
        assert(teamsItem != queue.end() &&
               teamsItem->id == llvm::omp::OMPD_teams &&
               "expected a 'teams' directive nested in 'target'");

        return emitTeams(*this, s, queue, teamsItem, begin, end,
                         [&]() -> mlir::LogicalResult {
                           omp::ConstructQueue::const_iterator distributeItem =
                               std::next(teamsItem);
                           return emitOMPDistributeParallelFor(
                               *this, s, queue, distributeItem, begin, end);
                         });
      });
}
mlir::LogicalResult
CIRGenFunction::emitOMPTargetTeamsDistributeParallelForSimdDirective(
    const OMPTargetTeamsDistributeParallelForSimdDirective &s) {
  getCIRGenModule().errorNYI(
      s.getSourceRange(),
      "OpenMP OMPTargetTeamsDistributeParallelForSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult CIRGenFunction::emitOMPTargetTeamsDistributeSimdDirective(
    const OMPTargetTeamsDistributeSimdDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPTargetTeamsDistributeSimdDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPInteropDirective(const OMPInteropDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPInteropDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPDispatchDirective(const OMPDispatchDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPDispatchDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPGenericLoopDirective(const OMPGenericLoopDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPGenericLoopDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPReverseDirective(const OMPReverseDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPReverseDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPSplitDirective(const OMPSplitDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPSplitDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPInterchangeDirective(const OMPInterchangeDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(),
                             "OpenMP OMPInterchangeDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPFlattenDirective(const OMPFlattenDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPFlattenDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPAssumeDirective(const OMPAssumeDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPAssumeDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPMaskedDirective(const OMPMaskedDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPMaskedDirective");
  return mlir::failure();
}
mlir::LogicalResult
CIRGenFunction::emitOMPStripeDirective(const OMPStripeDirective &s) {
  getCIRGenModule().errorNYI(s.getSourceRange(), "OpenMP OMPStripeDirective");
  return mlir::failure();
}
