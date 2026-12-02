//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// OpenMP clause emitter implementation.
//
//===----------------------------------------------------------------------===//

#include "CIRGenOpenMPClause.h"
#include "CIRGenFunction.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "clang/Basic/OpenMPKinds.h"

using namespace clang;
using namespace clang::CIRGen;

static mlir::omp::ClauseMapFlags
mapClauseKindToFlags(OpenMPMapClauseKind kind) {
  switch (kind) {
  case OMPC_MAP_to:
    return mlir::omp::ClauseMapFlags::to;
  case OMPC_MAP_from:
    return mlir::omp::ClauseMapFlags::from;
  case OMPC_MAP_tofrom:
    return mlir::omp::ClauseMapFlags::to | mlir::omp::ClauseMapFlags::from;
  case OMPC_MAP_alloc:
  case OMPC_MAP_release:
    return mlir::omp::ClauseMapFlags::storage;
  case OMPC_MAP_delete:
    return mlir::omp::ClauseMapFlags::del;
  default:
    return mlir::omp::ClauseMapFlags::none;
  }
}

static mlir::Value emitMapInfoForVar(CIRGenFunction &cgf,
                                     mlir::OpBuilder &builder,
                                     mlir::Location loc, const VarDecl *vd,
                                     mlir::omp::ClauseMapFlags mapFlags) {
  Address addr = cgf.getAddrOfLocalVar(vd);
  mlir::Value varPtr = addr.getPointer();
  auto varPtrType = mlir::cast<cir::PointerType>(varPtr.getType());
  mlir::Type elementType = varPtrType.getPointee();

  // Cast to generic pointer if needed.
  if (varPtrType.getAddrSpace()) {
    auto genericPtrType =
        cir::PointerType::get(builder.getContext(), elementType);
    varPtr = cir::CastOp::create(builder, loc, genericPtrType,
                                 cir::CastKind::address_space, varPtr);
    varPtrType = genericPtrType;
  }

  return mlir::omp::MapInfoOp::create(
      builder, loc,
      /*omp_ptr=*/varPtrType,
      /*var_ptr=*/varPtr,
      /*var_ptr_type=*/mlir::TypeAttr::get(elementType),
      /*map_type=*/builder.getAttr<mlir::omp::ClauseMapFlagsAttr>(mapFlags),
      /*map_capture_type=*/
      builder.getAttr<mlir::omp::VariableCaptureKindAttr>(
          mlir::omp::VariableCaptureKind::ByRef),
      /*var_ptr_ptr=*/mlir::Value{},
      /*var_ptr_ptr_type=*/mlir::TypeAttr{},
      /*members=*/mlir::ValueRange{},
      /*members_index=*/mlir::ArrayAttr{},
      /*bounds=*/mlir::ValueRange{},
      /*mapper_id=*/mlir::FlatSymbolRefAttr{},
      /*name=*/builder.getStringAttr(vd->getName()),
      /*partial_map=*/builder.getBoolAttr(false));
}

bool OpenMPClauseEmitter::emitProcBind(
    mlir::omp::ProcBindClauseOps &result) const {
  for (const OMPClause *clause : clauses) {
    const auto *pbc = dyn_cast<OMPProcBindClause>(clause);
    if (!pbc)
      continue;

    llvm::omp::ProcBindKind kind = pbc->getProcBindKind();
    assert(kind != llvm::omp::ProcBindKind::OMP_PROC_BIND_unknown &&
           "unknown proc-bind kind");
    // The 'default' kind has no dialect counterpart; leave the attribute unset.
    if (kind != llvm::omp::ProcBindKind::OMP_PROC_BIND_default)
      result.procBindKind = mlir::omp::ClauseProcBindKindAttr::get(
          builder.getContext(), mlir::omp::convertProcBindKind(kind));
    return true;
  }
  return false;
}

bool OpenMPClauseEmitter::emitNumThreads(
    mlir::omp::NumThreadsClauseOps &result) const {
  for (const OMPClause *clause : clauses) {
    const auto *ntc = dyn_cast<OMPNumThreadsClause>(clause);
    if (!ntc)
      continue;

    for (const Expr *expr : ntc->getNumThreads()) {
      mlir::Value numThreadsValue = cgf.emitScalarExpr(expr);
      auto intType = builder.getIntegerType(32);
      numThreadsValue = builder.createBuiltinIntCast(numThreadsValue, intType);
      result.numThreadsVars.push_back(numThreadsValue);
    }

    return true;
  }
  return false;
}

bool OpenMPClauseEmitter::emitNowait(mlir::omp::NowaitClauseOps &result) const {
  bool hasNoWaitClause = llvm::any_of(clauses, llvm::IsaPred<OMPNowaitClause>);
  if (hasNoWaitClause)
    result.nowait = builder.getUnitAttr();
  return hasNoWaitClause;
}

static mlir::omp::ClauseScheduleKind
convertScheduleKind(OpenMPScheduleClauseKind kind) {
  switch (kind) {
  case OMPC_SCHEDULE_static:
    return mlir::omp::ClauseScheduleKind::Static;
  case OMPC_SCHEDULE_dynamic:
    return mlir::omp::ClauseScheduleKind::Dynamic;
  case OMPC_SCHEDULE_guided:
    return mlir::omp::ClauseScheduleKind::Guided;
  case OMPC_SCHEDULE_auto:
    return mlir::omp::ClauseScheduleKind::Auto;
  case OMPC_SCHEDULE_runtime:
    return mlir::omp::ClauseScheduleKind::Runtime;
  case OMPC_SCHEDULE_unknown:
    break;
  }
  llvm_unreachable("unexpected schedule kind");
}

bool OpenMPClauseEmitter::emitSchedule(mlir::omp::ScheduleClauseOps &result,
                                       QualType ivType) const {
  for (const OMPClause *clause : clauses) {
    const auto *sc = dyn_cast<OMPScheduleClause>(clause);
    if (!sc)
      continue;

    mlir::MLIRContext *ctx = builder.getContext();
    result.scheduleKind = mlir::omp::ClauseScheduleKindAttr::get(
        ctx, convertScheduleKind(sc->getScheduleKind()));

    mlir::omp::ScheduleModifier ordering = mlir::omp::ScheduleModifier::none;
    for (OpenMPScheduleClauseModifier mod :
         {sc->getFirstScheduleModifier(), sc->getSecondScheduleModifier()}) {
      switch (mod) {
      case OMPC_SCHEDULE_MODIFIER_monotonic:
        ordering = mlir::omp::ScheduleModifier::monotonic;
        break;
      case OMPC_SCHEDULE_MODIFIER_nonmonotonic:
        ordering = mlir::omp::ScheduleModifier::nonmonotonic;
        break;
      case OMPC_SCHEDULE_MODIFIER_simd:
        result.scheduleSimd = builder.getUnitAttr();
        break;
      case OMPC_SCHEDULE_MODIFIER_unknown:
      case OMPC_SCHEDULE_MODIFIER_last:
        break;
      }
    }

    // Lowering defaults non-static schedules to nonmonotonic, which only
    // OpenMP 5.0 and later specify.
    if (ordering == mlir::omp::ScheduleModifier::none &&
        cgm.getLangOpts().OpenMP < 50 &&
        sc->getScheduleKind() != OMPC_SCHEDULE_static)
      ordering = mlir::omp::ScheduleModifier::monotonic;
    if (ordering != mlir::omp::ScheduleModifier::none)
      result.scheduleMod = mlir::omp::ScheduleModifierAttr::get(ctx, ordering);

    if (const Expr *chunk = sc->getChunkSize()) {
      // On a combined construct a non-constant chunk is captured into a
      // helper variable.
      if (const auto *preInit = cast_or_null<DeclStmt>(sc->getPreInitStmt()))
        for (const Decl *d : preInit->decls())
          cgf.emitOMPNoLifetimeVarDecl(*cast<VarDecl>(d));
      mlir::Value chunkValue =
          cgf.emitScalarConversion(cgf.emitScalarExpr(chunk), chunk->getType(),
                                   ivType, chunk->getExprLoc());
      result.scheduleChunk = builder.createBuiltinIntCast(
          cgf.getLoc(chunk->getExprLoc()), chunkValue);
    }
    return true;
  }
  return false;
}

bool OpenMPClauseEmitter::emitIf(mlir::omp::IfClauseOps &result,
                                 llvm::omp::Directive directiveName) const {
  for (const OMPClause *clause : clauses) {
    const auto *ic = dyn_cast<OMPIfClause>(clause);
    if (!ic)
      continue;

    if (!(ic->getNameModifier() == llvm::omp::Directive::OMPD_unknown) &&
        ic->getNameModifier() != directiveName)
      continue;

    Expr *ifCondition = ic->getCondition();
    mlir::Value ifBoolValue = cgf.evaluateExprAsBool(ifCondition); // !cir.bool

    mlir::Type uIntType = builder.getUIntNTy(1);
    mlir::Value ifUIntValue =
        builder.createBoolToInt(ifBoolValue, uIntType); // u1

    mlir::Type intType = builder.getI1Type();
    mlir::Value ifExpr =
        builder.createBuiltinIntCast(ifUIntValue, intType); // i1

    result.ifExpr = ifExpr;
    return true;
  }
  return false;
}

bool OpenMPClauseEmitter::emitMap(
    mlir::omp::MapClauseOps &result,
    llvm::SmallVectorImpl<const VarDecl *> *mapSyms) const {
  bool found = false;
  for (const OMPClause *clause : clauses) {
    const auto *mc = dyn_cast<OMPMapClause>(clause);
    if (!mc)
      continue;

    found = true;

    for (OpenMPMapModifierKind mod : mc->getMapTypeModifiers()) {
      if (mod != OMPC_MAP_MODIFIER_unknown)
        cgm.errorNYI(mc->getBeginLoc(),
                     std::string("OpenMP map modifier '") +
                         getOpenMPSimpleClauseTypeName(
                             llvm::omp::Clause::OMPC_map, mod) +
                         "'");
    }

    if (mc->isImplicit()) {
      cgm.errorNYI(mc->getBeginLoc(), "OpenMP implicit map clause");
      continue;
    }

    mlir::omp::ClauseMapFlags mapFlags = mapClauseKindToFlags(mc->getMapType());

    for (const Expr *varExpr : mc->varlist()) {
      const auto *refExpr = dyn_cast<DeclRefExpr>(varExpr->IgnoreImplicit());
      if (!refExpr) {
        cgm.errorNYI(varExpr->getExprLoc(),
                     "OpenMP map clause with non-DeclRefExpr variable");
        continue;
      }

      const auto *vd = dyn_cast<VarDecl>(refExpr->getDecl());
      if (!vd) {
        cgm.errorNYI(varExpr->getExprLoc(),
                     "OpenMP map clause with non-VarDecl variable");
        continue;
      }

      result.mapVars.push_back(
          emitMapInfoForVar(cgf, builder, loc, vd, mapFlags));
      if (mapSyms)
        mapSyms->push_back(vd);
    }
  }
  return found;
}
