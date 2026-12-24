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
#include "clang/Basic/OperatorKinds.h"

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

/// Return the omp.declare_reduction name fragment for the built-in reduction
/// identifier of \p rc, or an empty string if the identifier is not one of
/// the OpenMP built-in reduction identifiers.
static llvm::StringRef getBuiltinReductionName(const OMPReductionClause *rc) {
  DeclarationName dn = rc->getNameInfo().getName();
  switch (dn.getCXXOverloadedOperator()) {
  case OO_Plus:
  case OO_Minus:
    // Sema implements OpenMP's `-` reduction identifier with `+`.
    return "add";
  case OO_Star:
    return "mul";
  case OO_Amp:
    return "and";
  case OO_Pipe:
    return "or";
  case OO_Caret:
    return "xor";
  case OO_AmpAmp:
    return "land";
  case OO_PipePipe:
    return "lor";
  default:
    break;
  }
  if (const IdentifierInfo *ii = dn.getAsIdentifierInfo())
    if (ii->isStr("min") || ii->isStr("max"))
      return ii->getName();
  return {};
}

/// Return true if \p reductionOp is Sema's call to an
/// `omp declare reduction` combiner.
static bool isUserDefinedReductionOp(const Expr *reductionOp) {
  const auto *ce = dyn_cast<CallExpr>(reductionOp->IgnoreImpCasts());
  return ce && isa<OpaqueValueExpr>(ce->getCallee()->IgnoreImpCasts());
}

/// Build the omp.declare_reduction symbol name for the built-in reduction
/// \p opName on the CIR type \p elemTy (e.g.
/// ".omp.reduction.add.byref.int<s, 32>"). The printed type keeps distinct
/// types of the same width apart (e.g. `_Float16` and `__bf16`), and the
/// leading '.' keeps the name out of the source-level identifier namespace.
/// A private copy aligned beyond its type's natural alignment gets an
/// ".align<N>" suffix, since the alloc region bakes in the alignment.
static std::string reductionName(llvm::StringRef opName, mlir::Type elemTy,
                                 CharUnits align, CharUnits naturalAlign) {
  std::string typeName;
  llvm::raw_string_ostream os(typeName);
  elemTy.print(os);
  llvm::StringRef typeRef(typeName);
  typeRef.consume_front("!cir.");
  std::string result = (".omp.reduction." + opName + ".byref." + typeRef).str();
  if (align != naturalAlign)
    result += ".align" + std::to_string(align.getQuantity());
  return result;
}

/// Return the by-reference omp.declare_reduction op named \p name for a
/// reduction item of scalar CIR type \p elemTy, creating it at module scope on
/// first use. The regions replay the expressions Sema built for the item:
/// the init region emits the initializer of the private copy \p privateVD
/// into the allocated storage, and the combiner region emits \p reductionOp
/// (`lhs = lhs op rhs`) with \p lhsVD and \p rhsVD bound to its two pointer
/// arguments.
static mlir::omp::DeclareReductionOp getOrCreateReduction(
    CIRGenFunction &cgf, CIRGenBuilderTy &builder, mlir::Location loc,
    llvm::StringRef name, mlir::Type elemTy, const VarDecl *privateVD,
    const VarDecl *lhsVD, const VarDecl *rhsVD, const Expr *reductionOp) {
  CIRGenModule &cgm = cgf.cgm;
  if (mlir::Operation *existing = cgm.getGlobalValue(name))
    return mlir::cast<mlir::omp::DeclareReductionOp>(existing);

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(&cgm.getModule().getBodyRegion().back());

  cir::PointerType ptrTy = builder.getPointerTo(elemTy);
  auto decl = mlir::omp::DeclareReductionOp::create(
      builder, loc, name, /*sym_visibility=*/mlir::StringAttr{}, ptrTy,
      mlir::TypeAttr::get(elemTy));
  cgm.insertGlobalSymbol(decl);
  CharUnits align = cgf.getContext().getDeclAlign(privateVD);

  // alloc { %priv = cir.alloca elemTy; omp.yield(%priv) }
  builder.createBlock(&decl.getAllocRegion(), decl.getAllocRegion().end());
  mlir::Value priv = cgf.emitAlloca(privateVD->getName(), elemTy, loc, align,
                                    builder.saveInsertionPoint());
  if (priv.getType() != ptrTy)
    priv = cgf.performAddrSpaceCast(priv, ptrTy);
  mlir::omp::YieldOp::create(builder, loc, priv);

  // init { ^bb0(%mold: ptr, %priv: ptr): <init of %priv>; omp.yield(%priv) }
  mlir::Block *initBlock = builder.createBlock(
      &decl.getInitializerRegion(), decl.getInitializerRegion().end(),
      {ptrTy, ptrTy}, {loc, loc});
  {
    CIRGenFunction::LexicalScope ls(cgf, loc, initBlock);
    mlir::Value privArg = initBlock->getArgument(1);
    CIRGenFunction::AutoVarEmission emission(*privateVD);
    emission.emittedAsOffload = true;
    emission.setAllocatedAddress(Address{privArg, elemTy, align});
    cgf.emitAutoVarInit(emission);
    ls.forceCleanup();
    mlir::omp::YieldOp::create(builder, loc, privArg);
  }

  // combiner { ^bb0(%lhs: ptr, %rhs: ptr): <reductionOp>; omp.yield(%lhs) }
  mlir::Block *combBlock = builder.createBlock(&decl.getReductionRegion(),
                                               decl.getReductionRegion().end(),
                                               {ptrTy, ptrTy}, {loc, loc});
  {
    CIRGenFunction::LexicalScope ls(cgf, loc, combBlock);
    mlir::Value lhsArg = combBlock->getArgument(0);
    mlir::Value rhsArg = combBlock->getArgument(1);
    CIRGenFunction::DeclMapRevertingRAII lhsRAII{cgf, lhsVD};
    cgf.setAddrOfLocalVar(lhsVD, Address{lhsArg, elemTy, align});
    CIRGenFunction::DeclMapRevertingRAII rhsRAII{cgf, rhsVD};
    cgf.setAddrOfLocalVar(rhsVD, Address{rhsArg, elemTy, align});
    cgf.emitIgnoredExpr(reductionOp);
    ls.forceCleanup();
    mlir::omp::YieldOp::create(builder, loc, lhsArg);
  }

  return decl;
}

mlir::LogicalResult OpenMPClauseEmitter::emitReduction(
    mlir::omp::ReductionClauseOps &result,
    llvm::SmallVectorImpl<const VarDecl *> &reductionDecls) const {
  mlir::LogicalResult status = mlir::success();
  for (const OMPClause *clause : clauses) {
    const auto *rc = dyn_cast<OMPReductionClause>(clause);
    if (!rc)
      continue;

    // Only built-in reduction identifiers are supported for now.
    llvm::StringRef opName = getBuiltinReductionName(rc);
    if (opName.empty()) {
      cgm.errorNYI(rc->getBeginLoc(),
                   "OpenMP user-defined reduction identifier");
      status = mlir::failure();
      continue;
    }
    if (rc->getModifier() != OMPC_REDUCTION_unknown) {
      cgm.errorNYI(rc->getBeginLoc(), "OpenMP reduction modifier");
      status = mlir::failure();
      continue;
    }

    for (auto [varExpr, privateExpr, lhsExpr, rhsExpr, reductionOp] :
         llvm::zip_equal(rc->varlist(), rc->privates(), rc->lhs_exprs(),
                         rc->rhs_exprs(), rc->reduction_ops())) {
      const auto *refExpr =
          dyn_cast<DeclRefExpr>(varExpr->IgnoreParenImpCasts());
      const auto *vd =
          refExpr ? dyn_cast<VarDecl>(refExpr->getDecl()) : nullptr;
      if (!vd) {
        cgm.errorNYI(varExpr->getExprLoc(), "OpenMP reduction on non-variable");
        status = mlir::failure();
        continue;
      }

      QualType varType = vd->getType().getCanonicalType();
      if (!varType->isScalarType() || varType->isPointerType() ||
          varType->isAnyComplexType()) {
        cgm.errorNYI(varExpr->getExprLoc(),
                     "OpenMP reduction on non-scalar variable");
        status = mlir::failure();
        continue;
      }

      // Globals and statics aren't captured locals, so there's no local
      // address to remap.
      if (!vd->hasLocalStorage()) {
        cgm.errorNYI(varExpr->getExprLoc(),
                     "OpenMP reduction on global or static variable");
        status = mlir::failure();
        continue;
      }

      Address addr = cgf.getAddrOfLocalVar(vd);
      mlir::Type elemTy = addr.getElementType();
      if (!mlir::isa<cir::IntType>(elemTy) &&
          !mlir::isa<cir::FPTypeInterface>(elemTy)) {
        cgm.errorNYI(varExpr->getExprLoc(),
                     "OpenMP reduction on unsupported scalar type");
        status = mlir::failure();
        continue;
      }

      // An operator identifier can also name an `omp declare reduction` for
      // the item's type.
      if (isUserDefinedReductionOp(reductionOp)) {
        cgm.errorNYI(varExpr->getExprLoc(),
                     "OpenMP user-defined reduction identifier");
        status = mlir::failure();
        continue;
      }

      auto getVarDecl = [](const Expr *e) {
        return cast<VarDecl>(cast<DeclRefExpr>(e)->getDecl());
      };
      const VarDecl *privateVD = getVarDecl(privateExpr);
      ASTContext &ctx = cgf.getContext();
      std::string name =
          reductionName(opName, elemTy, ctx.getDeclAlign(privateVD),
                        ctx.getTypeAlignInChars(varType));
      mlir::omp::DeclareReductionOp decl = getOrCreateReduction(
          cgf, builder, loc, name, elemTy, privateVD, getVarDecl(lhsExpr),
          getVarDecl(rhsExpr), reductionOp);

      result.reductionVars.push_back(addr.getPointer());
      result.reductionSyms.push_back(
          mlir::SymbolRefAttr::get(builder.getContext(), decl.getSymName()));
      result.reductionByref.push_back(true);
      reductionDecls.push_back(vd);
    }
  }
  return status;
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
