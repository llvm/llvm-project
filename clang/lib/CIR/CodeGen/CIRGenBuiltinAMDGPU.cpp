//===---- CIRGenBuiltinAMDGPU.cpp - Emit CIR for AMDGPU builtins ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This contains code to emit AMDGPU Builtin calls.
//
//===----------------------------------------------------------------------===//

#include "CIRGenFunction.h"

#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/IR/Value.h"
#include "clang/Basic/TargetBuiltins.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/TargetParser/AtomicScope.h"

using namespace clang;
using namespace clang::CIRGen;
using namespace cir;

// Emit a no-operand intrinsic returning a pointer in the constant AS.
static mlir::Value emitAMDGPUConstantPtrIntrinsic(CIRGenFunction &cgf,
                                                  mlir::Location loc,
                                                  llvm::StringRef name) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Type retTy = builder.getVoidPtrTy(cir::TargetAddressSpaceAttr::get(
      builder.getContext(), llvm::AMDGPUAS::CONSTANT_ADDRESS));
  return builder.emitIntrinsicCallOp(loc, name, retTy, mlir::ValueRange{});
}

/// Map a constant integral to memory order.
static cir::MemOrder decodeAtomicOrder(const Expr *arg, ASTContext &ctx) {
  Expr::EvalResult orderRes;
  // SPIR-V AMDHSA skips Sema, so keep a non-constant order conservative.
  if (!arg->EvaluateAsInt(orderRes, ctx))
    return cir::MemOrder::SequentiallyConsistent;
  uint64_t constOrder = orderRes.Val.getInt().getZExtValue();
  // Sema only warns about invalid orders, so lower them as relaxed.
  if (!cir::isValidCIRAtomicOrderingCABI(constOrder))
    return cir::MemOrder::Relaxed;
  switch (constOrder) {
  case 0:
    return cir::MemOrder::Relaxed;
  case 1: // consume -> acquire
  case 2:
    return cir::MemOrder::Acquire;
  case 3:
    return cir::MemOrder::Release;
  case 4:
    return cir::MemOrder::AcquireRelease;
  default:
    return cir::MemOrder::SequentiallyConsistent;
  }
}

/// Map an AMDGPU sync-scope string-literal argument onto cir::SyncScopeKind.
/// An absent or unrecognized scope is system scope, which is the conservative
/// choice and matches what an empty syncscope string means in LLVM.
static cir::SyncScopeKind decodeAMDGPUSyncScope(const Expr *arg) {
  const auto *sl =
      llvm::dyn_cast<clang::StringLiteral>(arg->IgnoreParenCasts());
  if (!sl)
    return cir::SyncScopeKind::System;
  return llvm::StringSwitch<cir::SyncScopeKind>(sl->getString())
      .Case("singlethread", cir::SyncScopeKind::SingleThread)
      .Case("wavefront", cir::SyncScopeKind::Wavefront)
      .Case("workgroup", cir::SyncScopeKind::Workgroup)
      .Case("agent", cir::SyncScopeKind::Device)
      .Default(cir::SyncScopeKind::System);
}

static cir::SyncScopeKind convertAtomicScopeToCIR(llvm::AtomicScope scope) {
  switch (scope) {
  case llvm::AtomicScope::Single:
    return cir::SyncScopeKind::SingleThread;
  case llvm::AtomicScope::Wavefront:
    return cir::SyncScopeKind::Wavefront;
  case llvm::AtomicScope::Workgroup:
    return cir::SyncScopeKind::Workgroup;
  case llvm::AtomicScope::Cluster:
    return cir::SyncScopeKind::Cluster;
  case llvm::AtomicScope::Device:
    return cir::SyncScopeKind::Device;
  case llvm::AtomicScope::System:
    return cir::SyncScopeKind::System;
  }
  llvm_unreachable("unknown atomic scope");
}

/// Emit one of the AMDGPU raw hardware atomic builtins as a cir.atomic.fetch.
static mlir::Value emitAMDGPUAtomicRMW(CIRGenFunction &cgf,
                                       const CallExpr *expr,
                                       cir::AtomicFetchKind binOp,
                                       bool hasVolatileArg) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Location loc = cgf.getLoc(expr->getExprLoc());

  Address ptr = cgf.emitPointerWithAlignment(expr->getArg(0));
  mlir::Value val = cgf.emitScalarExpr(expr->getArg(1));

  bool isVolatile;
  if (hasVolatileArg) {
    assert(expr->getNumArgs() >= 5);
    // ds_faddf/fminf/fmaxf spell the volatile flag out as a constant argument.
    Expr::EvalResult volRes;
    isVolatile = expr->getArg(4)->EvaluateAsInt(volRes, cgf.getContext()) &&
                 volRes.Val.getInt().getBoolValue();
  } else {
    // Everything else infers it from the pointee type.
    QualType argTy = expr->getArg(0)->IgnoreImpCasts()->getType();
    isVolatile = argTy->castAs<clang::PointerType>()
                     ->getPointeeType()
                     .isVolatileQualified();
  }

  // Some of these builtins spell out the ordering and scope; the rest take the
  // monotonic/agent default described above.
  cir::MemOrder order = cir::MemOrder::Relaxed;
  cir::SyncScopeKind scope = cir::SyncScopeKind::Device;
  if (expr->getNumArgs() >= 4) {
    order = decodeAtomicOrder(expr->getArg(2), cgf.getContext());
    scope = decodeAMDGPUSyncScope(expr->getArg(3));
  }

  mlir::Type origTy = val.getType();
  if (auto vecTy = mlir::dyn_cast<cir::VectorType>(origTy);
      vecTy && mlir::isa<cir::IntType>(vecTy.getElementType())) {
    auto bf16VecTy =
        cir::VectorType::get(builder.getBfloat16Ty(), vecTy.getSize());
    val = builder.createBitcast(loc, val, bf16VecTy);
    ptr = ptr.withElementType(builder, bf16VecTy);
  }

  auto rmw = cir::AtomicFetchOp::create(
      builder, loc, ptr.emitRawPointer(), val, binOp, order, scope,
      /*alignment=*/nullptr, isVolatile, /*fetch_first=*/true);
  cir::setUnitAttr(rmw, cir::UnitAttrKind::AMDGPURawAtomic);
  return builder.createBitcast(loc, rmw->getResult(0), origTy);
}

// Emit the `amdgcn.dispatch.ptr` intrinsic, address-space-casting the
// result to match \p e's return type when needed.
// If \p e is null, returns the raw AS-4 pointer.
static mlir::Value emitAMDGPUDispatchPtr(CIRGenFunction &cgf,
                                         mlir::Location loc,
                                         const CallExpr *e = nullptr) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Value call =
      emitAMDGPUConstantPtrIntrinsic(cgf, loc, "amdgcn.dispatch.ptr");
  if (!e)
    return call;
  // Only cast when the caller-visible AS differs from the intrinsic's AS;
  auto expectedPtrTy =
      mlir::cast<cir::PointerType>(cgf.convertType(e->getType()));
  auto callPtrTy = mlir::cast<cir::PointerType>(call.getType());
  if (expectedPtrTy.getAddrSpace() == callPtrTy.getAddrSpace())
    return call;
  return builder.createAddrSpaceCast(loc, call, expectedPtrTy);
}

static mlir::Value emitAMDGPUImplicitArgPtr(CIRGenFunction &cgf,
                                            mlir::Location loc) {
  // OG also marks the result align 8 dereferenceable(256).
  assert(!cir::MissingFeatures::opCallAttrs());
  return emitAMDGPUConstantPtrIntrinsic(cgf, loc, "amdgcn.implicitarg.ptr");
}

static mlir::Value emitAMDGPUWorkGroupID(CIRGenFunction &cgf,
                                         mlir::Location loc, unsigned index) {
  static constexpr llvm::StringLiteral names[] = {"amdgcn.workgroup.id.x",
                                                  "amdgcn.workgroup.id.y",
                                                  "amdgcn.workgroup.id.z"};
  CIRGenBuilderTy &builder = cgf.getBuilder();
  return builder.emitIntrinsicCallOp(loc, names[index], builder.getUInt32Ty(),
                                     mlir::ValueRange{});
}

// Load a \p ty value at byte \p offset from \p base as an invariant load.
// \p flags are the no-wrap flags of the address computation.
static mlir::Value
emitAMDGPUInvariantLoad(CIRGenFunction &cgf, mlir::Location loc,
                        mlir::Value base, mlir::Value offset, mlir::Type ty,
                        CharUnits align,
                        cir::PtrOffsetFlags flags = cir::PtrOffsetFlags::None) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Value addr = builder.createPtrStride(loc, base, offset, flags);
  cir::LoadOp load = builder.createAlignedLoad(loc, ty, addr, align);
  load.setInvariant(true);
  assert(!cir::MissingFeatures::opLoadRangeNoundefMetadata());
  return load;
}

static mlir::Value emitAMDGPUGridSize(CIRGenFunction &cgf, mlir::Location loc,
                                      unsigned index) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  const unsigned xOffset = 12;
  mlir::Value dispatchPtr = emitAMDGPUDispatchPtr(cgf, loc);
  // Indexing the HSA kernel_dispatch_packet struct.
  return emitAMDGPUInvariantLoad(
      cgf, loc, dispatchPtr, builder.getUInt64(xOffset + index * 4, loc),
      builder.getUInt32Ty(), CharUnits::fromQuantity(4));
}

static mlir::Value emitAMDGPUWorkGroupSizeV5(CIRGenFunction &cgf,
                                             mlir::Location loc,
                                             unsigned index) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Value implicitArgPtr = emitAMDGPUImplicitArgPtr(cgf, loc);

  // offsetof(amdhsa_implicit_kernarg_v5, block_count[index])
  unsigned blockCountOffset = 0 + index * 4;
  // offsetof(amdhsa_implicit_kernarg_v5, group_size[index])
  unsigned groupSizeOffset = 12 + index * 2;
  // offsetof(amdhsa_implicit_kernarg_v5, remainder[index])
  unsigned remainderOffset = 18 + index * 2;

  mlir::Value sizeOffset;
  if (cgf.getLangOpts().OffloadUniformBlock) {
    sizeOffset = builder.getUInt64(groupSizeOffset, loc);
  } else {
    mlir::Value blockCount = emitAMDGPUInvariantLoad(
        cgf, loc, implicitArgPtr, builder.getUInt64(blockCountOffset, loc),
        builder.getUInt32Ty(), CharUnits::fromQuantity(4));
    mlir::Value workgroupID = emitAMDGPUWorkGroupID(cgf, loc, index);
    mlir::Value isFull =
        builder.createCompare(loc, cir::CmpOpKind::lt, workgroupID, blockCount);
    sizeOffset = builder.createSelect(loc, isFull,
                                      builder.getUInt64(groupSizeOffset, loc),
                                      builder.getUInt64(remainderOffset, loc));
  }

  mlir::Value size = emitAMDGPUInvariantLoad(
      cgf, loc, implicitArgPtr, sizeOffset, builder.getUInt16Ty(),
      CharUnits::fromQuantity(2), cir::PtrOffsetFlags::InBounds);
  return builder.createIntCast(size, builder.getUInt32Ty());
}

static mlir::Value emitAMDGPUWorkGroupSizeV4(CIRGenFunction &cgf,
                                             mlir::Location loc,
                                             unsigned index) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Value dispatchPtr = emitAMDGPUDispatchPtr(cgf, loc);

  // Indexing the HSA kernel_dispatch_packet struct.
  mlir::Value groupSizeLd = emitAMDGPUInvariantLoad(
      cgf, loc, dispatchPtr, builder.getUInt64(4 + index * 2, loc),
      builder.getUInt16Ty(), CharUnits::fromQuantity(2),
      cir::PtrOffsetFlags::InBounds);
  mlir::Value groupSize =
      builder.createIntCast(groupSizeLd, builder.getUInt32Ty());

  if (cgf.getLangOpts().OffloadUniformBlock)
    return groupSize;

  mlir::Value workgroupID = emitAMDGPUWorkGroupID(cgf, loc, index);
  mlir::Value gridSize = emitAMDGPUInvariantLoad(
      cgf, loc, dispatchPtr, builder.getUInt64(12 + index * 4, loc),
      builder.getUInt32Ty(), CharUnits::fromQuantity(4),
      cir::PtrOffsetFlags::InBounds);
  mlir::Value mul = builder.createMul(loc, workgroupID, groupSize);
  mlir::Value remainder = builder.createSub(loc, gridSize, mul);
  mlir::Value isPartial =
      builder.createCompare(loc, cir::CmpOpKind::lt, remainder, groupSize);
  return builder.createSelect(loc, isPartial, remainder, groupSize);
}

// \p index is 0, 1, and 2 for x, y, and z dimension, respectively.
// Emit code based on Code Object ABI version.
// COV_4    : Emit code to use dispatch ptr
// COV_5+   : Emit code to use implicitarg ptr
// COV_NONE : Emit code to load a global variable "__oclc_ABI_version"
//            and use its value for COV_4 or COV_5+ approach. It is used for
//            compiling device libraries in an ABI-agnostic way.
static mlir::Value emitAMDGPUWorkGroupSize(CIRGenFunction &cgf,
                                           mlir::Location loc, unsigned index) {
  llvm::CodeObjectVersionKind cov =
      cgf.getTarget().getTargetOpts().CodeObjectVersion;

  // Do not emit __oclc_ABI_version references with non-empty environment.
  if (cov == llvm::CodeObjectVersionKind::COV_None &&
      cgf.getTarget().getTriple().hasEnvironment())
    cov = llvm::CodeObjectVersionKind::COV_6;

  if (cov != llvm::CodeObjectVersionKind::COV_None)
    return cov >= llvm::CodeObjectVersionKind::COV_5
               ? emitAMDGPUWorkGroupSizeV5(cgf, loc, index)
               : emitAMDGPUWorkGroupSizeV4(cgf, loc, index);

  CIRGenBuilderTy &builder = cgf.getBuilder();
  CIRGenModule &cgm = cgf.cgm;
  StringRef name = "__oclc_ABI_version";
  mlir::Type int32Ty = builder.getSInt32Ty();
  auto abiVersionGV =
      mlir::dyn_cast_or_null<cir::GlobalOp>(cgm.getGlobalValue(name));
  if (!abiVersionGV)
    abiVersionGV =
        cgm.createGlobalOp(loc, name, int32Ty, /*isConstant=*/false,
                           cir::toCIRAddressSpaceAttr(cgm.getMLIRContext(),
                                                      LangAS::opencl_constant));
  mlir::Value abiVersionPtr = builder.createGetGlobal(loc, abiVersionGV);
  mlir::Value abiVersion = builder.createAlignedLoad(
      loc, int32Ty, abiVersionPtr,
      cgf.getContext().getTypeAlignInChars(cgf.getContext().IntTy));
  mlir::Value isCOV5 = builder.createCompare(
      loc, cir::CmpOpKind::ge, abiVersion,
      builder.getConstantInt(loc, int32Ty, llvm::CodeObjectVersionKind::COV_5));
  mlir::Value v5Impl = emitAMDGPUWorkGroupSizeV5(cgf, loc, index);
  mlir::Value v4Impl = emitAMDGPUWorkGroupSizeV4(cgf, loc, index);
  return builder.createSelect(loc, isCOV5, v5Impl, v4Impl);
}

static mlir::Value emitBinaryExpMaybeConstrainedFPBuiltin(
    CIRGenFunction &cgf, const CallExpr *e, llvm::StringRef intrinsicName,
    llvm::StringRef constrainedIntrinsicName) {
  mlir::Value src0 = cgf.emitScalarExpr(e->getArg(0));
  mlir::Value src1 = cgf.emitScalarExpr(e->getArg(1));
  mlir::Location loc = cgf.getLoc(e->getExprLoc());

  CIRGenBuilderTy &builder = cgf.getBuilder();

  CIRGenFunction::CIRGenFPOptionsRAII fpOptsRAII(cgf, e);

  if (builder.getIsFPConstrained()) {
    cgf.cgm.errorNYI(e->getSourceRange(),
                     "constrained FP intrinsic support is NYI.");
  }

  return builder.emitIntrinsicCallOp(loc, intrinsicName, src0.getType(),
                                     mlir::ValueRange{src0, src1});
}

static mlir::Value emitLogbBuiltin(CIRGenFunction &cgf, const CallExpr *e,
                                   const llvm::fltSemantics &fSem) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Location loc = cgf.getLoc(e->getExprLoc());

  mlir::Value src0 = cgf.emitScalarExpr(e->getArg(0));
  mlir::Type srcTy = src0.getType();
  mlir::Type int32Ty = builder.getSInt32Ty();

  mlir::Type frExpResMembers[] = {srcTy, int32Ty};
  cir::RecordType frExpResTy = builder.getAnonRecordTy(
      frExpResMembers, /*packed=*/false,
      cir::RecordType::getAllDataKinds(frExpResMembers));

  mlir::Value frExpResult = builder.emitIntrinsicCallOp(
      loc, "frexp", frExpResTy, mlir::ValueRange{src0});

  mlir::Value exp =
      cir::ExtractMemberOp::create(builder, loc, int32Ty, frExpResult, 1);

  mlir::Value negativeOne =
      builder.getConstant(loc, cir::IntAttr::get(int32Ty, -1));
  mlir::Value expMinus1 = builder.createNSWAdd(loc, exp, negativeOne);

  mlir::Value siToFp = cir::CastOp::create(
      builder, loc, srcTy, cir::CastKind::int_to_float, expMinus1);

  mlir::Value fabs = cir::FAbsOp::create(builder, loc, src0);

  llvm::APFloat infVal = llvm::APFloat::getInf(fSem);
  mlir::Value inf = builder.getConstant(loc, cir::FPAttr::get(srcTy, infVal));

  mlir::Value fabsNegInf =
      builder.createFCompare(loc, cir::FCmpOpKind::one, fabs, inf);

  mlir::Value sel = builder.createSelect(loc, fabsNegInf, siToFp, fabs);

  llvm::APFloat zeroValue = llvm::APFloat::getZero(fSem);
  mlir::Value zero =
      builder.getConstant(loc, cir::FPAttr::get(srcTy, zeroValue));

  mlir::Value srcEqZero =
      builder.createFCompare(loc, cir::FCmpOpKind::oeq, src0, zero);

  llvm::APFloat negInfVal = llvm::APFloat::getInf(fSem, true);
  mlir::Value negInf =
      builder.getConstant(loc, cir::FPAttr::get(srcTy, negInfVal));

  mlir::Value res = builder.createSelect(loc, srcEqZero, negInf, sel);

  return res;
}

static mlir::Value
emitAMDGCNImageOverloadedReturnType(CIRGenFunction &cgf, const CallExpr *e,
                                    llvm::StringRef intrinsicName,
                                    bool isImageStore) {
  auto &builder = cgf.getBuilder();

  llvm::SmallVector<mlir::Value, 10> args;
  for (unsigned i = 0, n = e->getNumArgs(); i < n; ++i)
    args.push_back(cgf.emitScalarExpr(e->getArg(i)));

  mlir::Type retTy = isImageStore ? cir::VoidType::get(builder.getContext())
                                  : cgf.convertType(e->getType());

  auto callOp = cir::LLVMIntrinsicCallOp::create(
      builder, cgf.getLoc(e->getExprLoc()),
      builder.getStringAttr(intrinsicName), retTy, args);

  return callOp.getResult();
}

static mlir::Value emitAMDGPUPredicate(CIRGenFunction &cgf, const CallExpr *e,
                                       const llvm::Twine &name) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Location loc = cgf.getLoc(e->getExprLoc());
  mlir::Value result = cir::AMDGPUFeaturePredicateOp::create(
      builder, loc, builder.getBoolTy(), builder.getStringAttr(name));
  // Sema retypes the call to the logical operation type, which is int in C.
  return builder.createBoolToInt(result, cgf.convertType(e->getType()));
}

std::optional<mlir::Value>
CIRGenFunction::emitAMDGPUBuiltinExpr(unsigned builtinId,
                                      const CallExpr *expr) {
  switch (builtinId) {
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_add_u32:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_sub_u32:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_min_i32:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_min_u32:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_max_i32:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_max_u32:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_and_b32:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_or_b32:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_xor_b32:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_add_u64:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_sub_u64:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_min_i64:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_min_u64:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_max_i64:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_max_u64:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_and_b64:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_or_b64:
  case AMDGPU::BI__builtin_amdgcn_wave_reduce_xor_b64: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_div_scale:
  case AMDGPU::BI__builtin_amdgcn_div_scalef: {
    Address flagOutPtr = emitPointerWithAlignment(expr->getArg(3));
    llvm::StringRef intrinsicName = "amdgcn.div.scale";
    mlir::Value x = emitScalarExpr(expr->getArg(0));
    mlir::Value y = emitScalarExpr(expr->getArg(1));
    mlir::Value z = emitScalarExpr(expr->getArg(2));

    auto i1Ty = builder.getUIntNTy(1);
    mlir::Type resMembers[] = {x.getType(), i1Ty};
    cir::RecordType resTy =
        builder.getAnonRecordTy(resMembers, /*packed=*/false,
                                cir::RecordType::getAllDataKinds(resMembers));

    mlir::Value structResult =
        cir::LLVMIntrinsicCallOp::create(builder, getLoc(expr->getExprLoc()),
                                         builder.getStringAttr(intrinsicName),
                                         resTy, {x, y, z})
            .getResult();

    mlir::Value result = cir::ExtractMemberOp::create(
        builder, getLoc(expr->getExprLoc()), x.getType(), structResult, 0);
    mlir::Value flag = cir::ExtractMemberOp::create(
        builder, getLoc(expr->getExprLoc()), i1Ty, structResult, 1);

    mlir::Type flagType = flagOutPtr.getElementType();
    mlir::Value flagToStore =
        cir::CastOp::create(builder, getLoc(expr->getExprLoc()), flagType,
                            cir::CastKind::int_to_bool, flag);
    builder.createStore(getLoc(expr->getExprLoc()), flagToStore, flagOutPtr);
    return result;
  }
  case AMDGPU::BI__builtin_amdgcn_div_fmas:
  case AMDGPU::BI__builtin_amdgcn_div_fmasf:
    return emitBuiltinWithOneOverloadedType<4>(expr, "amdgcn.div.fmas")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_mov_dpp8:
  case AMDGPU::BI__builtin_amdgcn_mov_dpp:
  case AMDGPU::BI__builtin_amdgcn_update_dpp: {
    mlir::Location loc = getLoc(expr->getExprLoc());
    unsigned iceArguments = 0;
    ASTContext::GetBuiltinTypeError error;
    getContext().GetBuiltinType(builtinId, error, &iceArguments);
    assert(error == ASTContext::GE_None && "Should not codegen an error");
    assert(expr->getNumArgs() == 5 || expr->getNumArgs() == 6 ||
           expr->getNumArgs() == 2);

    mlir::Type dataTy = convertType(expr->getArg(0)->getType());
    unsigned size = cgm.getDataLayout().getTypeSizeInBits(dataTy);
    cir::IntType intTy = builder.getUIntNTy(std::max(size, 32u));

    bool isMovDpp8 = builtinId == AMDGPU::BI__builtin_amdgcn_mov_dpp8;
    bool isMovDpp = builtinId == AMDGPU::BI__builtin_amdgcn_mov_dpp;
    bool isUpdateDpp = builtinId == AMDGPU::BI__builtin_amdgcn_update_dpp;
    llvm::StringRef intrinsicName =
        isMovDpp8 ? "amdgcn.mov.dpp8" : "amdgcn.update.dpp";
    cir::FuncType intrinsicTy =
        getIntrinsicType(isMovDpp8 ? llvm::Intrinsic::amdgcn_mov_dpp8
                                   : llvm::Intrinsic::amdgcn_update_dpp,
                         {intTy});

    auto coerceTo = [&](mlir::Value from, mlir::Type to) -> mlir::Value {
      if (from.getType() == to)
        return from;
      if (mlir::isa<cir::IntType>(from.getType()) &&
          mlir::isa<cir::IntType>(to))
        return builder.createIntCast(from, to);
      return builder.createBitcast(from, to);
    };

    llvm::SmallVector<mlir::Value, 6> args;
    // __builtin_amdgcn_mov_dpp has no "old" operand at the source level, but
    // the real intrinsic it lowers to requires one, so we synthesize a poison
    // value for it since it is never meaningfully read.
    if (isMovDpp)
      args.push_back(builder.getConstant(loc, cir::PoisonAttr::get(intTy)));

    // Number of builtin-level leading args that need zero-extend promotion when
    // the data type is narrower than 32 bits.
    unsigned numPromotedArgs = isUpdateDpp ? 2u : 1u;
    for (unsigned i = 0; i != expr->getNumArgs(); ++i) {
      mlir::Value v =
          emitScalarOrConstFoldImmArg(iceArguments, i, expr->getArg(i));
      if (i < numPromotedArgs && size < 32) {
        mlir::Type sameWidthUTy = builder.getUIntNTy(size);
        if (v.getType() != sameWidthUTy)
          v = builder.createBitcast(v, sameWidthUTy);
        v = builder.createIntCast(v, intTy);
      }
      args.push_back(coerceTo(v, intrinsicTy.getInput(i + unsigned(isMovDpp))));
    }

    mlir::Value result = builder.emitIntrinsicCallOp(loc, intrinsicName, intTy,
                                                     mlir::ValueRange(args));
    if (size < 32 && !mlir::isa<cir::IntType>(dataTy))
      result = builder.createIntCast(result, builder.getUIntNTy(size));
    return coerceTo(result, dataTy);
  }
  case AMDGPU::BI__builtin_amdgcn_permlane16:
  case AMDGPU::BI__builtin_amdgcn_permlanex16: {
    llvm::StringRef intrinsicName =
        builtinId == AMDGPU::BI__builtin_amdgcn_permlane16
            ? "amdgcn.permlane16"
            : "amdgcn.permlanex16";
    return emitBuiltinWithOneOverloadedType<6>(expr, intrinsicName).getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_permlane64:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.permlane64")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_permlane_bcast:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.permlane.bcast")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_permlane_up:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.permlane.up")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_permlane_down:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.permlane.down")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_permlane_xor:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.permlane.xor")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_readlane:
    return emitBuiltinWithOneOverloadedType<2>(expr, "amdgcn.readlane")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_readfirstlane:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.readfirstlane")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_wave_shuffle:
    return emitBuiltinWithOneOverloadedType<2>(expr, "amdgcn.wave.shuffle")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_div_fixup:
  case AMDGPU::BI__builtin_amdgcn_div_fixupf:
  case AMDGPU::BI__builtin_amdgcn_div_fixuph: {
    mlir::Value src0 = emitScalarExpr(expr->getArg(0));
    mlir::Value src1 = emitScalarExpr(expr->getArg(1));
    mlir::Value src2 = emitScalarExpr(expr->getArg(2));
    return builder.emitIntrinsicCallOp(getLoc(expr->getExprLoc()),
                                       "amdgcn.div.fixup", src0.getType(),
                                       mlir::ValueRange{src0, src1, src2});
  }
  case AMDGPU::BI__builtin_amdgcn_trig_preop:
  case AMDGPU::BI__builtin_amdgcn_trig_preopf:
    return emitBuiltinWithOneOverloadedType<2>(expr, "amdgcn.trig.preop")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_rcp:
  case AMDGPU::BI__builtin_amdgcn_rcpf:
  case AMDGPU::BI__builtin_amdgcn_rcph:
  case AMDGPU::BI__builtin_amdgcn_rcp_bf16: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.rcp").getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_sqrt:
  case AMDGPU::BI__builtin_amdgcn_sqrtf:
  case AMDGPU::BI__builtin_amdgcn_sqrth:
  case AMDGPU::BI__builtin_amdgcn_sqrt_bf16: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.sqrt").getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_rsq:
  case AMDGPU::BI__builtin_amdgcn_rsqf:
  case AMDGPU::BI__builtin_amdgcn_rsqh:
  case AMDGPU::BI__builtin_amdgcn_rsq_bf16: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.rsq").getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_rsq_clamp:
  case AMDGPU::BI__builtin_amdgcn_rsq_clampf: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.rsq.clamp")
        .getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_sinf:
  case AMDGPU::BI__builtin_amdgcn_sinh:
  case AMDGPU::BI__builtin_amdgcn_sin_bf16: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.sin").getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_cosf:
  case AMDGPU::BI__builtin_amdgcn_cosh:
  case AMDGPU::BI__builtin_amdgcn_cos_bf16: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.cos").getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_dispatch_ptr:
    return emitAMDGPUDispatchPtr(*this, getLoc(expr->getExprLoc()), expr);
  case AMDGPU::BI__builtin_amdgcn_logf:
  case AMDGPU::BI__builtin_amdgcn_log_bf16: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.log").getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_exp2f:
  case AMDGPU::BI__builtin_amdgcn_exp2_bf16: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.exp2").getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_log_clampf: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.log.clamp")
        .getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_ldexp:
  case AMDGPU::BI__builtin_amdgcn_ldexpf:
  case AMDGPU::BI__builtin_amdgcn_ldexph: {
    mlir::Value src0 = emitScalarExpr(expr->getArg(0));
    mlir::Value src1 = emitScalarExpr(expr->getArg(1));
    // For ldexph, the raw instruction has different behavior for out-of-bounds
    // exponent values (implicit truncation instead of saturate to
    // short_min/short_max), so truncate the exponent to i16 first.
    mlir::Value exp =
        builtinId == AMDGPU::BI__builtin_amdgcn_ldexph
            ? cir::CastOp::create(builder, getLoc(expr->getExprLoc()),
                                  builder.getSInt16Ty(),
                                  cir::CastKind::integral, src1)
            : src1;
    return builder.emitIntrinsicCallOp(getLoc(expr->getExprLoc()), "ldexp",
                                       src0.getType(),
                                       mlir::ValueRange{src0, exp});
  }
  case AMDGPU::BI__builtin_amdgcn_frexp_mant:
  case AMDGPU::BI__builtin_amdgcn_frexp_mantf:
  case AMDGPU::BI__builtin_amdgcn_frexp_manth: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.frexp.mant")
        .getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_frexp_exp:
  case AMDGPU::BI__builtin_amdgcn_frexp_expf:
  case AMDGPU::BI__builtin_amdgcn_frexp_exph:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.frexp.exp",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_fract:
  case AMDGPU::BI__builtin_amdgcn_fractf:
  case AMDGPU::BI__builtin_amdgcn_fracth:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.fract").getValue();
  case AMDGPU::BI__builtin_amdgcn_ubfe:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.ubfe").getValue();
  case AMDGPU::BI__builtin_amdgcn_sbfe:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.sbfe").getValue();
  case AMDGPU::BI__builtin_amdgcn_ballot_w32:
  case AMDGPU::BI__builtin_amdgcn_ballot_w64:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.ballot",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_inverse_ballot_w32:
  case AMDGPU::BI__builtin_amdgcn_inverse_ballot_w64:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.inverse.ballot",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_tanhf:
  case AMDGPU::BI__builtin_amdgcn_tanhh:
  case AMDGPU::BI__builtin_amdgcn_tanh_bf16: {
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.tanh").getValue();
  }
  case AMDGPU::BI__builtin_amdgcn_uicmp:
  case AMDGPU::BI__builtin_amdgcn_uicmpl:
  case AMDGPU::BI__builtin_amdgcn_sicmp:
  case AMDGPU::BI__builtin_amdgcn_sicmpl: {
    mlir::Value lhs = emitScalarExpr(expr->getArg(0));
    mlir::Value rhs = emitScalarExpr(expr->getArg(1));

    uint64_t imm =
        expr->getArg(2)->EvaluateKnownConstInt(getContext()).getZExtValue();

    cir::CmpOpKind pred;
    switch (imm) {
    case 0x20: // ICMP_EQ
      pred = cir::CmpOpKind::eq;
      break;
    case 0x21: // ICMP_NE
      pred = cir::CmpOpKind::ne;
      break;
    case 0x22: // ICMP_UGT
    case 0x26: // ICMP_SGT
      pred = cir::CmpOpKind::gt;
      break;
    case 0x23: // ICMP_UGE
    case 0x27: // ICMP_SGE
      pred = cir::CmpOpKind::ge;
      break;
    case 0x24: // ICMP_ULT
    case 0x28: // ICMP_SLT
      pred = cir::CmpOpKind::lt;
      break;
    case 0x25: // ICMP_ULE
    case 0x29: // ICMP_SLE
      pred = cir::CmpOpKind::le;
      break;
    default:
      cgm.errorNYI(expr->getSourceRange(),
                   "amdgcn compare with unsupported predicate");
      return mlir::Value{};
    }

    mlir::Location loc = getLoc(expr->getExprLoc());
    mlir::Value cmp = builder.createCompare(loc, pred, lhs, rhs);
    return builder.emitIntrinsicCallOp(loc, "amdgcn.ballot",
                                       convertType(expr->getType()), cmp);
  }
  case AMDGPU::BI__builtin_amdgcn_fcmp:
  case AMDGPU::BI__builtin_amdgcn_fcmpf: {
    mlir::Value lhs = emitScalarExpr(expr->getArg(0));
    mlir::Value rhs = emitScalarExpr(expr->getArg(1));
    uint64_t imm =
        expr->getArg(2)->EvaluateKnownConstInt(getContext()).getZExtValue();

    auto pred = [&]() -> std::optional<cir::FCmpOpKind> {
      switch (imm) {
      case 0x0: // FCMP_FALSE
        return cir::FCmpOpKind::_false;
      case 0x1: // FCMP_OEQ
        return cir::FCmpOpKind::oeq;
      case 0x2: // FCMP_OGT
        return cir::FCmpOpKind::ogt;
      case 0x3: // FCMP_OGE
        return cir::FCmpOpKind::oge;
      case 0x4: // FCMP_OLT
        return cir::FCmpOpKind::olt;
      case 0x5: // FCMP_OLE
        return cir::FCmpOpKind::ole;
      case 0x6: // FCMP_ONE
        return cir::FCmpOpKind::one;
      case 0x7: // FCMP_ORD
        return cir::FCmpOpKind::ord;
      case 0x8: // FCMP_UNO
        return cir::FCmpOpKind::uno;
      case 0x9: // FCMP_UEQ
        return cir::FCmpOpKind::ueq;
      case 0xa: // FCMP_UGT
        return cir::FCmpOpKind::ugt;
      case 0xb: // FCMP_UGE
        return cir::FCmpOpKind::uge;
      case 0xc: // FCMP_ULT
        return cir::FCmpOpKind::ult;
      case 0xd: // FCMP_ULE
        return cir::FCmpOpKind::ule;
      case 0xe: // FCMP_UNE
        return cir::FCmpOpKind::une;
      case 0xf: // FCMP_TRUE
        return cir::FCmpOpKind::_true;
      default:
        cgm.errorUnsupported(expr, "__builtin_amdgcn_fcmp predicate");
        return std::nullopt;
      }
    }();

    if (!pred)
      return {};

    mlir::Location loc = getLoc(expr->getExprLoc());
    mlir::Value cmp = builder.createFCompare(loc, *pred, lhs, rhs);
    return builder.emitIntrinsicCallOp(loc, "amdgcn.ballot",
                                       convertType(expr->getType()), cmp);
  }
  case AMDGPU::BI__builtin_amdgcn_class:
  case AMDGPU::BI__builtin_amdgcn_classf:
  case AMDGPU::BI__builtin_amdgcn_classh:
    return emitBuiltinWithOneOverloadedType<2>(expr, "amdgcn.class",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_fmed3f:
  case AMDGPU::BI__builtin_amdgcn_fmed3h:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.fmed3").getValue();
  case AMDGPU::BI__builtin_amdgcn_fdot2c_f32_bf16: {
    // Same operation as fdot2_f32_bf16
    mlir::Location loc = getLoc(expr->getExprLoc());
    mlir::Value src0 = emitScalarExpr(expr->getArg(0));
    mlir::Value src1 = emitScalarExpr(expr->getArg(1));
    mlir::Value src2 = emitScalarExpr(expr->getArg(2));
    bool clamp =
        expr->getArg(3)->EvaluateKnownConstInt(getContext()).getBoolValue();
    return builder.emitIntrinsicCallOp(
        loc, "amdgcn.fdot2.f32.bf16", convertType(expr->getType()),
        mlir::ValueRange{src0, src1, src2, builder.getBool(clamp, loc)});
  }
  case AMDGPU::BI__builtin_amdgcn_ds_append:
  case AMDGPU::BI__builtin_amdgcn_ds_consume: {
    mlir::Location loc = getLoc(expr->getExprLoc());
    llvm::StringRef intrinsicName =
        builtinId == AMDGPU::BI__builtin_amdgcn_ds_append ? "amdgcn.ds.append"
                                                          : "amdgcn.ds.consume";

    mlir::Value ptr = emitScalarExpr(expr->getArg(0));
    mlir::Value isVolatile = builder.getFalse(loc);
    return builder.emitIntrinsicCallOp(loc, intrinsicName,
                                       convertType(expr->getType()),
                                       mlir::ValueRange{ptr, isVolatile});
  }
  case AMDGPU::BI__builtin_amdgcn_global_load_tr_b64_i32:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr_b64_v2i32:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr8_b64_v2i32:
    return emitBuiltinWithOneOverloadedType<1>(
               expr, "amdgcn.global.load.tr.b64", convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_global_load_tr_b128_v4i16:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr_b128_v4f16:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr_b128_v4bf16:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr_b128_v8i16:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr_b128_v8f16:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr_b128_v8bf16:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr16_b128_v8i16:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr16_b128_v8f16:
  case AMDGPU::BI__builtin_amdgcn_global_load_tr16_b128_v8bf16:
    return emitBuiltinWithOneOverloadedType<1>(
               expr, "amdgcn.global.load.tr.b128", convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_global_load_tr4_b64_v2i32:
    return emitBuiltinWithOneOverloadedType<1>(
               expr, "amdgcn.global.load.tr4.b64", convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_global_load_tr6_b96_v3i32:
    return emitBuiltinWithOneOverloadedType<1>(
               expr, "amdgcn.global.load.tr6.b96", convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_ds_load_tr4_b64_v2i32:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.ds.load.tr4.b64",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_ds_load_tr6_b96_v3i32:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.ds.load.tr6.b96",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_ds_load_tr8_b64_v2i32:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.ds.load.tr8.b64",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_ds_load_tr16_b128_v8i16:
  case AMDGPU::BI__builtin_amdgcn_ds_load_tr16_b128_v8f16:
  case AMDGPU::BI__builtin_amdgcn_ds_load_tr16_b128_v8bf16:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.ds.load.tr16.b128",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_ds_read_tr4_b64_v2i32:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.ds.read.tr4.b64",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_ds_read_tr8_b64_v2i32:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.ds.read.tr8.b64",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_ds_read_tr6_b96_v3i32:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.ds.read.tr6.b96",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_ds_read_tr16_b64_v4i16:
  case AMDGPU::BI__builtin_amdgcn_ds_read_tr16_b64_v4f16:
  case AMDGPU::BI__builtin_amdgcn_ds_read_tr16_b64_v4bf16:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.ds.read.tr16.b64",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_global_load_monitor_b32:
  case AMDGPU::BI__builtin_amdgcn_global_load_monitor_b64:
  case AMDGPU::BI__builtin_amdgcn_global_load_monitor_b128:
  case AMDGPU::BI__builtin_amdgcn_flat_load_monitor_b32:
  case AMDGPU::BI__builtin_amdgcn_flat_load_monitor_b64:
  case AMDGPU::BI__builtin_amdgcn_flat_load_monitor_b128: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_cluster_load_b32:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.cluster.load.b32",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_cluster_load_b64:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.cluster.load.b64",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_cluster_load_b128:
    return emitBuiltinWithOneOverloadedType<3>(expr, "amdgcn.cluster.load.b128",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_load_to_lds:
    return emitBuiltinWithOneOverloadedType<5>(
               expr, "amdgcn.load.to.lds",
               cir::VoidType::get(builder.getContext()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_load_async_to_lds:
    return emitBuiltinWithOneOverloadedType<5>(
               expr, "amdgcn.load.async.to.lds",
               cir::VoidType::get(builder.getContext()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_cooperative_atomic_load_32x4B:
  case AMDGPU::BI__builtin_amdgcn_cooperative_atomic_store_32x4B:
  case AMDGPU::BI__builtin_amdgcn_cooperative_atomic_load_16x8B:
  case AMDGPU::BI__builtin_amdgcn_cooperative_atomic_store_16x8B:
  case AMDGPU::BI__builtin_amdgcn_cooperative_atomic_load_8x16B:
  case AMDGPU::BI__builtin_amdgcn_cooperative_atomic_store_8x16B: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_get_fpenv:
  case AMDGPU::BI__builtin_amdgcn_set_fpenv: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_processor_is: {
    assert(cgm.getTriple().isSPIRV() &&
           "__builtin_amdgcn_processor_is should never reach CodeGen for "
           "concrete targets!");
    StringRef proc = cast<clang::StringLiteral>(expr->getArg(0))->getString();
    return emitAMDGPUPredicate(*this, expr, "is." + proc);
  }
  case AMDGPU::BI__builtin_amdgcn_is_invocable: {
    assert(cgm.getTriple().isSPIRV() &&
           "__builtin_amdgcn_is_invocable should never reach CodeGen for "
           "concrete targets!");
    auto *fd = cast<FunctionDecl>(
        cast<DeclRefExpr>(expr->getArg(0))->getReferencedDeclOfCallee());
    StringRef rf =
        getContext().BuiltinInfo.getRequiredFeatures(fd->getBuiltinID());
    return emitAMDGPUPredicate(*this, expr, "has." + rf);
  }
  case AMDGPU::BI__builtin_amdgcn_read_exec:
  case AMDGPU::BI__builtin_amdgcn_read_exec_lo:
  case AMDGPU::BI__builtin_amdgcn_read_exec_hi: {
    // The exec mask is read as a ballot over an all-true predicate. The
    // ballot is at least as wide as the wavefront, so that a wave64 target
    // still reports both halves for the _lo/_hi forms.
    mlir::Location loc = getLoc(expr->getExprLoc());
    unsigned registerWidth =
        builtinId == AMDGPU::BI__builtin_amdgcn_read_exec_lo ? 32 : 64;
    unsigned ballotWidth =
        std::max(getTarget().getGridValue().GV_Warp_Size, registerWidth);
    cir::IntType ballotTy = builder.getUIntNTy(ballotWidth);

    mlir::Value truePred = builder.getBool(true, loc).getResult();
    mlir::Value result =
        builder.emitIntrinsicCallOp(loc, "amdgcn.ballot", ballotTy, truePred);

    if (builtinId == AMDGPU::BI__builtin_amdgcn_read_exec_hi)
      result = builder.createShiftRight(loc, result, 32);
    return builder.createIntCast(result, convertType(expr->getType()));
  }
  case AMDGPU::BI__builtin_amdgcn_image_bvh_intersect_ray:
  case AMDGPU::BI__builtin_amdgcn_image_bvh_intersect_ray_h:
  case AMDGPU::BI__builtin_amdgcn_image_bvh_intersect_ray_l:
  case AMDGPU::BI__builtin_amdgcn_image_bvh_intersect_ray_lh: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_image_bvh8_intersect_ray:
  case AMDGPU::BI__builtin_amdgcn_image_bvh_dual_intersect_ray: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_ds_bvh_stack_rtn:
  case AMDGPU::BI__builtin_amdgcn_ds_bvh_stack_push4_pop1_rtn:
  case AMDGPU::BI__builtin_amdgcn_ds_bvh_stack_push8_pop1_rtn:
  case AMDGPU::BI__builtin_amdgcn_ds_bvh_stack_push8_pop2_rtn: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_image_load_1d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_1d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.load.1d", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_1darray_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_1darray_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.load.1darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_2d_f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_2d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_2d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.load.2d", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_2darray_f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_2darray_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_2darray_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.load.2darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_3d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_3d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.load.3d", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_cube_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_cube_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.load.cube", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_1d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_1d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.load.mip.1d", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_1darray_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_1darray_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.load.mip.1darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_2d_f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_2d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_2d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.load.mip.2d", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_2darray_f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_2darray_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_2darray_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.load.mip.2darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_3d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_3d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.load.mip.3d", false);
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_cube_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_load_mip_cube_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.load.mip.cube", false);
  case AMDGPU::BI__builtin_amdgcn_image_store_1d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_1d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.store.1d", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_1darray_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_1darray_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.store.1darray", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_2d_f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_2d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_2d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.store.2d", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_2darray_f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_2darray_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_2darray_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.store.2darray", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_3d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_3d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.store.3d", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_cube_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_cube_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.store.cube", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_1d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_1d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.store.mip.1d", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_1darray_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_1darray_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.store.mip.1darray", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_2d_f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_2d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_2d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.store.mip.2d", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_2darray_f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_2darray_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_2darray_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.store.mip.2darray", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_3d_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_3d_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.store.mip.3d", true);
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_cube_v4f32_i32:
  case AMDGPU::BI__builtin_amdgcn_image_store_mip_cube_v4f16_i32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.store.mip.cube", true);
  case AMDGPU::BI__builtin_amdgcn_image_sample_1d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_1d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.sample.1d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_1darray_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_1darray_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.1darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_2d_f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_2d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_2d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.sample.2d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_2darray_f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_2darray_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_2darray_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.2darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_3d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_3d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(*this, expr,
                                               "amdgcn.image.sample.3d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_cube_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_cube_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.cube", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_1d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_1d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.lz.1d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_1d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_1d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.l.1d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_1d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_1d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.d.1d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_2d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_2d_v4f16_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_2d_f32_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.lz.2d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_2d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_2d_v4f16_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_2d_f32_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.l.2d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_2d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_2d_v4f16_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_2d_f32_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.d.2d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_3d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_3d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.lz.3d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_3d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_3d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.l.3d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_3d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_3d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.d.3d", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_cube_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_cube_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.lz.cube", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_cube_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_cube_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.l.cube", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_1darray_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_1darray_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.lz.1darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_1darray_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_1darray_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.l.1darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_1darray_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_1darray_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.d.1darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_2darray_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_2darray_v4f16_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_lz_2darray_f32_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.lz.2darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_2darray_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_2darray_v4f16_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_l_2darray_f32_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.l.2darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_2darray_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_2darray_v4f16_f32:
  case AMDGPU::BI__builtin_amdgcn_image_sample_d_2darray_f32_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.sample.d.2darray", false);
  case AMDGPU::BI__builtin_amdgcn_image_gather4_lz_2d_v4f32_f32:
  case AMDGPU::BI__builtin_amdgcn_image_gather4_lz_2d_v4f16_f32:
    return emitAMDGCNImageOverloadedReturnType(
        *this, expr, "amdgcn.image.gather4.lz.2d", false);
  case AMDGPU::BI__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4:
  case AMDGPU::BI__builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_wmma_bf16_16x16x16_bf16_w32:
  case AMDGPU::BI__builtin_amdgcn_wmma_bf16_16x16x16_bf16_tied_w32:
  case AMDGPU::BI__builtin_amdgcn_wmma_bf16_16x16x16_bf16_w64:
  case AMDGPU::BI__builtin_amdgcn_wmma_bf16_16x16x16_bf16_tied_w64:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x16_f16_w32:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x16_f16_tied_w32:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x16_f16_w64:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x16_f16_tied_w64:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_bf16_w64:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_f16_w32:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_f16_w64:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x16_iu4_w64:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x16_iu8_w64:
  case AMDGPU::BI__builtin_amdgcn_wmma_bf16_16x16x16_bf16_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_bf16_16x16x16_bf16_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x16_f16_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_bf16_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_f16_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x16_iu4_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_bf8_bf8_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x16_bf8_bf8_w64_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x32_iu4_w64_gfx12: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_f16_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_f16_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_bf16_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_bf16_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f16_16x16x32_f16_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f16_16x16x32_f16_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_bf16_16x16x32_bf16_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_bf16_16x16x32_bf16_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_i32_16x16x32_iu8_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_i32_16x16x32_iu4_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_i32_16x16x32_iu4_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_i32_16x16x64_iu4_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_fp8_bf8_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_fp8_bf8_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_bf8_fp8_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_bf8_fp8_w64:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_bf8_bf8_w32:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x32_bf8_bf8_w64: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x4_f32:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x32_bf16:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x32_f16:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x32_f16:
  case AMDGPU::BI__builtin_amdgcn_wmma_bf16_16x16x32_bf16:
  case AMDGPU::BI__builtin_amdgcn_wmma_bf16f32_16x16x32_bf16:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x64_fp8_fp8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x64_fp8_bf8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x64_bf8_fp8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x64_bf8_bf8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x64_fp8_fp8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x64_fp8_bf8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x64_bf8_fp8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x64_bf8_bf8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x128_fp8_fp8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x128_fp8_bf8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x128_bf8_fp8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f16_16x16x128_bf8_bf8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x128_fp8_fp8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x128_fp8_bf8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x128_bf8_fp8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x128_bf8_bf8:
  case AMDGPU::BI__builtin_amdgcn_wmma_i32_16x16x64_iu8:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_16x16x128_f8f6f4:
  case AMDGPU::BI__builtin_amdgcn_wmma_f32_32x16x128_f4:
  case AMDGPU::BI__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4:
  case AMDGPU::BI__builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4:
  case AMDGPU::BI__builtin_amdgcn_wmma_scale_f32_32x16x128_f4:
  case AMDGPU::BI__builtin_amdgcn_wmma_scale16_f32_32x16x128_f4: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x64_f16:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x64_bf16:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f16_16x16x64_f16:
  case AMDGPU::BI__builtin_amdgcn_swmmac_bf16_16x16x64_bf16:
  case AMDGPU::BI__builtin_amdgcn_swmmac_bf16f32_16x16x64_bf16:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x128_fp8_fp8:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x128_fp8_bf8:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x128_bf8_fp8:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f32_16x16x128_bf8_bf8:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f16_16x16x128_fp8_fp8:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f16_16x16x128_fp8_bf8:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f16_16x16x128_bf8_fp8:
  case AMDGPU::BI__builtin_amdgcn_swmmac_f16_16x16x128_bf8_bf8:
  case AMDGPU::BI__builtin_amdgcn_swmmac_i32_16x16x128_iu8: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  // amdgcn workgroup size
  case AMDGPU::BI__builtin_amdgcn_workgroup_size_x:
    return emitAMDGPUWorkGroupSize(*this, getLoc(expr->getExprLoc()), 0);
  case AMDGPU::BI__builtin_amdgcn_workgroup_size_y:
    return emitAMDGPUWorkGroupSize(*this, getLoc(expr->getExprLoc()), 1);
  case AMDGPU::BI__builtin_amdgcn_workgroup_size_z:
    return emitAMDGPUWorkGroupSize(*this, getLoc(expr->getExprLoc()), 2);
  // amdgcn grid size
  case AMDGPU::BI__builtin_amdgcn_grid_size_x:
    return emitAMDGPUGridSize(*this, getLoc(expr->getExprLoc()), 0);
  case AMDGPU::BI__builtin_amdgcn_grid_size_y:
    return emitAMDGPUGridSize(*this, getLoc(expr->getExprLoc()), 1);
  case AMDGPU::BI__builtin_amdgcn_grid_size_z:
    return emitAMDGPUGridSize(*this, getLoc(expr->getExprLoc()), 2);
  case AMDGPU::BI__builtin_amdgcn_alignbit: {
    mlir::Value arg0 = emitScalarExpr(expr->getArg(0));
    mlir::Value arg1 = emitScalarExpr(expr->getArg(1));
    mlir::Value arg2 = emitScalarExpr(expr->getArg(2));
    mlir::Location loc = getLoc(expr->getExprLoc());
    mlir::Type ty = convertType(expr->getType());
    return cir::FshrOp::create(builder, loc, ty, arg0, arg1, arg2).getResult();
  }
  case AMDGPU::BI__builtin_amdgcn_fence: {
    // Like __atomic_thread_fence, emit nothing for a relaxed or invalid order.
    cir::MemOrder order = decodeAtomicOrder(expr->getArg(0), getContext());
    if (order == cir::MemOrder::Relaxed)
      return mlir::Value{};
    // The scope uses AMDGPU spelling on every target, like mapScopeToSPIRV.
    const llvm::Triple &triple = getTarget().getTriple();
    std::optional<std::pair<llvm::AtomicScope, bool>> parsed;
    if (std::optional<std::string> name =
            expr->getArg(1)->tryEvaluateString(getContext())) {
      parsed = llvm::parseAMDGPUAtomicScopeIRString(*name);
      if (!parsed && triple.isSPIRV())
        parsed = llvm::parseAtomicScopeIRString(triple, *name);
    }
    // SPIR-V drops one-as, AMDGPU needs a CIR sync scope for it.
    if (!parsed || (parsed->second && !triple.isSPIRV())) {
      cgm.errorNYI(expr->getSourceRange(), "__builtin_amdgcn_fence scope");
      return mlir::Value{};
    }
    // Sorted and unique, like MMRAMetadata::appendTags.
    llvm::SmallVector<std::string> addrSpaces;
    addrSpaces.reserve(expr->getNumArgs() - 2);
    for (unsigned i = 2; i < expr->getNumArgs(); ++i) {
      if (std::optional<std::string> as =
              expr->getArg(i)->tryEvaluateString(getContext()))
        addrSpaces.push_back(std::move(*as));
      else
        cgm.error(expr->getExprLoc(),
                  "expected an address space name as a string literal");
    }
    llvm::sort(addrSpaces);
    addrSpaces.erase(llvm::unique(addrSpaces), addrSpaces.end());
    llvm::SmallVector<mlir::Attribute> mmras;
    mmras.reserve(addrSpaces.size());
    for (const std::string &as : addrSpaces)
      mmras.push_back(mlir::LLVM::MMRATagAttr::get(
          &getMLIRContext(), "amdgpu-synchronize-as", as));

    auto fence = cir::AtomicFenceOp::create(
        builder, getLoc(expr->getExprLoc()), order,
        cir::SyncScopeKindAttr::get(&getMLIRContext(),
                                    convertAtomicScopeToCIR(parsed->first)));
    if (!mmras.empty())
      fence->setAttr(mlir::LLVM::LLVMDialect::getMmraAttrName(),
                     mmras.size() == 1 ? mmras.front()
                                       : builder.getArrayAttr(mmras));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_atomic_inc32:
  case AMDGPU::BI__builtin_amdgcn_atomic_inc64:
    return emitAMDGPUAtomicRMW(*this, expr, cir::AtomicFetchKind::UIncWrap,
                               /*hasVolatileArg=*/false);
  case AMDGPU::BI__builtin_amdgcn_atomic_dec32:
  case AMDGPU::BI__builtin_amdgcn_atomic_dec64:
    return emitAMDGPUAtomicRMW(*this, expr, cir::AtomicFetchKind::UDecWrap,
                               /*hasVolatileArg=*/false);
  case AMDGPU::BI__builtin_amdgcn_ds_atomic_fadd_f64:
  case AMDGPU::BI__builtin_amdgcn_ds_atomic_fadd_f32:
  case AMDGPU::BI__builtin_amdgcn_global_atomic_fadd_f32:
  case AMDGPU::BI__builtin_amdgcn_global_atomic_fadd_f64:
  case AMDGPU::BI__builtin_amdgcn_flat_atomic_fadd_f32:
  case AMDGPU::BI__builtin_amdgcn_flat_atomic_fadd_f64:
  case AMDGPU::BI__builtin_amdgcn_ds_atomic_fadd_v2f16:
  case AMDGPU::BI__builtin_amdgcn_ds_atomic_fadd_v2bf16:
  case AMDGPU::BI__builtin_amdgcn_global_atomic_fadd_v2f16:
  case AMDGPU::BI__builtin_amdgcn_flat_atomic_fadd_v2f16:
  case AMDGPU::BI__builtin_amdgcn_global_atomic_fadd_v2bf16:
  case AMDGPU::BI__builtin_amdgcn_flat_atomic_fadd_v2bf16:
    return emitAMDGPUAtomicRMW(*this, expr, cir::AtomicFetchKind::Add,
                               /*hasVolatileArg=*/false);
  case AMDGPU::BI__builtin_amdgcn_global_atomic_fmin_f64:
  case AMDGPU::BI__builtin_amdgcn_flat_atomic_fmin_f64:
    return emitAMDGPUAtomicRMW(*this, expr, cir::AtomicFetchKind::Min,
                               /*hasVolatileArg=*/false);
  case AMDGPU::BI__builtin_amdgcn_global_atomic_fmax_f64:
  case AMDGPU::BI__builtin_amdgcn_flat_atomic_fmax_f64:
    return emitAMDGPUAtomicRMW(*this, expr, cir::AtomicFetchKind::Max,
                               /*hasVolatileArg=*/false);
  // The ds_ float forms are the same operations with the volatile flag spelled
  // out as an argument.
  case AMDGPU::BI__builtin_amdgcn_ds_faddf:
    return emitAMDGPUAtomicRMW(*this, expr, cir::AtomicFetchKind::Add,
                               /*hasVolatileArg=*/true);
  case AMDGPU::BI__builtin_amdgcn_ds_fminf:
    return emitAMDGPUAtomicRMW(*this, expr, cir::AtomicFetchKind::Min,
                               /*hasVolatileArg=*/true);
  case AMDGPU::BI__builtin_amdgcn_ds_fmaxf:
    return emitAMDGPUAtomicRMW(*this, expr, cir::AtomicFetchKind::Max,
                               /*hasVolatileArg=*/true);
  case AMDGPU::BI__builtin_amdgcn_s_sendmsg_rtn:
  case AMDGPU::BI__builtin_amdgcn_s_sendmsg_rtnl:
    return emitBuiltinWithOneOverloadedType<1>(expr, "amdgcn.s.sendmsg.rtn",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_permlane16_swap:
  case AMDGPU::BI__builtin_amdgcn_permlane32_swap: {
    // The intrinsic returns a pair, the builtin returns a vector.
    mlir::Location loc = getLoc(expr->getExprLoc());
    llvm::SmallVector<mlir::Value, 4> args;
    for (const Expr *arg : expr->arguments())
      args.push_back(emitScalarExpr(arg));

    mlir::Type eltTy = args[0].getType();
    mlir::Type resMembers[] = {eltTy, eltTy};
    cir::RecordType resTy =
        builder.getAnonRecordTy(resMembers, /*packed=*/false,
                                cir::RecordType::getAllDataKinds(resMembers));
    llvm::StringRef intrinsicName =
        builtinId == AMDGPU::BI__builtin_amdgcn_permlane16_swap
            ? "amdgcn.permlane16.swap"
            : "amdgcn.permlane32.swap";
    mlir::Value pair =
        cir::LLVMIntrinsicCallOp::create(
            builder, loc, builder.getStringAttr(intrinsicName), resTy, args)
            .getResult();

    mlir::Value elts[] = {
        cir::ExtractMemberOp::create(builder, loc, eltTy, pair, 0),
        cir::ExtractMemberOp::create(builder, loc, eltTy, pair, 1)};
    return cir::VecCreateOp::create(builder, loc, convertType(expr->getType()),
                                    elts);
  }
  case AMDGPU::BI__builtin_amdgcn_bitop3_b32:
  case AMDGPU::BI__builtin_amdgcn_bitop3_b16:
    return emitBuiltinWithOneOverloadedType<4>(expr, "amdgcn.bitop3")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_make_buffer_rsrc:
    return emitBuiltinWithOneOverloadedType<4>(expr, "amdgcn.make.buffer.rsrc",
                                               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_store_b8:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_store_b16:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_store_b32:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_store_b64:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_store_b96:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_store_b128: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_store_format_v4f32:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_store_format_v4f16:
    return emitBuiltinWithOneOverloadedType<5>(
               expr, "amdgcn.raw.ptr.buffer.store.format",
               cir::VoidType::get(builder.getContext()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_load_format_v4f32:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_load_format_v4f16:
    return emitBuiltinWithOneOverloadedType<4>(
               expr, "amdgcn.raw.ptr.buffer.load.format",
               convertType(expr->getType()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_load_b8:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_load_b16:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_load_b32:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_load_b64:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_load_b96:
  case AMDGPU::BI__builtin_amdgcn_raw_buffer_load_b128: {
    cgm.errorNYI(expr->getSourceRange(),
                 std::string("unimplemented AMDGPU builtin call: ") +
                     getContext().BuiltinInfo.getName(builtinId));
    return mlir::Value{};
  }
  case AMDGPU::BI__builtin_amdgcn_raw_ptr_buffer_atomic_add_i32:
    return emitBuiltinWithOneOverloadedType<5>(
               expr, "amdgcn.raw.ptr.buffer.atomic.add")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_raw_ptr_buffer_atomic_fadd_f32:
  case AMDGPU::BI__builtin_amdgcn_raw_ptr_buffer_atomic_fadd_f64:
  case AMDGPU::BI__builtin_amdgcn_raw_ptr_buffer_atomic_fadd_v2f16:
    return emitBuiltinWithOneOverloadedType<5>(
               expr, "amdgcn.raw.ptr.buffer.atomic.fadd")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_raw_ptr_buffer_atomic_fmin_f32:
  case AMDGPU::BI__builtin_amdgcn_raw_ptr_buffer_atomic_fmin_f64:
    return emitBuiltinWithOneOverloadedType<5>(
               expr, "amdgcn.raw.ptr.buffer.atomic.fmin")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_raw_ptr_buffer_atomic_fmax_f32:
  case AMDGPU::BI__builtin_amdgcn_raw_ptr_buffer_atomic_fmax_f64:
    return emitBuiltinWithOneOverloadedType<5>(
               expr, "amdgcn.raw.ptr.buffer.atomic.fmax")
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_s_prefetch_data:
    return emitBuiltinWithOneOverloadedType<2>(
               expr, "amdgcn.s.prefetch.data",
               cir::VoidType::get(builder.getContext()))
        .getValue();
  case AMDGPU::BI__builtin_amdgcn_s_prefetch_inst:
    return emitBuiltinWithOneOverloadedType<2>(
               expr, "amdgcn.s.prefetch.inst",
               cir::VoidType::get(builder.getContext()))
        .getValue();
  case Builtin::BIlogbf:
  case Builtin::BI__builtin_logbf:
    return emitLogbBuiltin(*this, expr, llvm::APFloat::IEEEsingle());
  case Builtin::BIlogb:
  case Builtin::BI__builtin_logb:
    return emitLogbBuiltin(*this, expr, llvm::APFloat::IEEEdouble());
  case Builtin::BIscalbnf:
  case Builtin::BI__builtin_scalbnf:
  case Builtin::BIscalbn:
  case Builtin::BI__builtin_scalbn: {
    return emitBinaryExpMaybeConstrainedFPBuiltin(
        *this, expr, "ldexp", "experimental.constrained.ldexp");
  }
  default:
    return std::nullopt;
  }
}
