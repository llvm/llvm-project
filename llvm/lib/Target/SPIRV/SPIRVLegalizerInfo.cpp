//===- SPIRVLegalizerInfo.cpp --- SPIR-V Legalization Rules ------*- C++ -*-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the targeting of the Machinelegalizer class for SPIR-V.
//
//===----------------------------------------------------------------------===//

#include "SPIRVLegalizerInfo.h"
#include "SPIRV.h"
#include "SPIRVGlobalRegistry.h"
#include "SPIRVSubtarget.h"
#include "SPIRVUtils.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/CodeGen/GlobalISel/GenericMachineInstrs.h"
#include "llvm/CodeGen/GlobalISel/LegalizerHelper.h"
#include "llvm/CodeGen/GlobalISel/MachineIRBuilder.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SPIRVAddrSpace.h"

using namespace llvm;
using namespace llvm::LegalizeActions;
using namespace llvm::LegalityPredicates;

#define DEBUG_TYPE "spirv-legalizer"

LegalityPredicate typeOfExtendedScalars(unsigned TypeIdx, bool IsExtendedInts) {
  return [IsExtendedInts, TypeIdx](const LegalityQuery &Query) {
    const LLT Ty = Query.Types[TypeIdx];
    return IsExtendedInts && Ty.isValid() && Ty.isScalar();
  };
}

LegalityPredicate typeOfLongVectors(unsigned TypeIdx, bool IsLongVecs) {
  return [TypeIdx, IsLongVecs](const LegalityQuery &Query) {
    const LLT Ty = Query.Types[TypeIdx];
    return IsLongVecs && Ty.isValid() && Ty.isVector();
  };
}

SPIRVLegalizerInfo::SPIRVLegalizerInfo(const SPIRVSubtarget &ST) {
  using namespace TargetOpcode;

  this->ST = &ST;
  GR = ST.getSPIRVGlobalRegistry();

  const LLT s1 = LLT::scalar(1);
  const LLT s8 = LLT::scalar(8);
  const LLT s16 = LLT::scalar(16);
  const LLT s32 = LLT::scalar(32);
  const LLT s64 = LLT::scalar(64);
  const LLT s128 = LLT::scalar(128);

  const LLT v16s64 = LLT::fixed_vector(16, 64);
  const LLT v16s32 = LLT::fixed_vector(16, 32);
  const LLT v16s16 = LLT::fixed_vector(16, 16);
  const LLT v16s8 = LLT::fixed_vector(16, 8);
  const LLT v16s1 = LLT::fixed_vector(16, 1);

  const LLT v8s64 = LLT::fixed_vector(8, 64);
  const LLT v8s32 = LLT::fixed_vector(8, 32);
  const LLT v8s16 = LLT::fixed_vector(8, 16);
  const LLT v8s8 = LLT::fixed_vector(8, 8);
  const LLT v8s1 = LLT::fixed_vector(8, 1);

  const LLT v4s64 = LLT::fixed_vector(4, 64);
  const LLT v4s32 = LLT::fixed_vector(4, 32);
  const LLT v4s16 = LLT::fixed_vector(4, 16);
  const LLT v4s8 = LLT::fixed_vector(4, 8);
  const LLT v4s1 = LLT::fixed_vector(4, 1);

  const LLT v3s64 = LLT::fixed_vector(3, 64);
  const LLT v3s32 = LLT::fixed_vector(3, 32);
  const LLT v3s16 = LLT::fixed_vector(3, 16);
  const LLT v3s8 = LLT::fixed_vector(3, 8);
  const LLT v3s1 = LLT::fixed_vector(3, 1);

  const LLT v2s64 = LLT::fixed_vector(2, 64);
  const LLT v2s32 = LLT::fixed_vector(2, 32);
  const LLT v2s16 = LLT::fixed_vector(2, 16);
  const LLT v2s8 = LLT::fixed_vector(2, 8);
  const LLT v2s1 = LLT::fixed_vector(2, 1);

  const unsigned PSize = ST.getPointerSize();
  const LLT p0 = LLT::pointer(SPIRVAS::Function, PSize);
  const LLT p1 = LLT::pointer(SPIRVAS::CrossWorkgroup, PSize);
  const LLT p2 = LLT::pointer(SPIRVAS::UniformConstant, PSize);
  const LLT p3 = LLT::pointer(SPIRVAS::Workgroup, PSize);
  const LLT p4 = LLT::pointer(SPIRVAS::Generic, PSize);
  const LLT p5 = LLT::pointer(SPIRVAS::DeviceOnlyINTEL, PSize);
  const LLT p6 = LLT::pointer(SPIRVAS::HostOnlyINTEL, PSize);
  const LLT p7 = LLT::pointer(SPIRVAS::Input, PSize);
  const LLT p8 = LLT::pointer(SPIRVAS::Output, PSize);
  const LLT p9 = LLT::pointer(SPIRVAS::CodeSectionINTEL, PSize);
  const LLT p10 = LLT::pointer(SPIRVAS::Private, PSize);
  const LLT p11 = LLT::pointer(SPIRVAS::StorageBuffer, PSize);
  const LLT p12 = LLT::pointer(SPIRVAS::Uniform, PSize);
  const LLT p13 = LLT::pointer(SPIRVAS::PushConstant, PSize);

  // TODO: remove copy-pasting here by using concatenation in some way.
  auto allPtrsScalarsAndVectors = {
      p0,    p1,    p2,    p3,    p4,    p5,    p6,     p7,     p8,
      p9,    p10,   p11,   p12,   p13,   s1,    s8,     s16,    s32,
      s64,   s128,  v2s1,  v2s8,  v2s16, v2s32, v2s64,  v3s1,   v3s8,
      v3s16, v3s32, v3s64, v4s1,  v4s8,  v4s16, v4s32,  v4s64,  v8s1,
      v8s8,  v8s16, v8s32, v8s64, v16s1, v16s8, v16s16, v16s32, v16s64};

  auto allVectors = {v2s1,  v2s8,   v2s16,  v2s32, v2s64, v3s1,  v3s8,
                     v3s16, v3s32,  v3s64,  v4s1,  v4s8,  v4s16, v4s32,
                     v4s64, v8s1,   v8s8,   v8s16, v8s32, v8s64, v16s1,
                     v16s8, v16s16, v16s32, v16s64};

  auto allShaderVectors = {v2s1, v2s8, v2s16, v2s32, v2s64,
                           v3s1, v3s8, v3s16, v3s32, v3s64,
                           v4s1, v4s8, v4s16, v4s32, v4s64};

  auto allScalars = {s1, s8, s16, s32, s64};

  auto allScalarsAndVectors = {
      s1,    s8,    s16,   s32,   s64,    s128,   v2s1,  v2s8,
      v2s16, v2s32, v2s64, v3s1,  v3s8,   v3s16,  v3s32, v3s64,
      v4s1,  v4s8,  v4s16, v4s32, v4s64,  v8s1,   v8s8,  v8s16,
      v8s32, v8s64, v16s1, v16s8, v16s16, v16s32, v16s64};

  auto allShaderScalarsAndVectors = {
      s1,   s8,   s16,   s32,   s64,   s128, v2s1, v2s8,  v2s16, v2s32, v2s64,
      v3s1, v3s8, v3s16, v3s32, v3s64, v4s1, v4s8, v4s16, v4s32, v4s64};

  auto &allowedScalarsAndVectors =
      ST.isShader() ? allShaderScalarsAndVectors : allScalarsAndVectors;

  auto allIntScalarsAndVectors = {
      s8,    s16,   s32,   s64,   s128,   v2s8,   v2s16, v2s32, v2s64,
      v3s8,  v3s16, v3s32, v3s64, v4s8,   v4s16,  v4s32, v4s64, v8s8,
      v8s16, v8s32, v8s64, v16s8, v16s16, v16s32, v16s64};

  auto allBoolScalarsAndVectors = {s1, v2s1, v3s1, v4s1, v8s1, v16s1};
  auto allBoolVectors = {v2s1, v3s1, v4s1, v8s1, v16s1};

  auto allIntScalars = {s8, s16, s32, s64, s128};

  auto allShaderIntVectors = {v2s8,  v2s16, v2s32, v2s64, v3s8,  v3s16,
                              v3s32, v3s64, v4s8,  v4s16, v4s32, v4s64};

  auto allIntVectors = {v2s8,  v2s16, v2s32, v2s64,  v3s8,   v3s16, v3s32,
                        v3s64, v4s8,  v4s16, v4s32,  v4s64,  v8s8,  v8s16,
                        v8s32, v8s64, v16s8, v16s16, v16s32, v16s64};

  auto &allowedIntVectorTypes =
      ST.isShader() ? allShaderIntVectors : allIntVectors;

  auto allFloatScalarsAndF16Vector2AndVector4s = {s16, s32, s64, v2s16, v4s16};

  auto allFloatScalars = {s16, s32, s64};

  auto allFloatScalarsAndVectors = {
      s16,   s32,   s64,   v2s16, v2s32, v2s64, v3s16,  v3s32,  v3s64,
      v4s16, v4s32, v4s64, v8s16, v8s32, v8s64, v16s16, v16s32, v16s64};

  auto allShaderFloatVectors = {v2s16, v2s32, v2s64, v3s16, v3s32,
                                v3s64, v4s16, v4s32, v4s64};

  auto allFloatVectors = {v2s16, v2s32, v2s64,  v3s16,  v3s32,
                          v3s64, v4s16, v4s32,  v4s64,  v8s16,
                          v8s32, v8s64, v16s16, v16s32, v16s64};

  auto &allowedFloatVectorTypes =
      ST.isShader() ? allShaderFloatVectors : allFloatVectors;

  auto allFloatAndIntScalarsAndPtrs = {s8, s16, s32, s64, p0,  p1,
                                       p2, p3,  p4,  p5,  p6,  p7,
                                       p8, p9,  p10, p11, p12, p13};

  auto allPtrs = {p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13};

  auto &allowedVectorTypes = ST.isShader() ? allShaderVectors : allVectors;

  bool HasArbitraryPrecisionInts = ST.canUseExtension(
      SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers);
  bool IsExtendedInts =
      HasArbitraryPrecisionInts ||
      ST.canUseExtension(SPIRV::Extension::SPV_KHR_bit_instructions) ||
      ST.canUseExtension(SPIRV::Extension::SPV_INTEL_int4);
  bool IsLongVecs = ST.canUseExtension(SPIRV::Extension::SPV_EXT_long_vector);
  // True when operand 0 is a scalar integer wider than 64 bits (notably i128)
  // and the SPV_ALTERA_arbitrary_precision_integers extension is NOT enabled. Such
  // scalars narrow to i64 pairs; when the extension IS enabled the wide type is handled
  // by the extension path (OpTypeInt 128) and must not be narrowed. Queries the subtarget
  // at runtime (not a captured bool) because --spirv-ext is applied after the legalizer is
  // constructed, matching how ExtendedIntScalarsAndVectors resolves the extension.
  auto NarrowI128ToI64 = [&ST](const LegalityQuery &Q) {
    if (ST.canUseExtension(
            SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers))
      return false;
    const LLT Ty = Q.Types[0];
    return Ty.isScalar() && !Ty.isPointer() && Ty.getScalarSizeInBits() > 64;
  };
  auto ExtendedIntScalarsAndVectors =
      [IsExtendedInts](const LegalityQuery &Query) {
        const LLT Ty = Query.Types[0];
        return IsExtendedInts && Ty.isValid() &&
               !Ty.isPointerOrPointerVector() && Ty.getScalarSizeInBits() > 1;
      };
  auto ExtendedScalarsAndVectorsProduct = [IsExtendedInts](
                                              const LegalityQuery &Query) {
    const LLT Ty1 = Query.Types[0], Ty2 = Query.Types[1];
    return IsExtendedInts && Ty1.isValid() && Ty2.isValid() &&
           !Ty1.isPointerOrPointerVector() && !Ty2.isPointerOrPointerVector();
  };
  auto ExtendedPtrsScalarsAndVectors =
      [IsExtendedInts](const LegalityQuery &Query) {
        const LLT Ty = Query.Types[0];
        return IsExtendedInts && Ty.isValid();
      };

  // The universal validation rules in the SPIR-V specification state that
  // vector sizes are typically limited to 2, 3, or 4. However, larger vector
  // sizes (8 and 16) are enabled when the Kernel capability is present. For
  // shader execution models, vector sizes are strictly limited to 4. In
  // non-shader contexts, vector sizes of 8 and 16 are also permitted, but
  // arbitrary sizes (e.g., 6 or 11) are not.
  uint32_t MaxVectorSize = ST.isShader() ? 4 : 16;
  LLVM_DEBUG(dbgs() << "MaxVectorSize: " << MaxVectorSize << "\n");

  for (auto Opc : getTypeFoldingSupportedOpcodes()) {
    switch (Opc) {
    case G_EXTRACT_VECTOR_ELT:
    case G_UREM:
    case G_SREM:
    case G_UDIV:
    case G_SDIV:
    case G_FREM:
    case G_SELECT:
      break;
    default:
      getActionDefinitionsBuilder(Opc)
          .customFor(allScalars)
          .customFor(allowedVectorTypes)
          .customIf(typeOfLongVectors(0, IsLongVecs))
          .moreElementsToNextPow2(0)
          .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                           LegalizeMutations::changeElementCountTo(
                               0, ElementCount::getFixed(MaxVectorSize)))
          .narrowScalarIf(NarrowI128ToI64,
                          LegalizeMutations::changeTo(0, LLT::scalar(64)))
          .custom();
      break;
    }
  }

  getActionDefinitionsBuilder({G_UREM, G_SREM, G_SDIV, G_UDIV, G_FREM})
      .customFor(allScalars)
      .customFor(allowedVectorTypes)
      .customIf(typeOfLongVectors(0, IsLongVecs))
      .scalarizeIf(numElementsNotPow2(0), 0)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .custom();

  getActionDefinitionsBuilder(G_SELECT)
      .customFor(allScalars)
      .customFor(allowedVectorTypes)
      .customIf(typeOfLongVectors(0, IsLongVecs))
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .custom();

  // OpenCL.std fma only accepts 2, 3, 4, 8 or 16 components.
  bool IsLongVecFma =
      IsLongVecs && (!ST.canUseExtInstSet(SPIRV::InstructionSet::OpenCL_std) ||
                     ST.canUseExtension(SPIRV::Extension::SPV_KHR_fma));
  getActionDefinitionsBuilder({G_FMA, G_STRICT_FMA})
      .legalFor(allScalars)
      .legalFor(allowedVectorTypes)
      .legalIf(typeOfLongVectors(0, IsLongVecFma))
      .moreElementsToNextPow2(0)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .alwaysLegal();

  getActionDefinitionsBuilder(G_INTRINSIC_W_SIDE_EFFECTS).custom();

  getActionDefinitionsBuilder(G_SHUFFLE_VECTOR)
      .legalForCartesianProduct(allowedVectorTypes, allowedVectorTypes)
      .legalIf(typeOfLongVectors(0, IsLongVecs))
      .legalIf(typeOfLongVectors(1, IsLongVecs))
      .moreElementsToNextPow2(0)
      .lowerIf(vectorElementCountIsGreaterThan(0, MaxVectorSize))
      .moreElementsToNextPow2(1)
      .lowerIf(vectorElementCountIsGreaterThan(1, MaxVectorSize));

  getActionDefinitionsBuilder(G_EXTRACT_VECTOR_ELT)
      .customIf(typeOfLongVectors(1, IsLongVecs))
      .moreElementsToNextPow2(1)
      .fewerElementsIf(vectorElementCountIsGreaterThan(1, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           1, ElementCount::getFixed(MaxVectorSize)))
      .custom();

  getActionDefinitionsBuilder(G_INSERT_VECTOR_ELT)
      .customIf(typeOfLongVectors(0, IsLongVecs))
      .moreElementsToNextPow2(0)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .custom();

  // Illegal G_UNMERGE_VALUES instructions should be handled
  // during the combine phase.
  getActionDefinitionsBuilder(G_BUILD_VECTOR)
      .legalIf(typeOfLongVectors(0, IsLongVecs))
      .legalIf(vectorElementCountIsLessThanOrEqualTo(0, MaxVectorSize))
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)));

  // When entering the legalizer, there should be no G_BITCAST instructions.
  // They should all be calls to the `spv_bitcast` intrinsic. The call to
  // the intrinsic will be converted to a G_BITCAST during legalization if
  // the vectors are not legal. After using the rules to legalize a G_BITCAST,
  // we turn it back into a call to the intrinsic with a custom rule to avoid
  // potential machine verifier failures.
  getActionDefinitionsBuilder(G_BITCAST)
      .customIf(typeOfLongVectors(0, IsLongVecs))
      .customIf([&ST](const LegalityQuery &Query) {
        return !needsVectorLegalization(Query.Types[0], ST) &&
               !needsVectorLegalization(Query.Types[1], ST);
      })
      .moreElementsToNextPow2(0)
      .moreElementsToNextPow2(1)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .lowerIf(vectorElementCountIsGreaterThan(1, MaxVectorSize))
      .custom();

  // If the result is still illegal, the combiner should be able to remove it.
  getActionDefinitionsBuilder(G_CONCAT_VECTORS)
      .legalForCartesianProduct(allowedVectorTypes, allowedVectorTypes)
      .legalIf(LegalityPredicates::any(typeOfLongVectors(0, IsLongVecs),
                                       typeOfLongVectors(1, IsLongVecs)));

  getActionDefinitionsBuilder(G_SPLAT_VECTOR)
      .legalFor(allowedVectorTypes)
      .legalIf(typeOfLongVectors(0, IsLongVecs))
      .moreElementsToNextPow2(0)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementSizeTo(0, MaxVectorSize))
      .alwaysLegal();

  // Vector Reduction Operations
  getActionDefinitionsBuilder(
      {G_VECREDUCE_SMIN, G_VECREDUCE_SMAX, G_VECREDUCE_UMIN, G_VECREDUCE_UMAX,
       G_VECREDUCE_ADD, G_VECREDUCE_MUL, G_VECREDUCE_FMUL, G_VECREDUCE_FMIN,
       G_VECREDUCE_FMAX, G_VECREDUCE_FMINIMUM, G_VECREDUCE_FMAXIMUM,
       G_VECREDUCE_OR, G_VECREDUCE_AND, G_VECREDUCE_XOR})
      .legalFor(allowedVectorTypes)
      .legalIf(typeOfLongVectors(0, IsLongVecs))
      .scalarize(1)
      .lower();

  getActionDefinitionsBuilder({G_VECREDUCE_SEQ_FADD, G_VECREDUCE_SEQ_FMUL})
      .scalarize(2)
      .lower();

  getActionDefinitionsBuilder(G_MERGE_VALUES)
      // Scalar merge/unmerge pairs are legalization artifacts produced when
      // narrowing wider scalars. Keep scalar merges legal so the artifact
      // combiner or later passes can eliminate them.
      .legalIf([&ST](const LegalityQuery &Q) { return !ST.canUseExtension(SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers) && isScalar(0)(Q); })
      .legalIf(LegalityPredicates::any(typeOfLongVectors(0, IsLongVecs),
                                       typeOfLongVectors(1, IsLongVecs)));

  // Illegal G_UNMERGE_VALUES instructions should be handled
  // during the combine phase.
  getActionDefinitionsBuilder(G_UNMERGE_VALUES)
      .legalIf([&ST](const LegalityQuery &Q) { return !ST.canUseExtension(SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers) && isScalar(1)(Q); })
      .legalIf(LegalityPredicates::any(typeOfLongVectors(0, IsLongVecs),
                                       typeOfLongVectors(1, IsLongVecs)))
      .legalIf(vectorElementCountIsLessThanOrEqualTo(1, MaxVectorSize));

  getActionDefinitionsBuilder({G_MEMCPY, G_MEMCPY_INLINE, G_MEMMOVE})
      .unsupportedIf(LegalityPredicates::any(typeIs(0, p9), typeIs(1, p9)))
      .legalIf(all(typeInSet(0, allPtrs), typeInSet(1, allPtrs)));

  getActionDefinitionsBuilder(G_ADDRSPACE_CAST)
      .legalForCartesianProduct(allPtrs, allPtrs);

  // Should we be legalizing bad scalar sizes like s5 here instead
  // of handling them in the instruction selector?
  getActionDefinitionsBuilder({G_LOAD, G_STORE})
      .unsupportedIf(typeIs(1, p9))
      .legalForCartesianProduct(allowedVectorTypes, allPtrs)
      .legalForCartesianProduct(allPtrs, allPtrs)
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .legalIf(isScalar(0))
      .legalIf(typeOfLongVectors(0, IsLongVecs))
      .custom();

  getActionDefinitionsBuilder({G_SMIN, G_SMAX, G_UMIN, G_UMAX, G_ABS,
                               G_BITREVERSE, G_SADDSAT, G_UADDSAT, G_SSUBSAT,
                               G_USUBSAT})
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .legalFor(allIntScalars)
      .legalFor(allowedIntVectorTypes)
      .legalIf(ExtendedIntScalarsAndVectors)
      // LLVM i1 maps to OpTypeBool, not OpTypeInt.
      .scalarizeIf(typeInSet(0, allBoolVectors), 0)
      .minScalar(0, s32)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .moreElementsToNextPow2(0);

  // Lowering emits relational compares, which SPIR-V lacks for bool operands.
  getActionDefinitionsBuilder({G_SCMP, G_UCMP})
      .customIf(scalarOrEltNarrowerThan(1, 2))
      .lower();

  getActionDefinitionsBuilder({G_SSHLSAT, G_USHLSAT}).lower();

  getActionDefinitionsBuilder({G_FLDEXP, G_STRICT_FLDEXP})
      .legalForCartesianProduct(allFloatScalarsAndVectors,
                                allIntScalarsAndVectors);

  getActionDefinitionsBuilder({G_FPTOSI, G_FPTOUI})
      .legalForCartesianProduct(allIntScalarsAndVectors,
                                allFloatScalarsAndVectors)
      // LLVM i1 maps to OpTypeBool, not OpTypeInt.
      .widenScalarIf(typeInSet(0, allBoolScalarsAndVectors),
                     LegalizeMutations::changeElementTo(0, s32));

  getActionDefinitionsBuilder({G_FPTOSI_SAT, G_FPTOUI_SAT})
      .legalForCartesianProduct(allIntScalarsAndVectors,
                                allFloatScalarsAndVectors);

  getActionDefinitionsBuilder({G_SITOFP, G_UITOFP})
      .legalForCartesianProduct(allFloatScalarsAndVectors,
                                allScalarsAndVectors);

  getActionDefinitionsBuilder(G_CTPOP)
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .legalForCartesianProduct(allIntScalarsAndVectors)
      .legalIf(typeOfLongVectors(0, IsLongVecs))
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .scalarizeIf(
          all(numElementsNotPow2(0), vectorElementCountIsGreaterThan(0, 4)), 0)
      .legalIf(ExtendedScalarsAndVectorsProduct);

  getActionDefinitionsBuilder({G_TRUNC, G_ZEXT, G_SEXT, G_ANYEXT})
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .narrowScalarIf([&ST](const LegalityQuery &Q) {
                      if (ST.canUseExtension(
                              SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers))
                        return false;
                      const LLT Ty = Q.Types[1];
                      return Ty.isScalar() && !Ty.isPointer() &&
                             Ty.getScalarSizeInBits() > 64;
                    },
                      LegalizeMutations::changeTo(1, LLT::scalar(64)))
      .legalForCartesianProduct(allowedScalarsAndVectors)
      .legalIf(ExtendedScalarsAndVectorsProduct)
      .legalIf(typeOfLongVectors(0, IsLongVecs))
      .moreElementsToNextPow2(0)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)));

  getActionDefinitionsBuilder(G_SEXT_INREG)
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .lowerIf(typeOfLongVectors(0, IsLongVecs))
      .moreElementsToNextPow2(0)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .lower();

  getActionDefinitionsBuilder(G_PHI)
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .legalIf(typeOfLongVectors(0, IsLongVecs))
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .legalFor(allPtrsScalarsAndVectors)
      .legalIf(ExtendedPtrsScalarsAndVectors)
      .legalIf([](const LegalityQuery &Query) {
        return Query.Types[0].isPointerVector();
      })
      .moreElementsToNextPow2(0);

  getActionDefinitionsBuilder(G_BITCAST).legalIf(
      all(typeInSet(0, allPtrsScalarsAndVectors),
          typeInSet(1, allPtrsScalarsAndVectors)));

  getActionDefinitionsBuilder({G_IMPLICIT_DEF, G_FREEZE})
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .legalFor({s1, s128})
      .legalFor(allFloatAndIntScalarsAndPtrs)
      .legalFor(allowedVectorTypes)
      .legalIf([](const LegalityQuery &Query) {
        return Query.Types[0].isPointerVector();
      })
      .legalIf(typeOfLongVectors(0, IsLongVecs))
      .moreElementsToNextPow2(0)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)));

  getActionDefinitionsBuilder({G_STACKSAVE, G_STACKRESTORE}).alwaysLegal();

  getActionDefinitionsBuilder(G_INTTOPTR)
      .narrowScalarIf([&ST](const LegalityQuery &Q) {
                      if (ST.canUseExtension(
                              SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers))
                        return false;
                      const LLT Ty = Q.Types[1];
                      return Ty.isScalar() && !Ty.isPointer() &&
                             Ty.getScalarSizeInBits() > 64;
                    },
                      LegalizeMutations::changeTo(1, LLT::scalar(64)))
      .legalForCartesianProduct(allPtrs, allIntScalars)
      .legalIf(
          all(typeInSet(0, allPtrs), typeOfExtendedScalars(1, IsExtendedInts)))
      .legalIf([](const LegalityQuery &Query) {
        const LLT DstTy = Query.Types[0];
        const LLT SrcTy = Query.Types[1];
        return DstTy.isPointerVector() && SrcTy.isVector() &&
               !SrcTy.isPointer() &&
               DstTy.getNumElements() == SrcTy.getNumElements();
      });
  getActionDefinitionsBuilder(G_PTRTOINT)
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .legalForCartesianProduct(allIntScalars, allPtrs)
      .legalIf(
          all(typeOfExtendedScalars(0, IsExtendedInts), typeInSet(1, allPtrs)))
      .legalIf([](const LegalityQuery &Query) {
        const LLT DstTy = Query.Types[0];
        const LLT SrcTy = Query.Types[1];
        return SrcTy.isPointerVector() && DstTy.isVector() &&
               !DstTy.isPointer() &&
               DstTy.getNumElements() == SrcTy.getNumElements();
      });
  getActionDefinitionsBuilder(G_PTR_ADD)
      .narrowScalarIf([&ST](const LegalityQuery &Q) {
                      if (ST.canUseExtension(
                              SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers))
                        return false;
                      const LLT Ty = Q.Types[1];
                      return Ty.isScalar() && !Ty.isPointer() &&
                             Ty.getScalarSizeInBits() > 64;
                    },
                      LegalizeMutations::changeTo(1, LLT::scalar(64)))
      .legalForCartesianProduct(allPtrs, allIntScalars)
      .legalIf(
          all(typeInSet(0, allPtrs), typeOfExtendedScalars(1, IsExtendedInts)));

  getActionDefinitionsBuilder(G_PTRMASK)
      .narrowScalarIf([&ST](const LegalityQuery &Q) {
                      if (ST.canUseExtension(
                              SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers))
                        return false;
                      const LLT Ty = Q.Types[1];
                      return Ty.isScalar() && !Ty.isPointer() &&
                             Ty.getScalarSizeInBits() > 64;
                    },
                      LegalizeMutations::changeTo(1, LLT::scalar(64)))
      .legalForCartesianProduct(allPtrs, allIntScalars)
      .legalIf(
          all(typeInSet(0, allPtrs), typeOfExtendedScalars(1, IsExtendedInts)))
      .legalIf([](const LegalityQuery &Query) {
        const LLT PtrTy = Query.Types[0];
        const LLT MaskTy = Query.Types[1];
        return PtrTy.isPointerVector() && MaskTy.isVector() &&
               !MaskTy.isPointer() &&
               PtrTy.getNumElements() == MaskTy.getNumElements();
      });

  // ST.canDirectlyComparePointers() for pointer args is supported in
  // legalizeCustom().
  getActionDefinitionsBuilder(G_ICMP)
      .unsupportedIf(LegalityPredicates::any(
          all(typeIs(0, p9), typeInSet(1, allPtrs), typeIsNot(1, p9)),
          all(typeInSet(0, allPtrs), typeIsNot(0, p9), typeIs(1, p9))))
      .legalIf(
          all(typeOfLongVectors(1, IsLongVecs), predNot(isPointerVector(1))))
      .fewerElementsIf(vectorElementCountIsGreaterThan(1, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           1, ElementCount::getFixed(MaxVectorSize)))
      .narrowScalarIf([&ST](const LegalityQuery &Q) {
                      if (ST.canUseExtension(
                              SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers))
                        return false;
                      const LLT Ty = Q.Types[1];
                      return Ty.isScalar() && !Ty.isPointer() &&
                             Ty.getScalarSizeInBits() > 64;
                    },
                      LegalizeMutations::changeTo(1, LLT::scalar(64)))
      .legalIf([IsExtendedInts, &ST](const LegalityQuery &Query) {
        const LLT Ty = Query.Types[1];
        return IsExtendedInts && Ty.isValid() &&
               !Ty.isPointerOrPointerVector() &&
               !needsVectorLegalization(Ty, ST);
      })
      .customIf(all(typeInSet(0, allBoolScalarsAndVectors),
                    typeInSet(1, allPtrsScalarsAndVectors)))
      .moreElementsToNextPow2(1);

  getActionDefinitionsBuilder(G_FCMP)
      .legalIf(typeOfLongVectors(1, IsLongVecs))
      .fewerElementsIf(vectorElementCountIsGreaterThan(1, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           1, ElementCount::getFixed(MaxVectorSize)))
      .legalIf(all(typeInSet(0, allBoolScalarsAndVectors),
                   typeInSet(1, allFloatScalarsAndVectors)))
      .moreElementsToNextPow2(1);

  getActionDefinitionsBuilder({G_ATOMICRMW_OR, G_ATOMICRMW_ADD, G_ATOMICRMW_AND,
                               G_ATOMICRMW_MAX, G_ATOMICRMW_MIN,
                               G_ATOMICRMW_SUB, G_ATOMICRMW_XOR,
                               G_ATOMICRMW_UMAX, G_ATOMICRMW_UMIN})
      .legalForCartesianProduct(allIntScalars, allPtrs);

  getActionDefinitionsBuilder(
      {G_ATOMICRMW_FADD, G_ATOMICRMW_FSUB, G_ATOMICRMW_FMIN, G_ATOMICRMW_FMAX})
      .legalForCartesianProduct(allFloatScalarsAndF16Vector2AndVector4s,
                                allPtrs);

  getActionDefinitionsBuilder(G_ATOMICRMW_XCHG)
      .legalForCartesianProduct(allFloatAndIntScalarsAndPtrs, allPtrs);

  getActionDefinitionsBuilder(G_ATOMIC_CMPXCHG_WITH_SUCCESS).lower();
  // TODO: add proper legalization rules.
  getActionDefinitionsBuilder(G_ATOMIC_CMPXCHG).alwaysLegal();
  getActionDefinitionsBuilder(G_PREFETCH).alwaysLegal();

  getActionDefinitionsBuilder({G_UADDO, G_USUBO, G_UMULO, G_SMULO})
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .alwaysLegal();

  getActionDefinitionsBuilder({G_SADDO, G_SSUBO})
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .lower();

  // SPIR-V has no add/sub-with-carry-in instructions. narrowScalarAddSub
  // emits these when splitting wider-than-native scalars; lower them to
  // basic arithmetic for the narrowed scalar parts.
  getActionDefinitionsBuilder({G_UADDE, G_USUBE, G_SADDE, G_SSUBE})
      .narrowScalarIf(NarrowI128ToI64,
                      LegalizeMutations::changeTo(0, LLT::scalar(64)))
      .lowerFor({s1, s8, s16, s32, s64});

  // Lowering widens s64 to s128, which needs
  // SPV_ALTERA_arbitrary_precision_integers. Mark s64 unsupported otherwise.
  auto &MulFix = getActionDefinitionsBuilder(
      {G_SMULFIX, G_UMULFIX, G_SMULFIXSAT, G_UMULFIXSAT});
  if (!HasArbitraryPrecisionInts)
    MulFix.unsupportedFor({s64});
  MulFix.lower();

  getActionDefinitionsBuilder({G_TRUNC_SSAT_S, G_TRUNC_USAT_U}).lower();

  getActionDefinitionsBuilder({G_LROUND, G_LLROUND})
      .legalForCartesianProduct(allIntScalarsAndVectors,
                                allFloatScalarsAndVectors);

  getActionDefinitionsBuilder({G_INTRINSIC_LRINT, G_INTRINSIC_LLRINT}).lower();

  // FP conversions.
  getActionDefinitionsBuilder({G_FPTRUNC, G_FPEXT})
      .legalForCartesianProduct(allFloatScalarsAndVectors);

  // Pointer-handling.
  getActionDefinitionsBuilder(G_FRAME_INDEX).legalFor({p0});

  getActionDefinitionsBuilder(G_GLOBAL_VALUE).legalFor(allPtrs);

  // Control-flow. In some cases (e.g. constants) s1 may be promoted to s32.
  getActionDefinitionsBuilder(G_BR).alwaysLegal();
  getActionDefinitionsBuilder(G_BRCOND).legalFor({s1, s32});

  getActionDefinitionsBuilder(G_FFREXP).legalForCartesianProduct(
      allFloatScalarsAndVectors, {s32, v2s32, v3s32, v4s32, v8s32, v16s32});

  // TODO: Review the target OpenCL and GLSL Extended Instruction Set specs to
  // tighten these requirements. Many of these math functions are only legal on
  // specific bitwidths, so they are not selectable for
  // allFloatScalarsAndVectors.
  // clang-format off
  getActionDefinitionsBuilder({G_STRICT_FSQRT,
                               G_FPOW,
                               G_FEXP,
                               G_FMODF,
                               G_FSINCOS,
                               G_FEXP2,
                               G_FEXP10,
                               G_FLOG,
                               G_FLOG2,
                               G_FLOG10,
                               G_FABS,
                               G_FMINNUM,
                               G_FMAXNUM,
                               G_FCEIL,
                               G_FCOS,
                               G_FSIN,
                               G_FTAN,
                               G_FACOS,
                               G_FASIN,
                               G_FATAN,
                               G_FATAN2,
                               G_FCOSH,
                               G_FSINH,
                               G_FTANH,
                               G_FSQRT,
                               G_FFLOOR,
                               G_FRINT,
                               G_FNEARBYINT,
                               G_INTRINSIC_ROUND,
                               G_INTRINSIC_TRUNC,
                               G_INTRINSIC_ROUNDEVEN})
      .legalFor(allFloatScalars)
      .legalFor(allowedFloatVectorTypes)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                   0, ElementCount::getFixed(MaxVectorSize)))
        .moreElementsToNextPow2(0);
  // clang-format on

  getActionDefinitionsBuilder(G_FCOPYSIGN)
      .legalForCartesianProduct(allFloatScalarsAndVectors,
                                allFloatScalarsAndVectors)
      .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                       LegalizeMutations::changeElementCountTo(
                           0, ElementCount::getFixed(MaxVectorSize)))
      .moreElementsToNextPow2(0);

  getActionDefinitionsBuilder(G_FPOWI).legalForCartesianProduct(
      allFloatScalarsAndVectors, allIntScalarsAndVectors);

  if (ST.canUseExtInstSet(SPIRV::InstructionSet::OpenCL_std)) {
    getActionDefinitionsBuilder(
        {G_CTTZ, G_CTTZ_ZERO_POISON, G_CTLZ, G_CTLZ_ZERO_POISON})
        .narrowScalarIf(NarrowI128ToI64,
                        LegalizeMutations::changeTo(0, LLT::scalar(64)))
        .legalForCartesianProduct(allIntScalarsAndVectors,
                                  allIntScalarsAndVectors)
        .fewerElementsIf(vectorElementCountIsGreaterThan(0, MaxVectorSize),
                         LegalizeMutations::changeElementCountTo(
                             0, ElementCount::getFixed(MaxVectorSize)))
        .scalarizeIf(numElementsNotPow2(0), 0);

    // Struct return types become a single scalar, so cannot easily legalize.
    getActionDefinitionsBuilder({G_SMULH, G_UMULH})
        .narrowScalarIf(NarrowI128ToI64,
                        LegalizeMutations::changeTo(0, LLT::scalar(64)))
        .alwaysLegal();
  }

  getActionDefinitionsBuilder(G_IS_FPCLASS).lower();

  getActionDefinitionsBuilder(G_GET_ROUNDING).customFor({s32});

  getActionDefinitionsBuilder({G_INTRINSIC, G_INTRINSIC_CONVERGENT,
                               G_INTRINSIC_CONVERGENT_W_SIDE_EFFECTS})
      .alwaysLegal();
  getActionDefinitionsBuilder(G_FENCE).alwaysLegal();
  getActionDefinitionsBuilder({G_TRAP, G_DEBUGTRAP, G_UBSANTRAP}).alwaysLegal();

  verify(*ST.getInstrInfo());
}

static bool legalizeExtractVectorElt(LegalizerHelper &Helper,
                                     MachineInstr &MI) {
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  Register DstReg = MI.getOperand(0).getReg();
  Register SrcReg = MI.getOperand(1).getReg();
  Register IdxReg = MI.getOperand(2).getReg();

  MIRBuilder
      .buildIntrinsic(Intrinsic::spv_extractelt, ArrayRef<Register>{DstReg})
      .addUse(SrcReg)
      .addUse(IdxReg);
  MI.eraseFromParent();
  return true;
}

static bool legalizeInsertVectorElt(LegalizerHelper &Helper, MachineInstr &MI) {
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  Register DstReg = MI.getOperand(0).getReg();
  Register SrcReg = MI.getOperand(1).getReg();
  Register ValReg = MI.getOperand(2).getReg();
  Register IdxReg = MI.getOperand(3).getReg();

  MIRBuilder
      .buildIntrinsic(Intrinsic::spv_insertelt, ArrayRef<Register>{DstReg})
      .addUse(SrcReg)
      .addUse(ValReg)
      .addUse(IdxReg);
  MI.eraseFromParent();
  return true;
}

static bool legalizeBoolThreewayCompare(LegalizerHelper &Helper,
                                        MachineInstr &MI) {
  LLT DstTy = Helper.MIRBuilder.getMRI()->getType(MI.getOperand(0).getReg());
  unsigned ExtOpc =
      cast<GSUCmp>(MI).isSigned() ? TargetOpcode::G_SEXT : TargetOpcode::G_ZEXT;
  Helper.Observer.changingInstr(MI);
  Helper.widenScalarSrc(MI, DstTy, 1, ExtOpc);
  Helper.widenScalarSrc(MI, DstTy, 2, ExtOpc);
  Helper.Observer.changedInstr(MI);
  return true;
}

// Only 32-bit float modes count.
static RoundingMode getEntryPointRoundingMode(const Function &EP) {
  const NamedMDNode *Node =
      EP.getParent()->getNamedMetadata("spirv.ExecutionMode");
  if (!Node)
    return RoundingMode::NearestTiesToEven;
  for (const MDNode *MDN : Node->operands()) {
    if (MDN->getNumOperands() != 3 ||
        mdconst::dyn_extract_or_null<Function>(MDN->getOperand(0)) != &EP)
      continue;
    auto *EM = mdconst::dyn_extract_or_null<ConstantInt>(MDN->getOperand(1));
    auto *Width = mdconst::dyn_extract_or_null<ConstantInt>(MDN->getOperand(2));
    if (!EM || !Width || Width->getZExtValue() != 32)
      continue;
    switch (EM->getZExtValue()) {
    case SPIRV::ExecutionMode::RoundingModeRTZ:
      return RoundingMode::TowardZero;
    case SPIRV::ExecutionMode::RoundingModeRTPINTEL:
      return RoundingMode::TowardPositive;
    case SPIRV::ExecutionMode::RoundingModeRTNINTEL:
      return RoundingMode::TowardNegative;
    }
  }
  return RoundingMode::NearestTiesToEven;
}

// -1 (indeterminable) if reaching entry points disagree or its address is
// taken.
static RoundingMode getRoundingMode(const Function &F) {
  std::optional<RoundingMode> Mode;
  SmallPtrSet<const Function *, 8> Visited = {&F};
  SmallVector<const Function *, 8> Worklist = {&F};
  while (!Worklist.empty()) {
    const Function *G = Worklist.pop_back_val();
    if (isEntryPoint(*G)) {
      RoundingMode RM = getEntryPointRoundingMode(*G);
      if (Mode && *Mode != RM)
        return RoundingMode::Invalid;
      Mode = RM;
      continue;
    }
    for (const Use &U : G->uses()) {
      const auto *CB = dyn_cast<CallBase>(U.getUser());
      if (!CB || !CB->isCallee(&U))
        return RoundingMode::Invalid;
      if (Visited.insert(CB->getFunction()).second)
        Worklist.push_back(CB->getFunction());
    }
  }
  return Mode.value_or(RoundingMode::NearestTiesToEven);
}

static bool legalizeGetRounding(LegalizerHelper &Helper, MachineInstr &MI) {
  RoundingMode RM = getRoundingMode(MI.getMF()->getFunction());
  Helper.MIRBuilder.buildConstant(MI.getOperand(0).getReg(),
                                  static_cast<int64_t>(RM));
  MI.eraseFromParent();
  return true;
}

static Register convertPtrToInt(Register Reg, LLT ConvTy, SPIRVTypeInst SpvType,
                                LegalizerHelper &Helper,
                                MachineRegisterInfo &MRI,
                                SPIRVGlobalRegistry *GR) {
  Register ConvReg = MRI.createGenericVirtualRegister(ConvTy);
  MRI.setRegClass(ConvReg, GR->getRegClass(SpvType));
  GR->assignSPIRVTypeToVReg(SpvType, ConvReg, Helper.MIRBuilder.getMF());
  Helper.MIRBuilder.buildInstr(TargetOpcode::G_PTRTOINT)
      .addDef(ConvReg)
      .addUse(Reg);
  return ConvReg;
}

static bool legalizeLoad(LegalizerHelper &Helper, MachineInstr &MI,
                         SPIRVGlobalRegistry *GR) {
  MachineRegisterInfo &MRI = MI.getMF()->getRegInfo();
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  Register DstReg = MI.getOperand(0).getReg();
  Register PtrReg = MI.getOperand(1).getReg();
  LLT DstTy = MRI.getType(DstReg);

  if (!DstTy.isVector())
    return true;

  const SPIRVSubtarget &ST = MI.getMF()->getSubtarget<SPIRVSubtarget>();
  if (!needsVectorLegalization(DstTy, ST))
    return true;

  SmallVector<Register, 8> SplitRegs;
  LLT EltTy = DstTy.getElementType();
  unsigned NumElts = DstTy.getNumElements();

  LLT PtrTy = MRI.getType(PtrReg);
  auto Zero = MIRBuilder.buildConstant(LLT::scalar(32), 0);

  for (unsigned i = 0; i < NumElts; ++i) {
    auto Idx = MIRBuilder.buildConstant(LLT::scalar(32), i);
    Register EltPtr = MRI.createGenericVirtualRegister(PtrTy);

    MIRBuilder.buildIntrinsic(Intrinsic::spv_gep, ArrayRef<Register>{EltPtr})
        .addImm(1) // InBounds
        .addUse(PtrReg)
        .addUse(Zero.getReg(0))
        .addUse(Idx.getReg(0));

    MachinePointerInfo EltPtrInfo;
    Align EltAlign = Align(1);
    MachineMemOperand::Flags EltFlags = MachineMemOperand::MONone;
    if (!MI.memoperands_empty()) {
      MachineMemOperand *MMO = *MI.memoperands_begin();
      EltPtrInfo =
          MMO->getPointerInfo().getWithOffset(i * EltTy.getSizeInBytes());
      EltAlign = commonAlignment(MMO->getAlign(), i * EltTy.getSizeInBytes());
      EltFlags = MMO->getFlags();
    }

    Register EltReg = MRI.createGenericVirtualRegister(EltTy);
    MIRBuilder.buildLoad(EltReg, EltPtr, EltPtrInfo, EltAlign, EltFlags);
    SplitRegs.push_back(EltReg);
  }

  MIRBuilder.buildBuildVector(DstReg, SplitRegs);
  MI.eraseFromParent();
  return true;
}

static bool legalizeStore(LegalizerHelper &Helper, MachineInstr &MI,
                          SPIRVGlobalRegistry *GR) {
  MachineRegisterInfo &MRI = MI.getMF()->getRegInfo();
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  Register ValReg = MI.getOperand(0).getReg();
  Register PtrReg = MI.getOperand(1).getReg();
  LLT ValTy = MRI.getType(ValReg);

  assert(ValTy.isVector() && "Expected vector store");

  SmallVector<Register, 8> SplitRegs;
  LLT EltTy = ValTy.getElementType();
  unsigned NumElts = ValTy.getNumElements();

  for (unsigned i = 0; i < NumElts; ++i)
    SplitRegs.push_back(MRI.createGenericVirtualRegister(EltTy));

  MIRBuilder.buildUnmerge(SplitRegs, ValReg);

  LLT PtrTy = MRI.getType(PtrReg);
  auto Zero = MIRBuilder.buildConstant(LLT::scalar(32), 0);

  for (unsigned i = 0; i < NumElts; ++i) {
    auto Idx = MIRBuilder.buildConstant(LLT::scalar(32), i);
    Register EltPtr = MRI.createGenericVirtualRegister(PtrTy);

    MIRBuilder.buildIntrinsic(Intrinsic::spv_gep, ArrayRef<Register>{EltPtr})
        .addImm(1) // InBounds
        .addUse(PtrReg)
        .addUse(Zero.getReg(0))
        .addUse(Idx.getReg(0));

    MachinePointerInfo EltPtrInfo;
    Align EltAlign = Align(1);
    MachineMemOperand::Flags EltFlags = MachineMemOperand::MONone;
    if (!MI.memoperands_empty()) {
      MachineMemOperand *MMO = *MI.memoperands_begin();
      EltPtrInfo =
          MMO->getPointerInfo().getWithOffset(i * EltTy.getSizeInBytes());
      EltAlign = commonAlignment(MMO->getAlign(), i * EltTy.getSizeInBytes());
      EltFlags = MMO->getFlags();
    }

    MIRBuilder.buildStore(SplitRegs[i], EltPtr, EltPtrInfo, EltAlign, EltFlags);
  }

  MI.eraseFromParent();
  return true;
}

bool SPIRVLegalizerInfo::legalizeCustom(
    LegalizerHelper &Helper, MachineInstr &MI,
    LostDebugLocObserver &LocObserver) const {
  MachineRegisterInfo &MRI = MI.getMF()->getRegInfo();
  switch (MI.getOpcode()) {
  default:
    // TODO: implement legalization for other opcodes.
    return true;
  case TargetOpcode::G_BITCAST:
    return legalizeBitcast(Helper, MI);
  case TargetOpcode::G_EXTRACT_VECTOR_ELT:
    return legalizeExtractVectorElt(Helper, MI);
  case TargetOpcode::G_INSERT_VECTOR_ELT:
    return legalizeInsertVectorElt(Helper, MI);
  case TargetOpcode::G_INTRINSIC:
  case TargetOpcode::G_INTRINSIC_W_SIDE_EFFECTS:
    return legalizeIntrinsic(Helper, MI);
  case TargetOpcode::G_SCMP:
  case TargetOpcode::G_UCMP:
    return legalizeBoolThreewayCompare(Helper, MI);
  case TargetOpcode::G_GET_ROUNDING:
    return legalizeGetRounding(Helper, MI);
  case TargetOpcode::G_ICMP: {
    auto &Op0 = MI.getOperand(2);
    auto &Op1 = MI.getOperand(3);
    Register Reg0 = Op0.getReg();
    Register Reg1 = Op1.getReg();
    CmpInst::Predicate Cond =
        static_cast<CmpInst::Predicate>(MI.getOperand(1).getPredicate());
    if ((!ST->canDirectlyComparePointers() ||
         (Cond != CmpInst::ICMP_EQ && Cond != CmpInst::ICMP_NE)) &&
        MRI.getType(Reg0).isPointer() && MRI.getType(Reg1).isPointer()) {
      LLT ConvT = LLT::scalar(ST->getPointerSize());
      Type *LLVMTy = IntegerType::get(MI.getMF()->getFunction().getContext(),
                                      ST->getPointerSize());
      SPIRVTypeInst SpirvTy = GR->getOrCreateSPIRVType(
          LLVMTy, Helper.MIRBuilder, SPIRV::AccessQualifier::ReadWrite, true);
      Op0.setReg(convertPtrToInt(Reg0, ConvT, SpirvTy, Helper, MRI, GR));
      Op1.setReg(convertPtrToInt(Reg1, ConvT, SpirvTy, Helper, MRI, GR));
    }
    return true;
  }
  case TargetOpcode::G_LOAD:
    return legalizeLoad(Helper, MI, GR);
  case TargetOpcode::G_STORE:
    return legalizeStore(Helper, MI, GR);
  }
}

static MachineInstrBuilder
createStackTemporaryForVector(LegalizerHelper &Helper, SPIRVGlobalRegistry *GR,
                              Register SrcReg, LLT SrcTy,
                              MachinePointerInfo &PtrInfo, Align &VecAlign) {
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  MachineRegisterInfo &MRI = *MIRBuilder.getMRI();

  VecAlign = Helper.getStackTemporaryAlignment(SrcTy);
  auto StackTemp = Helper.createStackTemporary(
      TypeSize::getFixed(SrcTy.getSizeInBytes()), VecAlign, PtrInfo);

  // Set the type of StackTemp to a pointer to an array of the element type.
  SPIRVTypeInst SpvSrcTy = GR->getSPIRVTypeForVReg(SrcReg);
  SPIRVTypeInst EltSpvTy = GR->getScalarOrVectorComponentType(SpvSrcTy);
  const Type *LLVMEltTy = GR->getTypeForSPIRVType(EltSpvTy);
  const Type *LLVMArrTy =
      ArrayType::get(const_cast<Type *>(LLVMEltTy), SrcTy.getNumElements());
  SPIRVTypeInst ArrSpvTy = GR->getOrCreateSPIRVType(
      LLVMArrTy, MIRBuilder, SPIRV::AccessQualifier::ReadWrite, true);
  SPIRVTypeInst PtrToArrSpvTy = GR->getOrCreateSPIRVPointerType(
      ArrSpvTy, MIRBuilder, SPIRV::StorageClass::Function);

  Register StackReg = StackTemp.getReg(0);
  MRI.setRegClass(StackReg, GR->getRegClass(PtrToArrSpvTy));
  GR->assignSPIRVTypeToVReg(PtrToArrSpvTy, StackReg, MIRBuilder.getMF());

  return StackTemp;
}

static bool legalizeSpvBitcast(LegalizerHelper &Helper, MachineInstr &MI,
                               SPIRVGlobalRegistry *GR) {
  LLVM_DEBUG(dbgs() << "Found a bitcast instruction\n");
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  MachineRegisterInfo &MRI = *MIRBuilder.getMRI();
  const SPIRVSubtarget &ST = MI.getMF()->getSubtarget<SPIRVSubtarget>();

  Register DstReg = MI.getOperand(0).getReg();
  Register SrcReg = MI.getOperand(2).getReg();
  LLT DstTy = MRI.getType(DstReg);
  LLT SrcTy = MRI.getType(SrcReg);

  // If an spv_bitcast needs to be legalized, we convert it to G_BITCAST to
  // allow using the generic legalization rules.
  if (needsVectorLegalization(DstTy, ST) ||
      needsVectorLegalization(SrcTy, ST)) {
    LLVM_DEBUG(dbgs() << "Replacing with a G_BITCAST\n");
    MIRBuilder.buildBitcast(DstReg, SrcReg);
    MI.eraseFromParent();
  }
  return true;
}

static bool legalizeSpvInsertElt(LegalizerHelper &Helper, MachineInstr &MI,
                                 SPIRVGlobalRegistry *GR) {
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  MachineRegisterInfo &MRI = *MIRBuilder.getMRI();
  const SPIRVSubtarget &ST = MI.getMF()->getSubtarget<SPIRVSubtarget>();

  Register DstReg = MI.getOperand(0).getReg();
  LLT DstTy = MRI.getType(DstReg);

  if (needsVectorLegalization(DstTy, ST)) {
    Register SrcReg = MI.getOperand(2).getReg();
    Register ValReg = MI.getOperand(3).getReg();
    LLT SrcTy = MRI.getType(SrcReg);
    MachineOperand &IdxOperand = MI.getOperand(4);

    if (getImm(IdxOperand, &MRI)) {
      uint64_t IdxVal = foldImm(IdxOperand, &MRI);
      if (IdxVal < SrcTy.getNumElements()) {
        SmallVector<Register, 8> Regs;
        SPIRVTypeInst ElementType =
            GR->getScalarOrVectorComponentType(GR->getSPIRVTypeForVReg(DstReg));
        LLT ElementLLTTy = GR->getRegType(ElementType);
        for (unsigned I = 0, E = SrcTy.getNumElements(); I < E; ++I) {
          Register Reg = MRI.createGenericVirtualRegister(ElementLLTTy);
          MRI.setRegClass(Reg, GR->getRegClass(ElementType));
          GR->assignSPIRVTypeToVReg(ElementType, Reg, *MI.getMF());
          Regs.push_back(Reg);
        }
        MIRBuilder.buildUnmerge(Regs, SrcReg);
        Regs[IdxVal] = ValReg;
        MIRBuilder.buildBuildVector(DstReg, Regs);
        MI.eraseFromParent();
        return true;
      }
    }

    LLT EltTy = SrcTy.getElementType();
    Align VecAlign;
    MachinePointerInfo PtrInfo;
    auto StackTemp = createStackTemporaryForVector(Helper, GR, SrcReg, SrcTy,
                                                   PtrInfo, VecAlign);

    MIRBuilder.buildStore(SrcReg, StackTemp, PtrInfo, VecAlign);

    Register IdxReg = IdxOperand.getReg();
    LLT PtrTy = MRI.getType(StackTemp.getReg(0));
    Register EltPtr = MRI.createGenericVirtualRegister(PtrTy);
    auto Zero = MIRBuilder.buildConstant(LLT::scalar(32), 0);

    MIRBuilder.buildIntrinsic(Intrinsic::spv_gep, ArrayRef<Register>{EltPtr})
        .addImm(1) // InBounds
        .addUse(StackTemp.getReg(0))
        .addUse(Zero.getReg(0))
        .addUse(IdxReg);

    MachinePointerInfo EltPtrInfo = MachinePointerInfo(PtrTy.getAddressSpace());
    Align EltAlign = Helper.getStackTemporaryAlignment(EltTy);
    MIRBuilder.buildStore(ValReg, EltPtr, EltPtrInfo, EltAlign);

    MIRBuilder.buildLoad(DstReg, StackTemp, PtrInfo, VecAlign);
    MI.eraseFromParent();
    return true;
  }
  return true;
}

static bool legalizeSpvExtractElt(LegalizerHelper &Helper, MachineInstr &MI,
                                  SPIRVGlobalRegistry *GR) {
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  MachineRegisterInfo &MRI = *MIRBuilder.getMRI();
  const SPIRVSubtarget &ST = MI.getMF()->getSubtarget<SPIRVSubtarget>();

  Register SrcReg = MI.getOperand(2).getReg();
  LLT SrcTy = MRI.getType(SrcReg);

  if (needsVectorLegalization(SrcTy, ST)) {
    Register DstReg = MI.getOperand(0).getReg();
    MachineOperand &IdxOperand = MI.getOperand(3);

    if (getImm(IdxOperand, &MRI)) {
      uint64_t IdxVal = foldImm(IdxOperand, &MRI);
      if (IdxVal < SrcTy.getNumElements()) {
        LLT DstTy = MRI.getType(DstReg);
        SmallVector<Register, 8> Regs;
        SPIRVTypeInst DstSpvTy = GR->getSPIRVTypeForVReg(DstReg);
        for (unsigned I = 0, E = SrcTy.getNumElements(); I < E; ++I) {
          if (I == IdxVal) {
            Regs.push_back(DstReg);
          } else {
            Register Reg = MRI.createGenericVirtualRegister(DstTy);
            MRI.setRegClass(Reg, GR->getRegClass(DstSpvTy));
            GR->assignSPIRVTypeToVReg(DstSpvTy, Reg, *MI.getMF());
            Regs.push_back(Reg);
          }
        }
        MIRBuilder.buildUnmerge(Regs, SrcReg);
        MI.eraseFromParent();
        return true;
      }
    }

    LLT EltTy = SrcTy.getElementType();
    Align VecAlign;
    MachinePointerInfo PtrInfo;
    auto StackTemp = createStackTemporaryForVector(Helper, GR, SrcReg, SrcTy,
                                                   PtrInfo, VecAlign);

    MIRBuilder.buildStore(SrcReg, StackTemp, PtrInfo, VecAlign);

    Register IdxReg = IdxOperand.getReg();
    LLT PtrTy = MRI.getType(StackTemp.getReg(0));
    Register EltPtr = MRI.createGenericVirtualRegister(PtrTy);
    auto Zero = MIRBuilder.buildConstant(LLT::scalar(32), 0);

    MIRBuilder.buildIntrinsic(Intrinsic::spv_gep, ArrayRef<Register>{EltPtr})
        .addImm(1) // InBounds
        .addUse(StackTemp.getReg(0))
        .addUse(Zero.getReg(0))
        .addUse(IdxReg);

    MachinePointerInfo EltPtrInfo = MachinePointerInfo(PtrTy.getAddressSpace());
    Align EltAlign = Helper.getStackTemporaryAlignment(EltTy);
    MIRBuilder.buildLoad(DstReg, EltPtr, EltPtrInfo, EltAlign);

    MI.eraseFromParent();
    return true;
  }
  return true;
}

static bool legalizeSpvConstComposite(LegalizerHelper &Helper, MachineInstr &MI,
                                      SPIRVGlobalRegistry *GR) {
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  MachineRegisterInfo &MRI = *MIRBuilder.getMRI();
  const SPIRVSubtarget &ST = MI.getMF()->getSubtarget<SPIRVSubtarget>();

  Register DstReg = MI.getOperand(0).getReg();
  LLT DstTy = MRI.getType(DstReg);

  if (!needsVectorLegalization(DstTy, ST))
    return true;

  SmallVector<Register, 8> SrcRegs;
  if (MI.getNumOperands() == 2) {
    // The "null" case: no values are attached.
    LLT EltTy = DstTy.getElementType();
    auto Zero = MIRBuilder.buildConstant(EltTy, 0);
    SPIRVTypeInst SpvDstTy = GR->getSPIRVTypeForVReg(DstReg);
    SPIRVTypeInst SpvEltTy = GR->getScalarOrVectorComponentType(SpvDstTy);
    GR->assignSPIRVTypeToVReg(SpvEltTy, Zero.getReg(0), MIRBuilder.getMF());
    for (unsigned i = 0; i < DstTy.getNumElements(); ++i)
      SrcRegs.push_back(Zero.getReg(0));
  } else {
    for (unsigned i = 2; i < MI.getNumOperands(); ++i) {
      SrcRegs.push_back(MI.getOperand(i).getReg());
    }
  }
  MIRBuilder.buildBuildVector(DstReg, SrcRegs);
  MI.eraseFromParent();
  return true;
}

static SmallVector<Register, 16> unmergeToScalars(Register Reg,
                                                  MachineIRBuilder &MIRBuilder,
                                                  SPIRVGlobalRegistry *GR) {
  LLT Ty = MIRBuilder.getMRI()->getType(Reg);
  if (!Ty.isVector())
    return {Reg};
  SPIRVTypeInst EltSpvTy =
      GR->getScalarOrVectorComponentType(GR->getSPIRVTypeForVReg(Reg));
  unsigned NumElts = Ty.getNumElements();
  SmallVector<Register, 16> Elts;
  for (unsigned I = 0; I < NumElts; ++I)
    Elts.push_back(createVirtualRegister(EltSpvTy, GR, MIRBuilder));
  MIRBuilder.buildUnmerge(Elts, Reg);
  return Elts;
}

static Register buildVectorPart(ArrayRef<Register> Elts,
                                MachineIRBuilder &MIRBuilder,
                                SPIRVGlobalRegistry *GR) {
  if (Elts.size() == 1)
    return Elts[0];
  SPIRVTypeInst PartSpvTy =
      GR->getOrCreateSPIRVVectorType(GR->getSPIRVTypeForVReg(Elts[0]),
                                     Elts.size(), MIRBuilder, /*EmitIR=*/true);
  Register Part = createVirtualRegister(PartSpvTy, GR, MIRBuilder);
  MIRBuilder.buildBuildVector(Part, Elts);
  return Part;
}

// Split an elementwise intrinsic with an illegal vector width into intrinsics
// on legal vector widths.
static bool legalizeElementwiseIntrinsic(LegalizerHelper &Helper,
                                         GIntrinsic &MI,
                                         SPIRVGlobalRegistry *GR) {
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  MachineRegisterInfo &MRI = *MIRBuilder.getMRI();
  const SPIRVSubtarget &ST = MI.getMF()->getSubtarget<SPIRVSubtarget>();

  if (!Intrinsic::isTriviallyScalarizable(MI.getIntrinsicID()))
    return true;
  Register DstReg = MI.getReg(0);
  LLT DstTy = MRI.getType(DstReg);
  if (!needsVectorLegalization(DstTy, ST))
    return true;

  unsigned NumElts = DstTy.getNumElements();
  unsigned MaxVectorSize = ST.isShader() ? 4 : 16;
  unsigned PartSize = NumElts > MaxVectorSize ? MaxVectorSize : 4;

  SmallDenseMap<Register, SmallVector<Register, 16>, 4> OpElts;
  for (const MachineOperand &MO : drop_begin(MI.explicit_uses())) {
    if (!MO.isReg() || !MRI.getType(MO.getReg()).isVector())
      continue;
    auto [It, Inserted] = OpElts.try_emplace(MO.getReg());
    if (Inserted)
      It->second = unmergeToScalars(MO.getReg(), MIRBuilder, GR);
  }

  SPIRVTypeInst DstEltSpvTy =
      GR->getScalarOrVectorComponentType(GR->getSPIRVTypeForVReg(DstReg));
  SmallVector<Register, 16> DstElts;
  for (unsigned Offset = 0; Offset < NumElts; Offset += PartSize) {
    unsigned Size = std::min(PartSize, NumElts - Offset);
    SPIRVTypeInst PartSpvTy =
        Size == 1 ? DstEltSpvTy
                  : GR->getOrCreateSPIRVVectorType(DstEltSpvTy, Size,
                                                   MIRBuilder, /*EmitIR=*/true);
    SmallDenseMap<Register, Register, 4> PartRegs;
    SmallVector<MachineOperand> PartOps;
    for (const MachineOperand &MO : drop_begin(MI.explicit_uses())) {
      auto EltsIt = MO.isReg() ? OpElts.find(MO.getReg()) : OpElts.end();
      if (EltsIt == OpElts.end()) {
        PartOps.push_back(MO);
        continue;
      }
      auto [It, Inserted] = PartRegs.try_emplace(MO.getReg());
      if (Inserted)
        It->second = buildVectorPart(
            ArrayRef(EltsIt->second).slice(Offset, Size), MIRBuilder, GR);
      PartOps.push_back(MachineOperand::CreateReg(It->second, /*isDef=*/false));
    }
    Register PartDst = createVirtualRegister(PartSpvTy, GR, MIRBuilder);
    auto Part = MIRBuilder.buildIntrinsic(
        MI.getIntrinsicID(), ArrayRef<Register>{PartDst}, MI.hasSideEffects(),
        MI.isConvergent());
    for (const MachineOperand &MO : PartOps)
      Part.add(MO);
    Part->setFlags(MI.getFlags());
    append_range(DstElts, unmergeToScalars(PartDst, MIRBuilder, GR));
  }

  MIRBuilder.buildBuildVector(DstReg, DstElts);
  MI.eraseFromParent();
  return true;
}

bool SPIRVLegalizerInfo::legalizeIntrinsic(LegalizerHelper &Helper,
                                           MachineInstr &MI) const {
  LLVM_DEBUG(dbgs() << "legalizeIntrinsic: " << MI);
  auto IntrinsicID = cast<GIntrinsic>(MI).getIntrinsicID();
  switch (IntrinsicID) {
  case Intrinsic::spv_bitcast:
    return legalizeSpvBitcast(Helper, MI, GR);
  case Intrinsic::spv_insertelt:
    return legalizeSpvInsertElt(Helper, MI, GR);
  case Intrinsic::spv_extractelt:
    return legalizeSpvExtractElt(Helper, MI, GR);
  case Intrinsic::spv_const_composite:
    return legalizeSpvConstComposite(Helper, MI, GR);
  }
  return legalizeElementwiseIntrinsic(Helper, cast<GIntrinsic>(MI), GR);
}

bool SPIRVLegalizerInfo::legalizeBitcast(LegalizerHelper &Helper,
                                         MachineInstr &MI) const {
  // Once the G_BITCAST is using vectors that are allowed, we turn it back into
  // an spv_bitcast to avoid verifier problems when the register types are the
  // same for the source and the result. Note that the SPIR-V types associated
  // with the bitcast can be different even if the register types are the same.
  MachineIRBuilder &MIRBuilder = Helper.MIRBuilder;
  Register DstReg = MI.getOperand(0).getReg();
  Register SrcReg = MI.getOperand(1).getReg();
  SmallVector<Register, 1> DstRegs = {DstReg};
  MIRBuilder.buildIntrinsic(Intrinsic::spv_bitcast, DstRegs).addUse(SrcReg);
  MI.eraseFromParent();
  return true;
}
