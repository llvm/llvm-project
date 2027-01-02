//===-- Pipelines.cpp -- FIR pass pipelines ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

/// This file defines some utilties to setup FIR pass pipelines. These are
/// common to flang and the test tools.

#include "flang/Optimizer/Passes/Pipelines.h"
#include "flang/Lower/Support/Verifier.h"
#include "flang/Optimizer/Builder/MIFCommon.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/OpenACC/Passes.h"
#include "mlir/Conversion/ComplexToStandard/ComplexToStandard.h"
#include "mlir/Conversion/MathToFuncs/MathToFuncs.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/OpenACCToLLVM/ACCToLLVM.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/Dialect/OpenMP/Transforms/Passes.h"
#include "llvm/Support/CommandLine.h"
#include <vector>

/// Disable the use of fake use for arguments.
static llvm::cl::opt<bool> disableArgumentFakeUse("disable-argument-fake-use",
                                                  llvm::cl::Hidden,
                                                  llvm::cl::init(false));

namespace fir {

void addCanonicalizerPassWithoutRegionSimplification(mlir::OpPassManager &pm) {
  mlir::GreedyRewriteConfig config;
  config.setRegionSimplificationLevel(
      mlir::GreedySimplifyRegionLevel::Disabled);
  pm.addPass(mlir::createCanonicalizerPass(config));
}

void addCfgConversionPass(mlir::PassManager &pm,
                          const MLIRToLLVMPassPipelineConfig &config) {
  fir::CFGConversionOptions options;
  if (!config.NSWOnLoopVarInc)
    options.setNSW = false;
  addNestedPassToAllTopLevelOperationsConditionally(
      pm, disableCfgConversion, [&]() { return createCFGConversion(options); });
}

void addMemoryAllocationOpt(mlir::PassManager &pm) {
  addNestedPassConditionally<mlir::func::FuncOp>(pm, disableFirMao, [&]() {
    fir::MemoryAllocationOptOptions options;
    options.dynamicArrayOnHeap = dynamicArrayStackToHeapAllocation;
    return fir::createMemoryAllocationOpt(options);
  });
}

void addCodeGenRewritePass(mlir::PassManager &pm, bool preserveDeclare) {
  fir::CodeGenRewriteOptions options;
  options.preserveDeclare = preserveDeclare;
  addPassConditionally(pm, disableCodeGenRewrite,
                       [&]() { return fir::createCodeGenRewrite(options); });
}

void addTargetRewritePass(mlir::PassManager &pm, bool skipHostABIConversion) {
  fir::TargetRewritePassOptions options;
  options.skipHostABIConversion = skipHostABIConversion;
  addPassConditionally(pm, disableTargetRewrite,
                       [&]() { return fir::createTargetRewritePass(options); });
}

mlir::LLVM::DIEmissionKind
getEmissionKind(llvm::codegenoptions::DebugInfoKind kind) {
  switch (kind) {
  case llvm::codegenoptions::DebugInfoKind::FullDebugInfo:
    return mlir::LLVM::DIEmissionKind::Full;
  case llvm::codegenoptions::DebugInfoKind::DebugLineTablesOnly:
    return mlir::LLVM::DIEmissionKind::LineTablesOnly;
  case llvm::codegenoptions::DebugInfoKind::DebugDirectivesOnly:
    return mlir::LLVM::DIEmissionKind::DebugDirectivesOnly;
  default:
    return mlir::LLVM::DIEmissionKind::None;
  }
}

static mlir::LLVM::DINameTableKind
getNameTableKind(Fortran::frontend::CodeGenOptions::DebugNameTableKind kind) {
  using NameTableKind = Fortran::frontend::CodeGenOptions::DebugNameTableKind;
  switch (kind) {
  case NameTableKind::None:
    return mlir::LLVM::DINameTableKind::None;
  case NameTableKind::Default:
    return mlir::LLVM::DINameTableKind::Default;
  case NameTableKind::GNU:
    return mlir::LLVM::DINameTableKind::GNU;
  case NameTableKind::Apple:
    return mlir::LLVM::DINameTableKind::Apple;
  }
  llvm_unreachable("unknown debug name table kind");
}

void addDebugInfoPass(mlir::PassManager &pm,
                      const MLIRToLLVMPassPipelineConfig &config,
                      llvm::StringRef inputFilename) {
  fir::AddDebugInfoOptions options;
  options.debugLevel = getEmissionKind(config.DebugInfo);
  options.isOptimized = config.OptLevel != llvm::OptimizationLevel::O0;
  options.inputFilename = inputFilename;
  options.debugInfoForProfiling = config.DebugInfoForProfiling;
  options.dwarfVersion = config.DwarfVersion;
  options.splitDwarfFile = config.SplitDwarfFile;
  options.dwarfDebugFlags = config.DwarfDebugFlags;
  options.nameTableKind = getNameTableKind(config.DebugNameTable);
  options.emitFakeUseForDebugVars =
      (config.OptLevel == llvm::OptimizationLevel::O0) &&
      !disableArgumentFakeUse;
  options.boundsInStackSlots = config.OptLevel == llvm::OptimizationLevel::O0;
  addPassConditionally(pm, disableDebugInfo,
                       [&]() { return fir::createAddDebugInfoPass(options); });
}

fir::FIRToLLVMPassOptions
getFIRToLLVMPassOptions(const MLIRToLLVMPassPipelineConfig &config) {
  fir::FIRToLLVMPassOptions options;
  options.ignoreMissingTypeDescriptors = ignoreMissingTypeDescriptors;
  options.skipExternalRttiDefinition = skipExternalRttiDefinition;
  options.applyTBAA = config.AliasAnalysis;
  options.forceUnifiedTBAATree = useOldAliasTags;
  options.typeDescriptorsRenamedForAssembly =
      !disableCompilerGeneratedNamesConversion;
  options.ComplexRange = config.ComplexRange;
  return options;
}

void addFIRToLLVMPass(mlir::PassManager &pm,
                      const MLIRToLLVMPassPipelineConfig &config) {
  fir::FIRToLLVMPassOptions options = getFIRToLLVMPassOptions(config);
  addPassConditionally(pm, disableFirToLlvmIr,
                       [&]() { return fir::createFIRToLLVMPass(options); });
  // The dialect conversion framework may leave dead unrealized_conversion_cast
  // ops behind, so run reconcile-unrealized-casts to clean them up.
  addPassConditionally(pm, disableFirToLlvmIr, [&]() {
    return mlir::createReconcileUnrealizedCastsPass();
  });
}

void addLLVMDialectToLLVMPass(mlir::PassManager &pm,
                              llvm::raw_ostream &output) {
  addPassConditionally(pm, disableLlvmIrToLlvm, [&]() {
    return fir::createLLVMDialectToLLVMPass(output);
  });
}

void addBoxedProcedurePass(mlir::PassManager &pm,
                           bool enableSafeTrampolineFromConfig) {
  addPassConditionally(pm, disableBoxedProcedureRewrite, [&]() {
    fir::BoxedProcedurePassOptions opts;
    // Support both the frontend -fsafe-trampoline flag (via config)
    // and the cl::opt --safe-trampoline (for fir-opt/tco tools).
    opts.useSafeTrampoline =
        enableSafeTrampolineFromConfig || enableSafeTrampoline;
    return fir::createBoxedProcedurePass(opts);
  });
}

void addExternalNameConversionPass(mlir::PassManager &pm,
                                   bool appendUnderscore) {
  addPassConditionally(pm, disableExternalNameConversion, [&]() {
    return fir::createExternalNameConversion({appendUnderscore});
  });
}

void addCompilerGeneratedNamesConversionPass(mlir::PassManager &pm) {
  addPassConditionally(pm, disableCompilerGeneratedNamesConversion, [&]() {
    return fir::createCompilerGeneratedNamesConversion();
  });
}

// Use inliner extension point callback to register the default inliner pass.
void registerDefaultInlinerPass(MLIRToLLVMPassPipelineConfig &config) {
  config.registerFIRInlinerCallback(
      [](mlir::PassManager &pm, llvm::OptimizationLevel level) {
        // Make the ownership of the declarations by the runtime instance of
        // their procedure explicit before the inliner may combine several
        // procedures in one function. A callback that registers another
        // inliner must add this pass before it.
        pm.addNestedPass<mlir::func::FuncOp>(fir::createAttachDeclareScope());
        llvm::StringMap<mlir::OpPassManager> pipelines;
        // The default inliner pass adds the canonicalizer pass with the default
        // configuration.
        pm.addPass(mlir::createInlinerPass(
            pipelines, addCanonicalizerPassWithoutRegionSimplification));
      });
}

static std::vector<PassPipelineConfigCallback> &
getPassPipelineConfigCallbacks() {
  static std::vector<PassPipelineConfigCallback> callbacks;
  return callbacks;
}

void registerPassPipelineConfigCallback(PassPipelineConfigCallback callback) {
  getPassPipelineConfigCallbacks().push_back(std::move(callback));
}

void invokePassPipelineConfigCallbacks(MLIRToLLVMPassPipelineConfig &config) {
  for (PassPipelineConfigCallback &callback : getPassPipelineConfigCallbacks())
    callback(config);
}

void createDefaultFIRPreCFGOptimizerPassPipeline(
    mlir::PassManager &pm, MLIRToLLVMPassPipelineConfig &pc) {
  // simplify the IR
  mlir::GreedyRewriteConfig config;
  config.setRegionSimplificationLevel(
      mlir::GreedySimplifyRegionLevel::Disabled);
  pm.addPass(mlir::createCSEPass());
  addNestedPassToAllTopLevelOperations<PassConstructor>(
      pm, fir::createCharacterConversion);
  pm.addPass(mlir::createCanonicalizerPass(config));
  pm.addPass(fir::createSimplifyRegionLite());
  if (pc.OptLevel != llvm::OptimizationLevel::O0) {
    // These passes may increase code size.
    pm.addPass(fir::createSimplifyIntrinsics(
        {/*enableExperimental=*/false, pc.CompensatedSum}));
    // A complex power that is kept needs the conversion to a runtime call.
    pm.addPass(fir::createAlgebraicSimplificationPass(
        config, /*keepNegativeComplexPowi=*/!pc.SkipConvertComplexPow));
    if (enableConstantArgumentGlobalisation)
      pm.addPass(fir::createConstantArgumentGlobalisationOpt());
  }

  if (pc.LoopVersioning)
    pm.addPass(fir::createLoopVersioning());

  if (pc.LoopTripCountVersioning)
    pm.addPass(fir::createLoopTripCountVersioning(
        {/*maxSectionExtent=*/loopTripCountVersioningMaxSectionExtent,
         /*maxUnrolledOps=*/loopTripCountVersioningMaxUnrolledOps}));

  pm.addPass(mlir::createCSEPass());

  // Unconditional and ahead of the array allocation placement below: under
  // -gpu=mem:unified|managed the unified/managed allocators are required for
  // correctness, so this must not depend on which placement pass is selected
  // or on -disable-memory-allocation-opt.
  pm.addPass(fir::createCudaHeapAllocPromotion(
      fir::CudaHeapAllocPromotionOptions{pc.StackArrays}));

  if (enableAllocationPlacement) {
    pm.addPass(fir::createAllocationPlacement());
  } else if (pc.StackArrays || !disableFirMao) {
    fir::AllocationPlacementOptions options;
    options.legacy = true;
    options.stackArrays = pc.StackArrays;
    options.dynamicArrayOnHeap = dynamicArrayStackToHeapAllocation;
    pm.addPass(fir::createAllocationPlacement(options));
  }

  // FIR Inliner Callback
  pc.invokeFIRInlinerCallback(pm, pc.OptLevel);

  // Use the extents instead of the box strides for addressing
  // the elements of contiguous arrays.
  if (pc.OptLevel != llvm::OptimizationLevel::O0)
    pm.addPass(fir::createSimplifyContiguousArrayCoor());

  pm.addPass(fir::createSimplifyRegionLite());
  pm.addPass(mlir::createCSEPass());

  // Run LICM after CSE, which may reduce the number of operations to hoist.
  if (!disableFirLICM && pc.OptLevel != llvm::OptimizationLevel::O0)
    pm.addPass(fir::createLoopInvariantCodeMotion());
  if (pc.OptLevel != llvm::OptimizationLevel::O0)
    pm.addPass(fir::createLoopIdiomRecognize());

  // Polymorphic types
  pm.addPass(fir::createPolymorphicOpConversion());
  pm.addPass(fir::createSelectOpsConversion());
  pm.addPass(fir::createAssumedRankOpConversion());

  // Optimize redundant array repacking operations,
  // if the source is known to be contiguous.
  if (pc.OptLevel != llvm::OptimizationLevel::O0)
    pm.addPass(fir::createOptimizeArrayRepacking());
  pm.addPass(fir::createLowerRepackArraysPass());
  // Expand FIR operations that may use SCF dialect for their
  // implementation. This is a mandatory pass.
  pm.addPass(fir::createSimplifyFIROperations(
      {/*preferInlineImplementation=*/pc.OptLevel !=
       llvm::OptimizationLevel::O0}));

  addNestedPassToAllTopLevelOperations<PassConstructor>(
      pm, fir::createStackReclaim);
}

void createDefaultFIRPostCFGOptimizerPassPipeline(
    mlir::PassManager &pm, MLIRToLLVMPassPipelineConfig &pc) {
  mlir::GreedyRewriteConfig config;
  config.setRegionSimplificationLevel(
      mlir::GreedySimplifyRegionLevel::Disabled);

  pm.addPass(mlir::createSCFToControlFlowPass());

  if (pc.OptLevel == llvm::OptimizationLevel::O0)
    pm.addPass(fir::createO0CanonicalizerPass());
  else
    pm.addPass(mlir::createCanonicalizerPass(config));
  pm.addPass(fir::createSimplifyRegionLite());
  if (!pc.SkipConvertComplexPow)
    pm.addPass(fir::createConvertComplexPow());
  pm.addPass(mlir::createCSEPass());

  if (pc.OptLevel != llvm::OptimizationLevel::O0)
    pm.addPass(fir::createSetRuntimeCallAttributes());
}

/// Create a pass pipeline for running default optimization passes for
/// incremental conversion of FIR.
///
/// \param pm - MLIR pass manager that will hold the pipeline definition
void createDefaultFIROptimizerPassPipeline(mlir::PassManager &pm,
                                           MLIRToLLVMPassPipelineConfig &pc) {
  pc.invokeFIROptEarlyEPCallbacks(pm, pc.OptLevel);
  createDefaultFIRPreCFGOptimizerPassPipeline(pm, pc);
  fir::addCfgConversionPass(pm, pc);
  createDefaultFIRPostCFGOptimizerPassPipeline(pm, pc);
  pc.invokeFIROptLastEPCallbacks(pm, pc.OptLevel);
}

/// Create a pass pipeline for lowering from HLFIR to FIR
///
/// \param pm - MLIR pass manager that will hold the pipeline definition
/// \param enableOpenMP - whether OpenMP lowering is enabled
/// \param config - pipeline config (OptLevel, etc.)
void createHLFIRToFIRPassPipeline(mlir::PassManager &pm,
                                  EnableOpenMP enableOpenMP,
                                  const MLIRToLLVMPassPipelineConfig &config) {
  llvm::OptimizationLevel optLevel = config.OptLevel;

  config.invokeHLFIROptEarlyEPCallbacks(pm, optLevel);

  if (config.optimizeArrayExpression) {
    addNestedPassToAllTopLevelOperations<PassConstructor>(
        pm, hlfir::createExpressionSimplification);
    addCanonicalizerPassWithoutRegionSimplification(pm);
    addNestedPassToAllTopLevelOperations(pm, [&]() {
      return hlfir::createSimplifyHLFIRIntrinsics(
          {/*allowNewSideEffects=*/false, config.fpMaxminBehavior,
           /*onlySum=*/false, config.CompensatedSum});
    });
  } else {
    addNestedPassToAllTopLevelOperations(pm, [&]() {
      return hlfir::createSimplifyHLFIRIntrinsics(
          {/*allowNewSideEffects=*/false, config.fpMaxminBehavior,
           /*onlySum=*/true, config.CompensatedSum});
    });
  }

  addNestedPassToAllTopLevelOperations<PassConstructor>(
      pm, hlfir::createInlineElementals);
  addNestedPassToAllTopLevelOperations<PassConstructor>(
      pm, hlfir::createSeparateAllocatableAssign);
  if (config.optimizeArrayExpression) {
    addCanonicalizerPassWithoutRegionSimplification(pm);
    pm.addPass(mlir::createCSEPass());
    // Run SimplifyHLFIRIntrinsics pass late after CSE,
    // and allow introducing operations with new side effects.
    addNestedPassToAllTopLevelOperations(pm, [&]() {
      return hlfir::createSimplifyHLFIRIntrinsics(
          {/*allowNewSideEffects=*/true, config.fpMaxminBehavior,
           /*onlySum=*/false, config.CompensatedSum});
    });
    addNestedPassToAllTopLevelOperations<PassConstructor>(
        pm, hlfir::createPropagateFortranVariableAttributes);
    addNestedPassToAllTopLevelOperations<PassConstructor>(
        pm, hlfir::createOptimizedBufferization);
    addNestedPassToAllTopLevelOperations<PassConstructor>(
        pm, hlfir::createInlineHLFIRAssign);

    if (optLevel == llvm::OptimizationLevel::O3) {
      addNestedPassToAllTopLevelOperations<PassConstructor>(
          pm, hlfir::createInlineHLFIRCopy);
    }
  } else {
    // Always attempt to inline scalar-to-array assignments, even when other
    // array operations are left to the runtime.
    addNestedPassToAllTopLevelOperations(pm, [&]() {
      return hlfir::createInlineHLFIRAssign({/*onlyScalarRHS=*/true});
    });
  }
  pm.addPass(hlfir::createLowerHLFIROrderedAssignments(
      {/*tryFusingAssignments=*/config.optimizeArrayExpression}));

  config.invokeHLFIROptLastEPCallbacks(pm, optLevel);

  pm.addPass(hlfir::createLowerHLFIRIntrinsics());

  hlfir::BufferizeHLFIROptions bufferizeOptions;
  // When expanding array operations, avoid running any of the loops resulting
  // from hlfir.elemental lowering, if the result is an empty array.
  // This helps to avoid long running loops for elementals with
  // shapes like (0, HUGE).
  if (config.optimizeArrayExpression)
    bufferizeOptions.optimizeEmptyElementals = true;
  pm.addPass(hlfir::createBufferizeHLFIR(bufferizeOptions));
  // Run hlfir.assign inlining again after BufferizeHLFIR,
  // because the latter may introduce new hlfir.assign operations,
  // e.g. for copying an array into a temporary due to
  // hlfir.associate.
  // TODO: we can remove the previous InlineHLFIRAssign, when
  // FIR AliasAnalysis is good enough to say that a temporary
  // array does not alias with any user object.
  if (config.optimizeArrayExpression)
    addNestedPassToAllTopLevelOperations<PassConstructor>(
        pm, hlfir::createInlineHLFIRAssign);
  pm.addPass(hlfir::createConvertHLFIRtoFIR());
  switch (enableOpenMP) {
  case EnableOpenMP::Full:
    pm.addPass(flangomp::createLowerWorkshare());
    pm.addPass(flangomp::createLowerWorkdistribute());
    break;
  case EnableOpenMP::Simd:
    pm.addPass(flangomp::createSimdOnlyPass());
    break;
  case EnableOpenMP::None:
    break;
  }
}

/// Create a pass pipeline for handling certain OpenMP transformations needed
/// prior to FIR lowering.
///
/// WARNING: These passes must be run immediately after the lowering to ensure
/// that the FIR is correct with respect to OpenMP operations/attributes.
///
/// \param pm - MLIR pass manager that will hold the pipeline definition.
/// \param isTargetDevice - Whether code is being generated for a target device
/// rather than the host device.
void createOpenMPFIRPassPipeline(mlir::PassManager &pm,
                                 OpenMPFIRPassPipelineOpts opts) {
  using DoConcurrentMappingKind =
      Fortran::frontend::CodeGenOptions::DoConcurrentMappingKind;

  // None of the passes below apply to simd constructs, so skip them.
  if (opts.isSimdOnly)
    return;

  if (opts.doConcurrentMappingKind != DoConcurrentMappingKind::DCMK_None)
    pm.addPass(flangomp::createDoConcurrentConversionPass(
        opts.doConcurrentMappingKind == DoConcurrentMappingKind::DCMK_Device));

  // The MapsForPrivatizedSymbols and AutomapToTargetDataPass pass need to run
  // before MapInfoFinalizationPass because they create new MapInfoOp
  // instances, typically for descriptors. MapInfoFinalizationPass adds
  // MapInfoOp instances for the descriptors underlying data which is necessary
  // to access the data on the offload target device.
  pm.addPass(flangomp::createMapsForPrivatizedSymbolsPass());
  pm.addPass(flangomp::createAutomapToTargetDataPass());
  pm.addPass(flangomp::createMapInfoFinalizationPass());

  pm.addPass(flangomp::createGenericLoopConversionPass());
  if (opts.isTargetDevice)
    pm.addPass(flangomp::createIndirectCallLookupPass());
}

void createDebugPasses(mlir::PassManager &pm,
                       const MLIRToLLVMPassPipelineConfig &config,
                       llvm::StringRef inputFilename) {
  if (config.DebugInfo != llvm::codegenoptions::NoDebugInfo)
    addDebugInfoPass(pm, config, inputFilename);
}

void createDefaultFIRCodeGenPassPipeline(mlir::PassManager &pm,
                                         MLIRToLLVMPassPipelineConfig config,
                                         llvm::StringRef inputFilename) {
  pm.addPass(fir::createMIFOpConversion());
  fir::addBoxedProcedurePass(pm, config.EnableSafeTrampoline);
  if (config.OptLevel != llvm::OptimizationLevel::O0 && config.AliasAnalysis &&
      !disableFirAliasTags && !useOldAliasTags)
    pm.addPass(fir::createAddAliasTags());
  addNestedPassToAllTopLevelOperations<PassConstructor>(
      pm, fir::createAbstractResultOpt);
  addPassToGPUModuleOperations<PassConstructor>(pm,
                                                fir::createAbstractResultOpt);
  pm.addPass(fir::createRematerializeFIRBoxOpsPass());
  // Do not run CSE between rematerialization and FIR-to-LLVM lowering. CSE will
  // undo the createRematerializeFIRBoxOps pass.
  // LLVM-level CSE can clean up redundant operations after FIR box conversion
  // has materialized region-local allocas.
  fir::addCodeGenRewritePass(
      pm, (config.DebugInfo != llvm::codegenoptions::NoDebugInfo));
  fir::addExternalNameConversionPass(pm, config.Underscoring);
  fir::createDebugPasses(pm, config, inputFilename);
  bool runOMPNonSimdPasses = config.EnableOpenMP && !config.EnableOpenMPSimd;
  if (runOMPNonSimdPasses) {
    // Identify device callees before target ABI rewriting. Host-only functions
    // may use types unsupported by the device and are filtered out later.
    pm.addPass(mlir::omp::createMarkDeclareTargetPass());
  }
  fir::addTargetRewritePass(pm, runOMPNonSimdPasses);
  fir::addCompilerGeneratedNamesConversionPass(pm);

  if (config.VScaleMin != 0)
    pm.addPass(fir::createVScaleAttr({config.VScaleMin, config.VScaleMax}));

  // Add function attributes
  mlir::LLVM::framePointerKind::FramePointerKind framePointerKind;

  if (config.FramePointerKind == llvm::FramePointerKind::NonLeaf)
    framePointerKind = mlir::LLVM::framePointerKind::FramePointerKind::NonLeaf;
  else if (config.FramePointerKind == llvm::FramePointerKind::All)
    framePointerKind = mlir::LLVM::framePointerKind::FramePointerKind::All;
  else if (config.FramePointerKind == llvm::FramePointerKind::Reserved)
    framePointerKind = mlir::LLVM::framePointerKind::FramePointerKind::Reserved;
  else if (config.FramePointerKind == llvm::FramePointerKind::NonLeafNoReserve)
    framePointerKind =
        mlir::LLVM::framePointerKind::FramePointerKind::NonLeafNoReserve;
  else
    framePointerKind = mlir::LLVM::framePointerKind::FramePointerKind::None;

  mlir::LLVM::uwtable::UWTableKind uwtableKind;
  if (config.UnwindTables == llvm::UWTableKind::Sync)
    uwtableKind = mlir::LLVM::uwtable::UWTableKind::Sync;
  else if (config.UnwindTables == llvm::UWTableKind::Async)
    uwtableKind = mlir::LLVM::uwtable::UWTableKind::Async;
  else
    uwtableKind = mlir::LLVM::uwtable::UWTableKind::None;

  // TODO: re-enable setNoAlias by default (when optimizing for speed) once
  // function specialization is fixed.
  bool setNoAlias = forceNoAlias;
  bool setNoCapture = config.OptLevel != llvm::OptimizationLevel::O0;
  bool setReadOnly = config.OptLevel != llvm::OptimizationLevel::O0;

  pm.addPass(fir::createFunctionAttr(
      {framePointerKind, config.InstrumentFunctionEntry,
       config.InstrumentFunctionExit, config.NoInfsFPMath, config.NoNaNsFPMath,
       config.ApproxFuncFPMath, config.NoSignedZerosFPMath, config.UnsafeFPMath,
       config.Reciprocals, config.PreferVectorWidth, config.UseSampleProfile,
       config.DisableTailCalls, config.UniqueInternalLinkageNames,
       /*tuneCPU=*/"", setNoCapture, setNoAlias, setReadOnly, uwtableKind}));

  if (config.EnableOpenMP) {
    pm.addNestedPass<mlir::func::FuncOp>(
        flangomp::createLowerNontemporalPass());
  }

  if (runOMPNonSimdPasses)
    pm.addPass(flangomp::createUnimplementedDeviceCheckPass());

  fir::addFIRToLLVMPass(pm, config);
  pm.addPass(fir::createEmitMIFGlobalCtors());

  if (runOMPNonSimdPasses) {
    // Since some math operations may be converted to function calls by the
    // ConvertMathToFuncs pass, we need to run the implicit declare_target
    // propagation and dependent passes late in the pipeline.
    pm.addPass(mlir::omp::createMarkDeclareTargetPass());

    // First remove host-only functions from target device modules, and then
    // clean up any remaining host functions holding target regions to only
    // contain the bare minimum host operations needed for target device
    // compilation. These passes must always run back to back to ensure no
    // temporary poison values, introduced by the first pass, cause other passes
    // to encounter UB before the second pass removes them.
    pm.addPass(mlir::omp::createFunctionFilteringPass());
    pm.addPass(mlir::omp::createHostOpFilteringPass());

    // Convert applicable OpenMP stack allocations to shared memory allocations
    // for GPU targets. This pass must run after any alloca-generating passes to
    // ensure all are adequately accounted for.
    pm.addPass(mlir::omp::createStackToSharedPass());
  }
}

/// Create a pass pipeline for lowering from MLIR to LLVM IR
///
/// \param pm - MLIR pass manager that will hold the pipeline definition
/// \param optLevel - optimization level used for creating FIR optimization
///   passes pipeline
void createMLIRToLLVMPassPipeline(mlir::PassManager &pm,
                                  MLIRToLLVMPassPipelineConfig &config,
                                  llvm::StringRef inputFilename) {
  if (config.EnableOpenACC)
    fir::acc::populateHLFIROpenACCPassPipeline(pm);

  fir::EnableOpenMP enableOpenMP = fir::EnableOpenMP::None;
  if (config.EnableOpenMP)
    enableOpenMP = fir::EnableOpenMP::Full;
  if (config.EnableOpenMPSimd)
    enableOpenMP = fir::EnableOpenMP::Simd;
  fir::createHLFIRToFIRPassPipeline(pm, enableOpenMP, config);

  // Add default optimizer pass pipeline.
  fir::createDefaultFIROptimizerPassPipeline(pm, config);

  // Add codegen pass pipeline.
  fir::createDefaultFIRCodeGenPassPipeline(pm, config, inputFilename);

  // Run a pass to prepare for translation of delayed privatization in the
  // context of deferred target tasks.
  if (enableOpenMP == EnableOpenMP::Full) {
    addPassConditionally(pm, disableFirToLlvmIr, [&]() {
      return mlir::omp::createPrepareForOMPOffloadPrivatizationPass();
    });
  }
}

/// Register the passes used in flang's MLIR pass pipeline so that
/// --mlir-print-ir-before=<pass> and --mlir-print-ir-after=<pass> work.
/// Must be called BEFORE mlir::registerPassManagerCLOptions() because
/// that function creates the PassNameCLParser which snapshots the pass
/// registry during initialization.
void registerFlangPipelinePasses() {
  mlir::PassRegistration<Fortran::lower::VerifierPass>();

  // MLIR core passes used in the pipeline.
  mlir::registerCSEPass();
  mlir::registerCanonicalizerPass();
  mlir::registerInlinerPass();

  // MLIR conversion passes used in the pipeline.
  mlir::registerPass([] { return mlir::createSCFToControlFlowPass(); });
  mlir::registerPass([] { return mlir::createConvertMathToFuncs(); });
  mlir::registerPass([] { return mlir::createConvertComplexToStandardPass(); });
  mlir::registerPass([] { return mlir::createConvertMathToLLVMPass(); });
  mlir::registerPass([] { return mlir::createConvertACCToLLVMPass(); });
  mlir::LLVM::registerLLVMAddComdats();
  mlir::registerPass([] { return mlir::createReconcileUnrealizedCastsPass(); });

  // FIR, HLFIR, and OpenMP passes.
  fir::registerOptCodeGenPasses();
  fir::registerOptTransformPasses();
  hlfir::registerHLFIRPasses();
  flangomp::registerFlangOpenMPPasses();
  fir::acc::registerFIROpenACCPasses();
}

} // namespace fir
