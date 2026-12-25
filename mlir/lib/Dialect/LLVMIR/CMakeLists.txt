add_subdirectory(Transforms)

add_mlir_dialect_library(MLIRLLVMDialect
  IR/FunctionCallUtils.cpp
  IR/LLVMAttrs.cpp
  IR/LLVMDialect.cpp
  IR/LLVMInterfaces.cpp
  IR/LLVMTypes.cpp
  IR/LLVMTypeSyntax.cpp
  IR/LLVMDialectBytecode.cpp
  IR/LLVMAggregateOps.cpp
  IR/LLVMArithOps.cpp
  IR/LLVMCallOps.cpp
  IR/LLVMCodeGenIntrinsicOps.cpp
  IR/LLVMConstantOps.cpp
  IR/LLVMConstrainedIntrinsicOps.cpp
  IR/LLVMConversionOps.cpp
  IR/LLVMCoroIntrinsicOps.cpp
  IR/LLVMDebugIntrinsicOps.cpp
  IR/LLVMFloatIntrinsicOps.cpp
  IR/LLVMGeneralIntrinsicOps.cpp
  IR/LLVMIntegerIntrinsicOps.cpp
  IR/LLVMMemoryIntrinsicOps.cpp
  IR/LLVMMemoryOps.cpp
  IR/LLVMModuleOps.cpp
  IR/LLVMTerminatorOps.cpp
  IR/LLVMVarArgOps.cpp
  IR/LLVMVectorIntrinsicOps.cpp
  IR/LLVMVectorOps.cpp
  IR/LLVMVPIntrinsicOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/LLVMIR

  PRECOMPILE_HEADERS
  [["mlir/Dialect/LLVMIR/pch.h"]]

  DEPENDS
  MLIRSCFToControlFlowDialectInterfaceIncGen
  MLIRLLVMDialectBytecodeIncGen
  MLIRLLVMInterfacesIncGen
  MLIRLLVMAllOpsIncGen
  MLIRLLVMOpsIncGen
  MLIRLLVMTranslationDialectInterfaceIncGen
  MLIRLLVMTypesIncGen
  intrinsics_gen
  MLIRLLVMConversionsIncGen
  MLIRLLVMIntrinsicConversionsIncGen

  LINK_COMPONENTS
  BinaryFormat
  Core

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRPtrDialect>"
  "$<COMPILE_ONLY:MLIRTransformUtils>"
  PUBLIC
  # LLVMMemoryOps.h.inc includes ViewLikeInterface.h.
  "$<COMPILE_ONLY:MLIRViewLikeInterface>"
  MLIRCallInterfaces
  MLIRControlFlowInterfaces
  MLIRDataLayoutInterfaces
  MLIRFunctionInterfaces
  MLIRInferIntRangeInterface
  MLIRInferTypeOpInterface
  MLIRIR
  MLIRMemorySlotInterfaces
  MLIRPtrMemorySpaceInterfaces
  MLIRSideEffectInterfaces
  MLIRSupport
  )

add_mlir_dialect_library(MLIRNVVMDialect
  IR/NVVMAttributes.cpp
  IR/NVVMDialect.cpp
  IR/BasicPtxBuilderInterface.cpp
  IR/NVVMRequiresSMTraits.cpp
  IR/NVVMArithOps.cpp
  IR/NVVMAsyncCopyOps.cpp
  IR/NVVMConvertOps.cpp
  IR/NVVMDataMovementOps.cpp
  IR/NVVMIndexSRegOps.cpp
  IR/NVVMMBarrierOps.cpp
  IR/NVVMMiscOps.cpp
  IR/NVVMMiscSRegOps.cpp
  IR/NVVMMmaOps.cpp
  IR/NVVMSyncOps.cpp
  IR/NVVMTcgen05Ops.cpp
  IR/NVVMWgmmaOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/LLVMIR

  # Cache the operation declarations shared by all source files. Keep this
  # specialized PCH local rather than making downstream libraries reuse it.
  DISABLE_PCH_REUSE
  PRECOMPILE_HEADERS
  [["mlir/Dialect/LLVMIR/pch.h"]]
  [["mlir/Dialect/LLVMIR/NVVMDialect.h"]]

  DEPENDS
  MLIRNVVMOpsIncGen
  MLIRNVVMConversionsIncGen
  MLIRBasicPtxBuilderInterfaceIncGen
  MLIRNVVMRequiresSMTraitsIncGen
  intrinsics_gen
  llvm_enums_gen

  LINK_COMPONENTS
  AsmParser
  Core
  TargetParser

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRConvertToLLVMInterface>"
  "$<COMPILE_ONLY:MLIRTransformUtils>"
  PUBLIC
  MLIRIR
  MLIRLLVMDialect
  MLIRGPUDialect
  MLIRSideEffectInterfaces
  MLIRInferIntRangeInterface
  )

add_mlir_dialect_library(MLIRROCDLDialect
  IR/ROCDLDialect.cpp
  IR/ROCDLTargetInfo.cpp
  IR/ROCDLBufferOps.cpp
  IR/ROCDLConvertOps.cpp
  IR/ROCDLDeprecatedOps.cpp
  IR/ROCDLDotOps.cpp
  IR/ROCDLIndexOps.cpp
  IR/ROCDLLDSDMAOps.cpp
  IR/ROCDLLaneOps.cpp
  IR/ROCDLMathOps.cpp
  IR/ROCDLMemoryOps.cpp
  IR/ROCDLMfmaOps.cpp
  IR/ROCDLSchedOps.cpp
  IR/ROCDLSyncOps.cpp
  IR/ROCDLWmmaOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/LLVMIR

  PRECOMPILE_HEADERS
  [["mlir/Dialect/LLVMIR/pch.h"]]

  DEPENDS
  MLIRROCDLOpsIncGen
  MLIRROCDLConversionsIncGen
  intrinsics_gen

  LINK_COMPONENTS
  AsmParser
  Core
  TargetParser

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRGPUBase>"
  "$<COMPILE_ONLY:MLIRTransformUtils>"
  PUBLIC
  MLIRIR
  MLIRLLVMDialect
  MLIRSideEffectInterfaces
  )

add_mlir_dialect_library(MLIRVCIXDialect
  IR/VCIXDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/LLVMIR

  DEPENDS
  MLIRVCIXOpsIncGen
  MLIRVCIXConversionsIncGen
  intrinsics_gen

  LINK_COMPONENTS
  AsmParser
  Core

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRLLVMDialect
  MLIRSideEffectInterfaces
  )

add_mlir_dialect_library(MLIRXeVMDialect
  IR/XeVMDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/LLVMIR

  DEPENDS
  MLIRXeVMOpsIncGen
  MLIRXeVMConversionsIncGen
  intrinsics_gen

  LINK_COMPONENTS
  AsmParser
  Core
  TargetParser

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRGPUBase>"
  PUBLIC
  MLIRDialectUtils
  MLIRIR
  MLIRLLVMDialect
  MLIRSideEffectInterfaces
)
