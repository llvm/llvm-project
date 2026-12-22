add_llvm_component_group(DirectX)

set(LLVM_TARGET_DEFINITIONS DirectX.td)

llvm_tablegen(DirectXGenSubtargetInfo.inc -gen-subtarget)
llvm_tablegen(DirectXGenInstrInfo.inc -gen-instr-info)
llvm_tablegen(DirectXGenRegisterInfo.inc -gen-register-info)

set(LLVM_TARGET_DEFINITIONS DXIL.td)
llvm_tablegen(DXILOperation.inc -gen-dxil-operation)

set(LLVM_TARGET_DEFINITIONS MCTargetDesc/DirectXMCOptions.td)
llvm_tablegen(DirectXMCOptions.inc -gen-opt-parser-defs)

add_public_tablegen_target(DirectXCommonTableGen)

add_llvm_target(DirectXCodeGen
  CBufferDataLayout.cpp
  DirectXAsmPrinter.cpp
  DirectXCodeGenPassBuilder.cpp
  DirectXInstrInfo.cpp
  DirectXRegisterInfo.cpp
  DirectXSubtarget.cpp
  DirectXTargetMachine.cpp
  DirectXTargetTransformInfo.cpp
  DXILCBufferAccess.cpp
  DXILContainerGlobals.cpp
  DXILContainerPDB.cpp
  DXILDataScalarization.cpp
  DXILFinalizeLinkage.cpp
  DXILForwardHandleAccesses.cpp
  DXILFlattenArrays.cpp
  DXILIntrinsicExpansion.cpp
  DXILMemIntrinsics.cpp
  DXILOpBuilder.cpp
  DXILOpLowering.cpp
  DXILPostOptimizationValidation.cpp
  DXILPrepare.cpp
  DXILPrettyPrinter.cpp
  DXILRemoveUnusedResources.cpp
  DXILResourceAccess.cpp
  DXILResourceImplicitBinding.cpp
  DXILShaderFlags.cpp
  DXILSignatureAnalysis.cpp
  DXILTranslateMetadata.cpp
  DXILRootSignature.cpp
  DXILLegalizePass.cpp

  LINK_COMPONENTS
  Analysis
  AsmPrinter
  BinaryFormat
  CodeGen
  CodeGenTypes
  Core
  DebugInfoMSF
  DebugInfoPDB
  DXILBitWriter
  DirectXDesc
  DirectXInfo
  DirectXIRPasses
  FrontendHLSL
  IPO
  MC
  Passes
  ScalarOpts
  SelectionDAG
  Support
  Target
  TargetParser
  TransformUtils

  ADD_TO_COMPONENT
  DirectX
  )

add_subdirectory(MCTargetDesc)
add_subdirectory(TargetInfo)
add_subdirectory(DirectXIRPasses)
add_subdirectory(DXILWriter)
