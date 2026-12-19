add_subdirectory(TargetLowering)

add_clang_library(MLIRCIRTransforms
  ACCCIRPointerSectionRewrite.cpp
  CallConvLoweringPass.cpp
  CIRCanonicalize.cpp
  CIRFoldEmptyBranches.cpp
  CIRForwardReturnSlot.cpp
  CIRMem2Reg.cpp
  CIRSimplify.cpp
  CIRTransformUtils.cpp
  CXXABILowering.cpp
  EHABILowering.cpp
  TargetLowering.cpp
  FlattenCFG.cpp
  HoistAllocas.cpp
  LoweringPrepare.cpp
  GotoSolver.cpp
  IdiomRecognizer.cpp
  LibOpt.cpp
  RecordTypeConverter.cpp
  CIRABIClassifier.cpp
  CIRABIClassifierAArch64.cpp
  CIRABIClassifierAMDGPU.cpp
  CIRABIClassifierSPIRV.cpp
  CIRABIClassifierX86_64.cpp

  DEPENDS
  CIRLowering
  MLIRCIRPassIncGen

  LINK_COMPONENTS
  ABI
  TargetParser

  LINK_LIBS PUBLIC
  clangBasic

  MLIRABI
  MLIRAnalysisBase
  MLIRDLTIDialect
  MLIRIR
  MLIRPass
  MLIRTransformUtils
  MLIRTransforms

  MLIRCIR
  MLIRCIRInterfaces
  MLIRCIRTargetLowering
  MLIROpenACCDialect
  MLIROpenACCUtils
  MLIROpenMPDialect
)
