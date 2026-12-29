add_subdirectory(Dialect)
add_subdirectory(Transforms)

set(LLVM_OPTIONAL_SOURCES
  ConvertFromLLVMIR.cpp
  ConvertToLLVMIR.cpp
  DataLayoutExporter.cpp
  DataLayoutImporter.cpp
  DebugTranslation.cpp
  DebugImporter.cpp
  LoopAnnotationImporter.cpp
  LoopAnnotationTranslation.cpp
  LLVMImportInterface.cpp
  ModuleTranslation.cpp
  ModuleImport.cpp
  TypeToLLVM.cpp
  TypeFromLLVM.cpp
  )


add_mlir_library(MLIRLLVMIRDataLayout
  DataLayoutExporter.cpp
  DataLayoutImporter.cpp

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  MLIRDLTIDialect
  MLIRLLVMDialect
  )

add_mlir_translation_library(MLIRTargetLLVMIRExport
  DebugTranslation.cpp
  LoopAnnotationTranslation.cpp
  ModuleTranslation.cpp
  TypeToLLVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Target/LLVMIR

  DEPENDS
  intrinsics_gen
  MLIRLLVMTranslationDialectInterfaceIncGen

  LINK_COMPONENTS
  Analysis
  Core
  TransformUtils
  TargetParser

  LINK_LIBS PUBLIC
  MLIRAnalysisBase
  MLIRDLTIDialect
  MLIRLLVMDialect
  MLIRLLVMIRDataLayout
  MLIRLLVMIRTransforms
  MLIRTranslateLib
  MLIRTransformUtils
  )

add_mlir_translation_library(MLIRToLLVMIRTranslationRegistration
  ConvertToLLVMIR.cpp

  LINK_LIBS PUBLIC
  MLIRArmNeonToLLVMIRTranslation
  MLIRArmSMEToLLVMIRTranslation
  MLIRArmSVEToLLVMIRTranslation
  MLIRBuiltinToLLVMIRTranslation
  MLIRGPUToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIRNVVMToLLVMIRTranslation
  MLIROpenACCToLLVMIRTranslation
  MLIROpenMPToLLVMIRTranslation
  MLIRROCDLToLLVMIRTranslation
  MLIRPtrToLLVMIRTranslation
  MLIRSPIRVToLLVMIRTranslation
  MLIRVCIXToLLVMIRTranslation
  MLIRXeVMToLLVMIRTranslation
  )

add_mlir_translation_library(MLIRTargetLLVMIRImport
  DebugImporter.cpp
  LoopAnnotationImporter.cpp
  ModuleImport.cpp
  LLVMImportInterface.cpp
  TypeFromLLVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Target/LLVMIR

  DEPENDS
  MLIRLLVMImportDialectInterfaceIncGen

  LINK_COMPONENTS
  Core
  IRReader

  LINK_LIBS PUBLIC
  MLIRDLTIDialect
  MLIRLLVMDialect
  MLIRLLVMIRDataLayout
  MLIRTranslateLib
  )

add_mlir_translation_library(MLIRFromLLVMIRTranslationRegistration
  ConvertFromLLVMIR.cpp

  LINK_LIBS PUBLIC
  MLIRLLVMIRToLLVMTranslation
  MLIRLLVMIRToNVVMTranslation
  )
