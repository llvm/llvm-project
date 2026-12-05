get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

set(LLVM_LINK_COMPONENTS
  TargetParser
)

set(LIBS
  CUFAttrs
  CUFDialect
  FIRBuilder
  FIRAnalysis
  FIRCodeGen
  FIRCodeGenDialect
  FIRDialect
  FIRDialectSupport
  FIROpenACCAnalysis
  FIROpenACCSupport
  FIRSupport
  FIRTransforms
  HLFIRDialect
  MIFDialect
  flangPasses
)

add_flang_unittest(FlangOptimizerTests
  Builder/CharacterTest.cpp
  Builder/ComplexTest.cpp
  Builder/DoLoopHelperTest.cpp
  Builder/FIRBuilderTest.cpp
  Builder/HLFIRToolsTest.cpp
  Builder/Runtime/AllocatableTest.cpp
  Builder/Runtime/AssignTest.cpp
  Builder/Runtime/CommandTest.cpp
  Builder/Runtime/CharacterTest.cpp
  Builder/Runtime/DerivedTest.cpp
  Builder/Runtime/IntrinsicsTest.cpp
  Builder/Runtime/NumericTest.cpp
  Builder/Runtime/ReductionTest.cpp
  Builder/Runtime/StopTest.cpp
  Builder/Runtime/TransformationalTest.cpp
  OpenACC/FIROpenACCGlobalVariableInterfaceTest.cpp
  OpenACC/FIROpenACCCallLikeOpInterfaceTest.cpp
  OpenACC/FIROpenACCStoreLikeOpInterfaceTest.cpp
  OpenACC/FIROpenACCPointerLikeTypeInterfaceTest.cpp
  OpenACC/FIROpenACCSupportAnalysisTest.cpp
  AliasAnalysisCacheTest.cpp
  AliasAnalysisPublicationTest.cpp
  AliasAnalysisRecursiveEffectsCacheTest.cpp
  FIRCallInterfaceTest.cpp
  FIRContextTest.cpp
  FIRTypesTest.cpp
  FortranObjectStoreOpInterfaceTest.cpp
  FortranVariableTest.cpp
  HLFIRExtensionPointsTest.cpp
  InternalNamesTest.cpp
  KindMappingTest.cpp
  RTBuilder.cpp
DEPENDS
  CUFDialect
  FIRDialect
  FIRSupport
  HLFIRDialect
  MIFDialect)

if(NOT FLANG_STANDALONE_BUILD)
  add_dependencies(FlangOptimizerTests
    ${dialect_libs})
endif()

target_link_libraries(FlangOptimizerTests
  PRIVATE
  ${LIBS})
mlir_target_link_libraries(FlangOptimizerTests
  PRIVATE
  ${dialect_libs}
  ${extension_libs}
  MLIROpenACCDialect
  MLIROpenACCUtils
  )
