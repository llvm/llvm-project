set(LLVM_LINK_COMPONENTS nativecodegen AsmParser BitReader Core)

add_mlir_unittest(MLIRTargetLLVMTests
  DataLayoutRoundTrip.cpp
  ImportDataLayout.cpp
  ImportGEPInRange.cpp
  SerializeNVVMTarget.cpp
  SerializeROCDLTarget.cpp
  SerializeToLLVMBitcode.cpp
  SerializeXeVMTarget.cpp
DEPENDS
  MLIRRegisterAllDialects
)

mlir_target_link_libraries(MLIRTargetLLVMTests
  PRIVATE
  MLIRTargetLLVM
  MLIRTargetLLVMIRImport
  MLIRLLVMIRDataLayout
  MLIRDLTIDialect
  MLIRNVVMTarget
  MLIRROCDLTarget
  MLIRXeVMTarget
  MLIRGPUDialect
  MLIRNVVMDialect
  MLIRLLVMDialect
  MLIRLLVMToLLVMIRTranslation
  MLIRBuiltinToLLVMIRTranslation
  MLIRNVVMToLLVMIRTranslation
  MLIRROCDLToLLVMIRTranslation
  MLIRGPUToLLVMIRTranslation
)

if (DEFINED LLVM_NATIVE_TARGET)
  target_compile_definitions(MLIRTargetLLVMTests
    PRIVATE
    -DLLVM_NATIVE_TARGET_TEST_ENABLED=1
  )
else()
  target_compile_definitions(MLIRTargetLLVMTests
    PRIVATE
    -DLLVM_NATIVE_TARGET_TEST_ENABLED=0
  )
endif()
