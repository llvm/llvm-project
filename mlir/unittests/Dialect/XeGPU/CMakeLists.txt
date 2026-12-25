add_mlir_unittest(MLIRXeGPUTests
  uArchTest.cpp
)
mlir_target_link_libraries(MLIRXeGPUTests
  PRIVATE
  MLIRXeGPUuArch
)
