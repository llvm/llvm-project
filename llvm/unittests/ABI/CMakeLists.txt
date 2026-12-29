set(LLVM_LINK_COMPONENTS
  ABI
  Core
  Support
  )

add_llvm_unittest(ABITests
  AArch64TargetInfoTest.cpp
  IRTypeMapperTest.cpp
  FunctionInfoTest.cpp
  TargetInfoTest.cpp
  AMDGPUTargetInfoTest.cpp
  SPIRVTargetInfoTest.cpp
  SystemZTargetInfoTest.cpp
  X86TargetInfoTest.cpp
  TypesTest.cpp
  )
