set(LLVM_LINK_COMPONENTS Dsymutil Support X86)
add_llvm_unittest(DsymutilTests
  DsymutilTest.cpp
  )
target_link_libraries(DsymutilTests PRIVATE LLVMTestingSupport)
target_compile_definitions(DsymutilTests PRIVATE
  DSYMUTIL_TEST_BINARY="${LLVM_MAIN_SRC_DIR}/test/tools/dsymutil/Inputs/basic.macho.x86_64")
