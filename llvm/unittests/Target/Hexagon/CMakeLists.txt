set(LLVM_LINK_COMPONENTS
  HexagonUtils
  Support
  )

add_llvm_target_unittest(HexagonTests
  HexagonRelocationTest.cpp
  )
