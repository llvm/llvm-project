# To silence warnings caused by -Wundef in gtest/gmock headers.
add_definitions(
  -DGTEST_NO_LLVM_SUPPORT=0
  -DGTEST_LINKED_AS_SHARED_LIBRARY=0
  -DGTEST_CREATE_SHARED_LIBRARY=0)

function(add_mlir_unittest test_dirname)
  add_unittest(MLIRUnitTests ${test_dirname} ${ARGN})
endfunction()

add_subdirectory(ABI)
add_subdirectory(Analysis)
add_subdirectory(Bytecode)
add_subdirectory(CAPI)
add_subdirectory(Conversion)
add_subdirectory(Debug)
add_subdirectory(Dialect)
add_subdirectory(Interfaces)
add_subdirectory(IR)
add_subdirectory(Parser)
add_subdirectory(Pass)
add_subdirectory(Remark)
add_subdirectory(Support)
add_subdirectory(Rewrite)
add_subdirectory(TableGen)
add_subdirectory(Target)
add_subdirectory(Transforms)

if(MLIR_ENABLE_EXECUTION_ENGINE)
  add_subdirectory(ExecutionEngine)
endif()
