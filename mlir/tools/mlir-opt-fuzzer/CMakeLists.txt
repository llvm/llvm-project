set(LLVM_LINK_COMPONENTS
  FuzzerCLI
  Support
)
add_llvm_fuzzer(mlir-opt-fuzzer
  mlir-opt-fuzzer.cpp
  DUMMY_MAIN DummyOptFuzzer.cpp
)
mlir_target_link_libraries(mlir-opt-fuzzer
  PUBLIC
  MLIRIR
  MLIRPass
  MLIRRegisterAllDialects
  MLIRRegisterAllExtensions
  MLIRRegisterAllPasses
  MLIRSupport
)

set(MLIR_OPT_FUZZER_MUTATOR_LIBS "" CACHE STRING
    "Extra mutator libraries linked into mlir-opt-fuzzer; must be wrapped \
in -Wl,--whole-archive ... -Wl,--no-whole-archive (weak refs do not \
extract archive members)")
if(MLIR_OPT_FUZZER_MUTATOR_LIBS)
  target_link_libraries(mlir-opt-fuzzer PRIVATE ${MLIR_OPT_FUZZER_MUTATOR_LIBS})
endif()
