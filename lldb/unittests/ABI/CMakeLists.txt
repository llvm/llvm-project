if ("AArch64" IN_LIST LLVM_TARGETS_TO_BUILD)
  add_subdirectory(AArch64)
endif()

if ("ARM" IN_LIST LLVM_TARGETS_TO_BUILD)
  add_subdirectory(ARM)
endif()

if ("RISCV" IN_LIST LLVM_TARGETS_TO_BUILD)
  add_subdirectory(RISCV)
endif()
