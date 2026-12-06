set(LLVM_LINK_COMPONENTS
  AsmParser
  BitWriter
  BPFCodeGen
  BPFDesc
  BPFInfo
  Core
  MC
  Passes
  Support
  Target
  TargetParser
  )

add_llvm_target_unittest(BPFTests
  PassthroughTest.cpp
  )
