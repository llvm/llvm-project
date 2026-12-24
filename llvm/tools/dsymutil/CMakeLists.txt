set(LLVM_TARGET_DEFINITIONS Options.td)
llvm_tablegen(Options.inc -gen-opt-parser-defs)
add_public_tablegen_target(DsymutilTableGen)

set(LLVM_LINK_COMPONENTS
  AllTargetsCodeGens
  AllTargetsDescs
  AllTargetsInfos
  Dsymutil
  Object
  Option
  Remarks
  Support
  )

add_llvm_tool(dsymutil
  dsymutil.cpp
  Reproducer.cpp

  DEPENDS
  DsymutilTableGen
  GENERATE_DRIVER
  )
