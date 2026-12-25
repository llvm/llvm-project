# Tests of lld/COFF internals that the command line cannot reach.

add_lld_unittests(LLDCOFFTests
  SymbolTableTest.cpp
)

# The internal headers of lld/COFF include the generated Options.inc.
target_include_directories(LLDCOFFTests
  PRIVATE
  ${LLD_SOURCE_DIR}/COFF
  ${LLD_BINARY_DIR}/COFF
)
add_dependencies(LLDCOFFTests COFFOptionsTableGen)

target_link_libraries(LLDCOFFTests
  PRIVATE
  lldCommon
  lldCOFF
)
