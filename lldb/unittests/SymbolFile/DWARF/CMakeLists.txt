add_lldb_unittest(SymbolFileDWARFTests
  DWARFASTParserClangTests.cpp
  DWARFASTParserFortranTests.cpp
  DWARFASTParserTests.cpp
  DWARFDebugNamesIndexTest.cpp
  DWARFDIETest.cpp
  DWARFIndexCachingTest.cpp
  DWARFUnitTest.cpp
  SymbolFileDWARFTests.cpp
  XcodeSDKModuleTests.cpp
  DWARF64UnitTest.cpp

  LINK_COMPONENTS
    Support
    DebugInfoPDB
  LINK_LIBS
    lldbCore
    lldbHost
    lldbSymbol
    lldbTarget
    lldbUtility
    lldbValueObject
    lldbPluginObjectFilePECOFF
    lldbPluginSymbolFileDWARF
    lldbPluginTypeSystemClang
    lldbPluginTypeSystemFortran
    lldbPluginPlatformMacOSX
    lldbUtilityHelpers
    lldbSymbolHelpers
    LLVMTestingSupport
  )

set(test_inputs
   test-dwarf.exe
   DW_AT_default_value-test.yaml
   DW_AT_spec_decl_exists-test.yaml
   DW_TAG_variant_rust-test.yaml)

add_unittest_inputs(SymbolFileDWARFTests "${test_inputs}")
