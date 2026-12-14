## BEGIN SWIFT
set(SWIFT_SOURCES PdbAstBuilderSwift.cpp)
set(LLVM_OPTIONAL_SOURCES ${SWIFT_SOURCES})
if (NOT LLDB_ENABLE_SWIFT_SUPPORT)
  unset(SWIFT_SOURCES)
else()
  set(_swift_libs_param SWIFT_LIBS swiftDemangling)
endif()
## END SWIFT

add_lldb_library(lldbPluginSymbolFileNativePDB
  CodeViewRegisterMapping.cpp
  CompileUnitIndex.cpp
  DWARFLocationExpression.cpp
  PdbAstBuilder.cpp
  PdbAstBuilderClang.cpp
  PdbFPOProgramToDWARFExpression.cpp
  PdbIndex.cpp
  PdbSymUid.cpp
  PdbUtil.cpp
  SymbolFileNativePDB.cpp
  UdtRecordCompleter.cpp
  ## BEGIN SWIFT
  ${SWIFT_SOURCES}
  ##END SWIFT

  LINK_COMPONENTS
    DebugInfoCodeView
    DebugInfoPDB
    Support
    TargetParser
  LINK_LIBS
    lldbCore
    lldbSymbol
    lldbUtility
    lldbPluginTypeSystemClang
    lldbPluginObjectFilePDB
    lldbPluginObjectFilePECOFF
  ## BEGIN SWIFT
  ${_swift_libs_param}
  ## END SWIFT
  CLANG_LIBS
    clangAST
    clangLex
  )
