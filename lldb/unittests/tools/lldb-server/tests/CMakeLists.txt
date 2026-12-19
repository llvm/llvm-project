# DISABLE_PCH_REUSE: parent directory defines LLDB_SERVER and test inferior
# macros that conflict with the reused LLVM PCH.
add_lldb_unittest(LLDBServerTests
  DISABLE_PCH_REUSE
  LLGSTest.cpp
  MessageObjects.cpp
  TestBase.cpp
  TestClient.cpp

  LINK_COMPONENTS
    Support
  LINK_LIBS
    lldbHost
    lldbCore
    lldbHostHelpers
    lldbInterpreter
    lldbRegister
    lldbTarget
    lldbPluginPlatformLinux
    lldbPluginProcessGDBRemote

    LLVMTestingSupport
  )

add_dependencies(LLDBServerTests lldb-server ${ALL_LLDB_TEST_EXECUTABLES})
