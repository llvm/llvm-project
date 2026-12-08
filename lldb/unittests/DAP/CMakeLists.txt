add_lldb_unittest(DAPTests
  ClientLauncherTest.cpp
  DAPErrorTest.cpp
  DAPLogTest.cpp
  DAPSessionManagerTest.cpp
  DAPTest.cpp
  DAPTypesTest.cpp
  FifoFilesTest.cpp
  Handler/DisconnectTest.cpp
  Handler/ContinueTest.cpp
  Handler/ModulesTest.cpp
  JSONUtilsTest.cpp
  LLDBUtilsTest.cpp
  ProtocolBaseTest.cpp
  ProtocolEventsTest.cpp
  ProtocolRequestsTest.cpp
  ProtocolTypesTest.cpp
  ProtocolUtilsTest.cpp
  ProgressEventTest.cpp
  RunInTerminalTest.cpp
  ServerTest.cpp
  TestBase.cpp
  VariablesTest.cpp

  SBAPITEST

  LINK_COMPONENTS
    Support

  LINK_LIBS
    lldbDAP
    lldbHost
    lldbUtility
    lldbUtilityHelpers
    LLVMTestingSupport
    liblldb
  )

set(test_inputs
  linux-x86_64.out.yaml
  linux-x86_64.core.yaml
  )
add_unittest_inputs(DAPTests "${test_inputs}")
