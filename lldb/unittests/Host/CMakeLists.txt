set (FILES
  ConnectionFileDescriptorTest.cpp
  FileActionTest.cpp
  FileCacheTest.cpp
  FileSystemTest.cpp
  FileTest.cpp
  HostInfoTest.cpp
  HostTest.cpp
  MainLoopTest.cpp
  JSONTransportTest.cpp
  NativeProcessProtocolTest.cpp
  NativeRegisterContextTest.cpp
  PipeTest.cpp
  ProcessLaunchInfoTest.cpp
  ProcessRunLockTest.cpp
  SocketAddressTest.cpp
  SocketTest.cpp
  ThreadLauncherTest.cpp
  XMLParserTest.cpp
  XMLTest.cpp
)

if (LLDB_ENABLE_PYTHON)
  list(APPEND FILES
    PythonRuntimeLoaderTest.cpp
  )
endif()

if (UNIX)
  list(APPEND FILES
    posix/HostTest.cpp
    posix/SupportTest.cpp
  )
endif()

if (LLDB_ENABLE_TERMIOS)
  list(APPEND FILES
    posix/TerminalTest.cpp
  )
endif()

if (CMAKE_SYSTEM_NAME MATCHES "Windows")
  list(APPEND FILES
    windows/PathUtilsTest.cpp
    windows/StripConPTYSequencesTest.cpp
  )
endif()

add_lldb_unittest(HostTests
  ${FILES}
  PARTIAL_SOURCES_INTENDED
  LINK_LIBS
    lldbHost
    lldbCore
    lldbRegister
    lldbUtilityHelpers
    lldbHostHelpers
    LLVMTestingSupport

  LINK_COMPONENTS
    TargetParser
  )

add_subdirectory(common)
