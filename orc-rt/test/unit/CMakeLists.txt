add_custom_target(OrcRTUnitTests)
set_target_properties(OrcRTUnitTests PROPERTIES FOLDER "orc-rt/Tests")

# Make the targets default_gtest and default_gtest_main available.
if (COMMAND build_gtest)
  build_gtest()
elseif (NOT TARGET default_gtest)
  option(ORC_RT_USE_EXTERNAL_GTEST
    "Use a pre-installed external GTest found via find_package(GTest) in standalone builds."
    OFF)
  set(ORC_RT_GTEST_SOURCE_DIR "${ORC_RT_SOURCE_DIR}/../third-party/unittest" CACHE PATH
    "GTest/GMock source directory for standalone orc-rt unit tests.")

  if (ORC_RT_USE_EXTERNAL_GTEST OR RUNTIMES_USE_EXTERNAL_GTEST OR
      NOT EXISTS "${ORC_RT_GTEST_SOURCE_DIR}/googletest/src/gtest-all.cc")
    find_package(GTest REQUIRED)
    add_library(orc-rt-gtest INTERFACE)
    target_link_libraries(orc-rt-gtest INTERFACE GTest::gtest)
    if (TARGET GTest::gmock)
      target_link_libraries(orc-rt-gtest INTERFACE GTest::gmock)
    endif()
    add_library(default_gtest ALIAS orc-rt-gtest)
    add_library(default_gtest_main ALIAS GTest::gtest_main)
  else()
    find_package(Threads REQUIRED)
    add_library(orc-rt-gtest STATIC
      "${ORC_RT_GTEST_SOURCE_DIR}/googletest/src/gtest-all.cc"
      "${ORC_RT_GTEST_SOURCE_DIR}/googlemock/src/gmock-all.cc"
    )
    target_compile_definitions(orc-rt-gtest PUBLIC GTEST_NO_LLVM_SUPPORT=1)
    target_include_directories(orc-rt-gtest
      SYSTEM PUBLIC
        "${ORC_RT_GTEST_SOURCE_DIR}/googletest/include"
        "${ORC_RT_GTEST_SOURCE_DIR}/googlemock/include"
      PRIVATE
        "${ORC_RT_GTEST_SOURCE_DIR}/googletest"
        "${ORC_RT_GTEST_SOURCE_DIR}/googlemock"
    )
    target_link_libraries(orc-rt-gtest PUBLIC Threads::Threads)
    add_library(orc-rt-gtest-main STATIC
      "${ORC_RT_GTEST_SOURCE_DIR}/googletest/src/gtest_main.cc"
    )
    target_link_libraries(orc-rt-gtest-main PUBLIC orc-rt-gtest)
    add_library(default_gtest ALIAS orc-rt-gtest)
    add_library(default_gtest_main ALIAS orc-rt-gtest-main)
  endif()
endif()

# add_unittest from llvm toggles exceptions/rtti on windows so match
# the libs settings
set(LLVM_REQUIRES_RTTI ${ORC_RT_ENABLE_RTTI})
set(LLVM_REQUIRES_EH ${ORC_RT_ENABLE_EXCEPTIONS})

# Adds a unit test suite. Sources come first; LINK_LIBS names the object
# libraries the suite links and must come last.
function(add_orc_rt_unittest test_name)
  cmake_parse_arguments(ARG "" "" "LINK_LIBS" ${ARGN})
  if (COMMAND add_unittest)
    add_unittest(OrcRTUnitTests ${test_name} ${ARG_UNPARSED_ARGUMENTS}
      DISABLE_LLVM_LINK_LLVM_DYLIB)
  else()
    add_executable(${test_name} ${ARG_UNPARSED_ARGUMENTS})
    set_target_properties(${test_name} PROPERTIES FOLDER "orc-rt/Tests/Unit")
    target_link_libraries(${test_name} PRIVATE default_gtest_main default_gtest)
    add_dependencies(OrcRTUnitTests ${test_name})
    add_test(NAME ${test_name} COMMAND ${test_name})
  endif()
  target_compile_options(${test_name} PRIVATE ${ORC_RT_COMPILE_FLAGS})

  # Shared test helpers (CommonTestUtils.h, DirectCaller.h, ...) live at the
  # root of this directory, so tests in the layer subdirectories can include
  # them by bare name.
  target_include_directories(${test_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${test_name} PRIVATE ${ARG_LINK_LIBS})
endfunction()

if (ORC_RT_TARGET_POSIX)
  set(ORC_RT_SUPPORT_TEST_HOST_SOURCES
    support/host/ErrnoTest.cpp
  )
else()
  set(ORC_RT_SUPPORT_TEST_HOST_SOURCES)
endif()

# SupportTests links the Support objects and nothing else, so a new
# support-to-bedrock dependency shows up here as a link error rather than going
# unnoticed. BedrockTests links both, Bedrock being a Support client.
add_orc_rt_unittest(SupportTests
  ErrorMatchersTest.cpp

  support/AllocActionTest.cpp
  support/BitmaskEnumTest.cpp
  support/CAPICompileTest.c
  support/CCallbackTest.cpp
  support/CallableTraitsHelperTest.cpp
  support/CompilerTest.cpp
  support/EndianTest.cpp
  support/ErrorCAPITest.cpp
  support/ErrorExceptionInteropTest.cpp
  support/ErrorTest.cpp
  support/ExecutorAddressTest.cpp
  support/IntervalMapTest.cpp
  support/IntervalSetTest.cpp
  support/LockedAccessTest.cpp
  support/LoggingTest.cpp
  support/MacroUtilsTest.cpp
  support/ManglingTest.cpp
  support/MemoryFlagsTest.cpp
  support/ProxyTest.cpp
  support/RTTICrossDylibTest.cpp
  support/RTTITest.cpp
  support/RemoteSymbolLookupSetTest.cpp
  support/StringExtrasTest.cpp
  support/StringPoolTest.cpp
  support/SymbolLookupResultTest.cpp
  support/SymbolLookupSetTest.cpp
  support/WrapperFunctionBufferTest.cpp
  support/bind-test.cpp
  support/bit-test.cpp
  support/iterator_range-test.cpp
  support/move_only_function-test.cpp
  support/scope_exit-test.cpp
  support/span-test.cpp

  support/sps/SPSAllocActionTest.cpp
  support/sps/SPSJITDylibLookupFlagsTest.cpp
  support/sps/SPSMemoryFlagsTest.cpp
  support/sps/SPSSymbolLookupResultTest.cpp
  support/sps/SPSSymbolLookupSetTest.cpp
  support/sps/SPSWrapperFunctionBufferTest.cpp
  support/sps/SPSWrapperFunctionTest.cpp
  support/sps/SimplePackedSerializationTest.cpp

  ${ORC_RT_SUPPORT_TEST_HOST_SOURCES}

  tools/OptionParserTest.cpp

  LINK_LIBS orc-rt-support-objects
  )

# Per-host test helpers and tests, composed the way lib/ composes its per-host
# implementations; see the note in lib/bedrock/CMakeLists.txt. Tests of a
# per-host implementation live under host/<system>/, mirroring lib/. Tests of
# portable APIs live outside host/ and reach the system through the helpers,
# so they join a system's list only once it provides the helpers, and the
# implementation under test.
if (APPLE)
  set(ORC_RT_BEDROCK_TEST_APPLE_SOURCES
    bedrock/host/darwin/StandaloneMachOUnwindInfoRegistrarTest.cpp
    )
else()
  set(ORC_RT_BEDROCK_TEST_APPLE_SOURCES)
endif()

if (ORC_RT_TARGET_POSIX)
  set(ORC_RT_BEDROCK_TEST_POSIX_SOURCES
    bedrock/host/posix/DlfcnHostTest.cpp
    )
else()
  set(ORC_RT_BEDROCK_TEST_POSIX_SOURCES)
endif()

# Each library's tests link that library and the ones beneath it, and nothing
# else. A dependency on a library above shows up as a link error rather than
# going unnoticed.
add_orc_rt_unittest(BedrockTests
  bedrock/BootstrapInfoTest.cpp
  bedrock/CallAsyncAndBlockCurrentThreadTest.cpp
  bedrock/ControllerHandlerTagCTest.c
  bedrock/ControllerHandlerTagTest.cpp
  bedrock/ExecutorProcessInfoTest.cpp
  bedrock/InProcessControllerAccessTest.cpp
  bedrock/NativeDylibManagerTest.cpp
  bedrock/QueueingTaskDispatcherTest.cpp
  bedrock/SessionTest.cpp
  bedrock/SimpleNativeMemoryMapTest.cpp
  bedrock/SimpleSymbolTableTest.cpp
  bedrock/TaskDispatcherTest.cpp
  bedrock/TaskGroupTest.cpp
  bedrock/ThreadPoolTaskDispatcherTest.cpp

  bedrock/sps/CallSPSCITest.cpp
  bedrock/sps/LoaderEngineSPSCITest.cpp
  bedrock/sps/LookupInJITDylibSPSTest.cpp
  bedrock/sps/MemoryAccessSPSCITest.cpp
  bedrock/sps/NativeDylibManagerSPSCITest.cpp
  bedrock/sps/SessionSPSCITest.cpp
  bedrock/sps/SimpleNativeMemoryMapSPSCITest.cpp
  bedrock/sps/sys/posix/LoaderEngineDlfcnAdapterSPSCITest.cpp

  bedrock/host/CPUFeaturesTest.cpp
  bedrock/host/TargetTripleTest.cpp

  bedrock/sys/posix/DlfcnLoaderAdapterCTest.c
  bedrock/sys/posix/DlfcnLoaderAdapterTest.cpp

  ${ORC_RT_BEDROCK_TEST_POSIX_SOURCES}
  ${ORC_RT_BEDROCK_TEST_APPLE_SOURCES}

  LINK_LIBS orc-rt-bedrock-objects orc-rt-support-objects
  )

add_orc_rt_unittest(ConnectTests
  connect/ConnectionSpecTest.cpp
  connect/VettedPeerTest.cpp

  connect/sps/SimpleRemoteCATest.cpp

  LINK_LIBS orc-rt-connect-objects orc-rt-bedrock-objects
            orc-rt-support-objects
  )

# The socket helpers, the socket transport and TCP are POSIX-only for now, so
# their tests are too.
if (ORC_RT_TARGET_POSIX)
  add_orc_rt_unittest(ConnectSocketTests
    connect-socket/SocketHandleTest.cpp

    connect-socket/sps/SimpleRemoteCAOverSocketTest.cpp

    connect-socket/host/posix/SocketConnectorTest.cpp
    connect-socket/host/posix/SocketTestUtils.cpp

    LINK_LIBS orc-rt-connect-socket-objects orc-rt-connect-objects
              orc-rt-bedrock-objects orc-rt-support-objects
    )

  add_orc_rt_unittest(ConnectTCPTests
    connect-tcp/TCPConnectorTest.cpp
    connect-tcp/TCPTest.cpp

    connect-tcp/host/posix/TCPCloseOnExecTest.cpp
    connect-tcp/host/posix/TCPTestUtils.cpp

    connect-socket/host/posix/SocketTestUtils.cpp

    LINK_LIBS orc-rt-connect-tcp-objects orc-rt-connect-socket-objects
              orc-rt-connect-objects orc-rt-bedrock-objects
              orc-rt-support-objects
    )
endif()

# The shared test library, built in test/Inputs.
target_compile_definitions(BedrockTests PRIVATE
  "ORC_RT_TEST_DYLIB_PATH=\"$<TARGET_FILE:orc-rt-test-dylib>\"")
add_dependencies(BedrockTests orc-rt-test-dylib)

# Build a shared library for RTTICrossDylibTest. It links its own copy of the
# runtime objects, giving it a LibraryID distinct from SupportTests's, so the
# test exercises RTTI identity across a real library boundary rather than
# simulating one within a single binary. SupportTests links it directly, the
# same way any other consumer of orc-rt would.
add_library(RTTICrossDylibTestLib SHARED
  Inputs/RTTICrossDylibTestLib.cpp)

set_target_properties(RTTICrossDylibTestLib PROPERTIES
  PREFIX ""
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  DEFINE_SYMBOL ORC_RT_TEST_DLL_EXPORTS
  FOLDER "orc-rt/Tests")

target_compile_options(RTTICrossDylibTestLib PRIVATE ${ORC_RT_COMPILE_FLAGS})

target_link_libraries(RTTICrossDylibTestLib
  PRIVATE orc-rt-bedrock-objects orc-rt-support-objects)

target_link_libraries(SupportTests PRIVATE RTTICrossDylibTestLib)
