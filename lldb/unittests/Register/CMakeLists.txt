set(FREEBSD_SOURCES
  Layouts/RegisterLayoutFreeBSDNativeTest.cpp)
set(NETBSD_SOURCES
  Layouts/RegisterLayoutNetBSD_x86_32Test.cpp
  Layouts/RegisterLayoutNetBSD_x86_64Test.cpp)

if (CMAKE_SYSTEM_NAME MATCHES "FreeBSD")
  list(APPEND PLATFORM_SOURCES ${FREEBSD_SOURCES})
elseif (CMAKE_SYSTEM_NAME MATCHES "NetBSD")
  list(APPEND PLATFORM_SOURCES ${NETBSD_SOURCES})
endif()

set(LLVM_OPTIONAL_SOURCES
  ${FREEBSD_SOURCES}
  ${NETBSD_SOURCES})

add_lldb_unittest(RegisterTests
  Schemas/DumpRegisterSchemaTest.cpp
  Schemas/RegisterSchemaTest.cpp
  Schemas/RegisterSchema_arcTest.cpp
  Schemas/RegisterSchema_arm32Test.cpp
  Schemas/RegisterSchema_arm64Test.cpp
  Schemas/RegisterSchema_hexagonTest.cpp
  Schemas/RegisterSchema_mipsTest.cpp
  Schemas/RegisterSchema_msp430Test.cpp
  Schemas/RegisterSchema_ppcTest.cpp
  Schemas/RegisterSchema_riscvTest.cpp
  Schemas/RegisterSchema_x86Test.cpp
  Layouts/RegisterLayoutDarwinTest.cpp
  Layouts/RegisterLayoutFreeBSD_arm32Test.cpp
  Layouts/RegisterLayoutLinux_s390xTest.cpp
  Layouts/RegisterLayoutWindows_x86Test.cpp
  Layouts/RegisterLayout_arm64Test.cpp
  Layouts/RegisterLayout_loongarch64Test.cpp
  Layouts/RegisterLayout_ppcTest.cpp
  Layouts/RegisterLayout_riscv64Test.cpp
  Layouts/RegisterLayout_x86TagWordTest.cpp
  Layouts/RegisterLayout_x86Test.cpp
  LegacyRegisterTableTest.cpp
  RegisterContextTest.cpp
  RISCV64Test.cpp
  RegisterMappingTest.cpp
  RegisterSchemaTest.cpp
  ParsedRegisterTest.cpp
  RegisterLayoutBufferTest.cpp
  RegisterLayoutTest.cpp
  RegisterTypeTest.cpp
  RegisterValueTest.cpp
  ${PLATFORM_SOURCES}

  LINK_COMPONENTS
    Support
    TargetParser
  LINK_LIBS
    lldbUtilityHelpers
    lldbRegister
    lldbUtility
    LLVMTestingSupport)
