add_lldb_unittest(RegisterTests
  RegisterSchemaTest.cpp
  Schemas/RegisterSchemaTest.cpp
  RegisterLayoutBufferTest.cpp
  RegisterLayoutTest.cpp
  RegisterMappingTest.cpp
  LegacyRegisterTableTest.cpp
  RegisterTypeTest.cpp
  RegisterValueTest.cpp

  LINK_COMPONENTS
    Support
    TargetParser
  LINK_LIBS
    lldbRegister
    lldbUtilityHelpers
    LLVMTestingSupport
  )
