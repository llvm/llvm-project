add_lldb_unittest(ProcessUtilityTests
  PowerPCPCBTest.cpp
  LinuxProcMapsTest.cpp
  MemoryTagManagerAArch64MTETest.cpp
  CoreFileMemoryRangesTest.cpp

  LINK_LIBS
    lldbRegister
    lldbPluginProcessUtility
    LLVMTestingSupport)
