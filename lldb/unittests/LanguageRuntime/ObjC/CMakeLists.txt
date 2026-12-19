add_lldb_unittest(LanguageRuntimeObjCTests
  AppleObjCClassDescriptorV2Test.cpp

  LINK_LIBS
    lldbPluginAppleObjCRuntime
    lldbUtility
)
