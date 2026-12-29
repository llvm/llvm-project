if (CMAKE_SYSTEM_NAME MATCHES "OpenBSD")
  add_lldb_library(lldbPluginProcessOpenBSDKernelCore PLUGIN
    ProcessOpenBSDKernelCore.cpp
    ThreadOpenBSDKernelCore.cpp

    LINK_COMPONENTS
      Support
    LINK_LIBS
      lldbCore
      lldbHost
      lldbTarget
      lldbPluginRegisterCore
      kvm
    )
endif()
