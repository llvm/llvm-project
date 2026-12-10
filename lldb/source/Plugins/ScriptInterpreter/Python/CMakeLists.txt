if (APPLE AND LLVM_ENABLE_LOCAL_SUBMODULE_VISIBILITY)
  # Work around an issue with the Python headers, which have a modular include
  # inside an extern "C" block.
  remove_module_flags()
endif()

if(NOT LLDB_PYTHON_RELATIVE_PATH)
  message(FATAL_ERROR "LLDB_PYTHON_RELATIVE_PATH is not set.")
endif()
add_definitions(-DLLDB_PYTHON_RELATIVE_LIBDIR="${LLDB_PYTHON_RELATIVE_PATH}")

if(NOT LLDB_PYTHON_EXE_RELATIVE_PATH)
  message(FATAL_ERROR "LLDB_PYTHON_EXE_RELATIVE_PATH is not set.")
endif()
add_definitions(-DLLDB_PYTHON_EXE_RELATIVE_PATH="${LLDB_PYTHON_EXE_RELATIVE_PATH}")

if (LLDB_ENABLE_LIBEDIT)
  list(APPEND LLDB_LIBEDIT_LIBS LibEdit::LibEdit)
endif()

add_subdirectory(Interfaces)
if (UNIX AND ${CMAKE_SYSTEM_NAME} MATCHES "AIX")
  remove_definitions("-D_XOPEN_SOURCE=700")
  add_definitions("-D_ALL_SOURCE")
endif()


add_lldb_library(lldbPluginScriptInterpreterPython PLUGIN
set(python_plugin_sources
  PythonDataObjects.cpp
  PythonReadline.cpp
  ScriptInterpreterPython.cpp

  Interfaces/OperatingSystemPythonInterface.cpp
  Interfaces/ScriptInterpreterPythonInterfaces.cpp
  Interfaces/ScriptedFramePythonInterface.cpp
  Interfaces/ScriptedFrameProviderPythonInterface.cpp
  Interfaces/ScriptedPlatformPythonInterface.cpp
  Interfaces/ScriptedProcessPythonInterface.cpp
  Interfaces/ScriptedPythonInterface.cpp
  Interfaces/ScriptedHookPythonInterface.cpp
  Interfaces/ScriptedBreakpointPythonInterface.cpp
  Interfaces/ScriptedCommandPythonInterface.cpp
  Interfaces/ScriptedStackFrameRecognizerPythonInterface.cpp
  Interfaces/ScriptedStringSummaryPythonInterface.cpp
  Interfaces/ScriptedSyntheticChildrenPythonInterface.cpp
  Interfaces/ScriptedThreadPlanPythonInterface.cpp
  Interfaces/ScriptedThreadPythonInterface.cpp
)

if (LLDB_ENABLE_DYNAMIC_SCRIPTINTERPRETERS)
  # Shared library loaded at runtime by PluginManager. Private lldb symbols are
  # resolved via liblldb's re-exports, so lldb_private libs aren't linked here.
  # Python is dlopen'd at runtime by ScriptInterpreterRuntimeLoader, so the
  # plugin is built with allow-undefined-symbol semantics on POSIX.
  lldb_add_scriptinterpreter_dynamic_library(
    lldbPluginScriptInterpreterPython
    ${python_plugin_sources}
    LINK_LIBS
      ${LLDB_LIBEDIT_LIBS}
      liblldb
  )
  add_python_wrapper(lldbPluginScriptInterpreterPython)

  if (APPLE)
    target_link_options(lldbPluginScriptInterpreterPython PRIVATE
      "LINKER:-undefined,dynamic_lookup")
    set_target_properties(lldbPluginScriptInterpreterPython PROPERTIES
      INSTALL_NAME_DIR "@rpath/SharedFrameworks/LLDB.framework/Versions/A"
    )
  elseif (UNIX)
    target_link_options(lldbPluginScriptInterpreterPython PRIVATE
      "LINKER:--unresolved-symbols=ignore-all")
  else()
    message(SEND_ERROR "LLDB_ENABLE_DYNAMIC_SCRIPTINTERPRETERS is not supported on Windows")
  endif()

  # Static variant linked directly by unit tests. Separate compilation is
  # required so llvm::Error RTTI (ErrorInfoBase::ID) has a single address
  # shared between the test binary and the plugin code.
  add_lldb_library(lldbStaticScriptInterpreterPython
    ${python_plugin_sources}
    LINK_COMPONENTS
      Support
    LINK_LIBS
      lldbBreakpoint
      lldbCore
      lldbDataFormatters
      lldbHost
      lldbInterpreter
      lldbTarget
      lldbValueObject
      ${Python3_LIBRARIES}
      ${LLDB_LIBEDIT_LIBS}
  )
  target_include_directories(lldbStaticScriptInterpreterPython
    PUBLIC ${Python3_INCLUDE_DIRS})
  target_link_directories(lldbStaticScriptInterpreterPython
    PUBLIC ${Python3_LIBRARY_DIRS})
else()
  if (WIN32 AND LLDB_ENABLE_PYTHON_LIMITED_API)
    if (TARGET Python3::SABIModule)
      set(python_link_libs Python3::SABIModule)
    elseif (Python3_SABI_LIBRARIES)
      # FindPython3 didn't run because the Python3_* variables were provided
      # manually (e.g. when cross compiling).
      set(python_link_libs ${Python3_SABI_LIBRARIES})

      # Add the library directories to make pyconfig.h's `#pragma comment(lib, "python3.lib")` work.
      set(python_lib_dirs ${Python3_SABI_LIBRARY_DIRS})
    elseif (MINGW)
      # MSVC can still rely on pyconfig.h's #pragma comment(lib, ...), but
      # MinGW ignores it.
      message(SEND_ERROR "LLDB_ENABLE_PYTHON_LIMITED_API on MinGW requires the Python stable ABI library (libpython3.dll.a), set Python3_SABI_LIBRARIES")
    endif()
  else()
    # On all other platforms, always link Python3_LIBRARIES explicitly.
    set(python_link_libs ${Python3_LIBRARIES})
    set(python_lib_dirs ${Python3_LIBRARY_DIRS})
  endif()
  add_lldb_library(lldbPluginScriptInterpreterPython PLUGIN
    ${python_plugin_sources}
    LINK_COMPONENTS
      Support
    LINK_LIBS
      lldbBreakpoint
      lldbCore
      lldbDataFormatters
      lldbHost
      lldbInterpreter
      lldbTarget
      lldbValueObject
      ${python_link_libs}
      ${LLDB_LIBEDIT_LIBS}
  )
  target_link_directories(lldbPluginScriptInterpreterPython PUBLIC ${python_lib_dirs})
endif()

target_include_directories(lldbPluginScriptInterpreterPython
  PUBLIC ${Python3_INCLUDE_DIRS})
