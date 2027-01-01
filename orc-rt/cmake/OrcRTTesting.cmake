# Tools to resolve as CMake targets (in-tree target -> pre-installed IMPORTED
# target -> on-demand ExternalProject IMPORTED target in standalone builds).
set(ORC_RT_LLVM_TOOLS
  "FileCheck;not;split-file;llvm-jitlink;llvm-mc"
  CACHE STRING
  "LLVM tools to resolve (and build on demand when missing in standalone builds).")

# Keep track if we have all required dependencies.
set(ORC_RT_LLVM_TOOLS_AVAILABLE TRUE)

set(_orc_rt_explicit_tools_dir FALSE)
if (DEFINED ORC_RT_LLVM_TOOLS_DIR AND NOT ORC_RT_LLVM_TOOLS_DIR STREQUAL "")
  set(_orc_rt_explicit_tools_dir TRUE)
elseif (DEFINED LLVM_BINARY_DIR)
  cmake_path(APPEND ORC_RT_LLVM_TOOLS_DIR "${LLVM_BINARY_DIR}" "bin")
endif()

if (TARGET utils/llvm-lit/all)
   list(APPEND ORC_RT_TEST_DEPS utils/llvm-lit/all)
endif()

# Required tools for regression tests; lit's use_default_substitutions() also
# fatally requires `count`.
set(_orc_rt_required_tools FileCheck not split-file)
set(_orc_rt_tools_to_resolve ${ORC_RT_LLVM_TOOLS})
foreach(_tool IN LISTS _orc_rt_required_tools)
  if (NOT _tool IN_LIST _orc_rt_tools_to_resolve)
    list(APPEND _orc_rt_tools_to_resolve ${_tool})
  endif()
endforeach()
if (NOT "count" IN_LIST _orc_rt_tools_to_resolve)
  list(APPEND _orc_rt_tools_to_resolve count)
endif()

set(_orc_rt_discovered_dir "")
set(_orc_rt_missing_tools)
set(_orc_rt_imported_tools)

foreach(_tool IN LISTS _orc_rt_tools_to_resolve)
  if (TARGET ${_tool})
    # 1. In-tree LLVM build target: reuse as-is.
    list(APPEND ORC_RT_TEST_DEPS ${_tool})
    continue()
  endif()

  string(TOUPPER "${_tool}" _tool_upper)
  string(REPLACE "-" "_" _tool_upper "${_tool_upper}")
  set(_var "ORC_RT_${_tool_upper}_EXECUTABLE")

  # 2. Search for a pre-installed binary and wrap it as an IMPORTED target.
  if (_orc_rt_explicit_tools_dir)
    find_program(${_var}
      NAMES ${_tool}
      HINTS "${ORC_RT_LLVM_TOOLS_DIR}"
      NO_DEFAULT_PATH)
  elseif (DEFINED LLVM_BINARY_DIR)
    find_program(${_var}
      NAMES ${_tool}
      HINTS "${ORC_RT_LLVM_TOOLS_DIR}")
  else()
    find_program(${_var}
      NAMES ${_tool}
      HINTS ${_orc_rt_discovered_dir}
      PATHS
        /opt/homebrew/opt/llvm/bin
        /usr/local/opt/llvm/bin)
  endif()

  if (${_var})
    add_executable(${_tool} IMPORTED)
    set_target_properties(${_tool} PROPERTIES
      IMPORTED_LOCATION "${${_var}}")
    list(APPEND _orc_rt_imported_tools ${_tool})
    if (NOT _orc_rt_discovered_dir)
      cmake_path(GET ${_var} PARENT_PATH _orc_rt_discovered_dir)
    endif()
  elseif (_tool IN_LIST ORC_RT_LLVM_TOOLS)
    list(APPEND _orc_rt_missing_tools ${_tool})
  endif()
endforeach()

# 3. Standalone fallback: build ONLY the missing tools via one on-demand
# ExternalProject (excluded from the default build) and expose each as an
# IMPORTED executable target depending on orc-rt-llvm-tools.
if (_orc_rt_missing_tools AND
    NOT DEFINED LLVM_BINARY_DIR AND
    EXISTS "${ORC_RT_SOURCE_DIR}/../llvm/CMakeLists.txt")
  include(ExternalProject)

  set(_orc_rt_llvm_targets "")
  if ("llvm-jitlink" IN_LIST _orc_rt_missing_tools OR
      "llvm-mc" IN_LIST _orc_rt_missing_tools)
    set(_orc_rt_llvm_targets "host")
  endif()

  set(_orc_rt_llvm_tools_build_dir "${ORC_RT_BINARY_DIR}/llvm-tools")
  set(_orc_rt_llvm_tools_bin "${_orc_rt_llvm_tools_build_dir}/bin")

  # lit's llvm_config.use_default_substitutions() fatally requires `count`.
  if (NOT TARGET count AND NOT "count" IN_LIST _orc_rt_missing_tools)
    list(APPEND _orc_rt_missing_tools count)
  endif()

  set(_orc_rt_missing_byproducts)
  foreach(_tool IN LISTS _orc_rt_missing_tools)
    list(APPEND _orc_rt_missing_byproducts
      "${_orc_rt_llvm_tools_bin}/${_tool}${CMAKE_EXECUTABLE_SUFFIX}")
  endforeach()

  ExternalProject_Add(orc-rt-llvm-tools
    SOURCE_DIR "${ORC_RT_SOURCE_DIR}/../llvm"
    BINARY_DIR "${_orc_rt_llvm_tools_build_dir}"
    STAMP_DIR "${_orc_rt_llvm_tools_build_dir}/stamp"
    TMP_DIR "${_orc_rt_llvm_tools_build_dir}/tmp"
    CMAKE_ARGS
      -DCMAKE_BUILD_TYPE=Release
      "-DLLVM_TARGETS_TO_BUILD=${_orc_rt_llvm_targets}"
      -DLLVM_INCLUDE_TESTS=OFF
      -DLLVM_INCLUDE_EXAMPLES=OFF
      -DLLVM_INCLUDE_BENCHMARKS=OFF
      -DLLVM_BUILD_TOOLS=OFF
    BUILD_COMMAND
      ${CMAKE_COMMAND} --build "${_orc_rt_llvm_tools_build_dir}"
        --target ${_orc_rt_missing_tools}
    BUILD_BYPRODUCTS ${_orc_rt_missing_byproducts}
    INSTALL_COMMAND ""
    EXCLUDE_FROM_ALL TRUE
    USES_TERMINAL_CONFIGURE TRUE
    USES_TERMINAL_BUILD TRUE
  )
  set_target_properties(orc-rt-llvm-tools PROPERTIES FOLDER "orc-rt/Tests")

  foreach(_tool IN LISTS _orc_rt_missing_tools)
    add_executable(${_tool} IMPORTED)
    set_target_properties(${_tool} PROPERTIES
      IMPORTED_LOCATION "${_orc_rt_llvm_tools_bin}/${_tool}${CMAKE_EXECUTABLE_SUFFIX}")
    add_dependencies(${_tool} orc-rt-llvm-tools)
    list(APPEND _orc_rt_imported_tools ${_tool})
    list(APPEND ORC_RT_TEST_DEPS ${_tool})
  endforeach()
  list(APPEND ORC_RT_TEST_DEPS orc-rt-llvm-tools)

  if (NOT _orc_rt_discovered_dir)
    set(ORC_RT_LLVM_TOOLS_DIR "${_orc_rt_llvm_tools_bin}")
  endif()

  message(STATUS
    "ORC-RT: registered on-demand 'orc-rt-llvm-tools' target for missing "
    "LLVM tools: ${_orc_rt_missing_tools}.")
endif()

if (_orc_rt_discovered_dir AND NOT ORC_RT_LLVM_TOOLS_DIR)
  set(ORC_RT_LLVM_TOOLS_DIR "${_orc_rt_discovered_dir}")
endif()

# Verify all required tools were resolved to a target.
foreach(_tool IN LISTS _orc_rt_required_tools)
  if (NOT TARGET ${_tool})
    string(TOUPPER "${_tool}" _tool_upper)
    string(REPLACE "-" "_" _tool_upper "${_tool_upper}")
    message(STATUS "Cannot find '${_tool}'. Please put it in your PATH, set "
                   "ORC_RT_${_tool_upper}_EXECUTABLE to its full path, or point "
                   "ORC_RT_LLVM_TOOLS_DIR to its directory.")
    set(ORC_RT_LLVM_TOOLS_AVAILABLE FALSE)
  endif()
endforeach()

# Record per-tool executable paths for lit.site.cfg.py when tools were resolved
# as IMPORTED targets (e.g. standalone or mixed pre-installed + on-demand).
set(ORC_RT_LLVM_TOOL_PATHS_PY "")
foreach(_tool IN LISTS _orc_rt_imported_tools)
  get_target_property(_tool_loc ${_tool} IMPORTED_LOCATION)
  if (_tool_loc)
    string(REPLACE "\\" "\\\\" _tool_loc_py "${_tool_loc}")
    string(APPEND ORC_RT_LLVM_TOOL_PATHS_PY "\"${_tool}\": \"${_tool_loc_py}\", ")
  endif()
endforeach()

# Add dependencies on optional tools, if they're being built alongside us.
# Tests that need these tools are gated on lit features, so they're not required.
foreach(tool clang llvm-jitlink llvm-mc)
  if (TARGET ${tool})
    get_target_property(_is_imported ${tool} IMPORTED)
    if (NOT _is_imported)
      list(APPEND ORC_RT_TEST_DEPS ${tool})
    endif()
  endif()
endforeach()
if (ORC_RT_TEST_DEPS)
  list(REMOVE_DUPLICATES ORC_RT_TEST_DEPS)
endif()

# The sysroot that the regression tests' default compilers build against: the
# one the runtime is built against, so that tests see the same system headers.
# A clang built from source doesn't find the SDK on its own on Darwin.
if (APPLE)
  set(ORC_RT_TEST_SYSROOT "${CMAKE_OSX_SYSROOT}")
  # CMake treats a CMAKE_OSX_SYSROOT containing "/" as a path, and resolves
  # anything else to one itself, except under the Xcode generator. It's empty
  # if not set (since CMake 4.0 the compiler picks its default SDK). Ask xcrun
  # for the path in the remaining cases.
  if (NOT ORC_RT_TEST_SYSROOT MATCHES "/")
    set(orc_rt_xcrun_sdk_args)
    if (ORC_RT_TEST_SYSROOT)
      set(orc_rt_xcrun_sdk_args --sdk "${ORC_RT_TEST_SYSROOT}")
    endif()
    execute_process(COMMAND xcrun ${orc_rt_xcrun_sdk_args} --show-sdk-path
      OUTPUT_VARIABLE ORC_RT_TEST_SYSROOT
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE orc_rt_xcrun_result)
    if (NOT orc_rt_xcrun_result EQUAL 0 OR
        NOT IS_DIRECTORY "${ORC_RT_TEST_SYSROOT}")
      message(WARNING "orc-rt: could not find an SDK for the regression tests; "
                      "tests that include system headers will fail. Set "
                      "CMAKE_OSX_SYSROOT to choose one.")
      set(ORC_RT_TEST_SYSROOT "")
    endif()
  endif()
else()
  set(ORC_RT_TEST_SYSROOT "${CMAKE_SYSROOT}")
endif()
