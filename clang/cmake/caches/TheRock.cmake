# This file sets up a CMakeCache for the ROCm LLVM toolchain shipped by TheRock.
#
#   compiler  amdllvm, which provides amdclang, amdflang, and the other amd*
#             tools, and the ROCm device libraries.
#   dev       The SPIR-V translator's library, headers, and pkg-config file.
#   tools     amd-llvm-spirv, the SPIR-V translator, and sqtt-marker, an LLVM
#             plugin that inserts thread trace markers. LLVM plugins do not
#             work on Windows.
#
# It also builds the host compiler-rt for i386 and enables GPU support in the
# host sanitizers.
#
# Options read by this file must be passed before -C:
#   LLVM_EXTERNAL_SPIRV_LLVM_TRANSLATOR_SOURCE_DIR
#       Required. Source of the SPIR-V translator, ROCm/SPIRV-LLVM-Translator.
#   SANITIZER_AMDGPU
#       Optional. Enables GPU support in the host sanitizers.
#   SANITIZER_HSA_INCLUDE_PATH
#       Deprecated alias for SANITIZER_AMDGPU.
#   THEROCK_SANITIZER
#       Optional. When ASAN, HOST_ASAN, or TSAN, host runtimes are built with
#       -gdwarf-4 so dwz can process the packages.
#   THEROCK_COMPILER_RT_DEBUG
#       Optional. COMPILER_RT_DEBUG on Windows. BUILTINS_<triple>_COMPILER_RT_DEBUG
#       and RUNTIMES_<triple>_COMPILER_RT_DEBUG elsewhere.
#   THEROCK_ENABLE_CLANG_CIR
#       Optional. Sets CLANG_ENABLE_CIR. ROCm.cmake reads it to choose where the
#       MLIR distribution goes, so it is set before ROCm.cmake is included.

if(NOT LLVM_EXTERNAL_SPIRV_LLVM_TRANSLATOR_SOURCE_DIR)
  message(FATAL_ERROR "LLVM_EXTERNAL_SPIRV_LLVM_TRANSLATOR_SOURCE_DIR must point to the SPIR-V translator source")
endif()

get_filename_component(_THEROCK_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

# FORCE so a reconfigure with a different THEROCK_ENABLE_CLANG_CIR replaces
# the cached value. Only the superbuild passes this variable.
if(DEFINED THEROCK_ENABLE_CLANG_CIR)
  set(CLANG_ENABLE_CIR "${THEROCK_ENABLE_CLANG_CIR}" CACHE BOOL "" FORCE)
endif()

include(${CMAKE_CURRENT_LIST_DIR}/ROCm.cmake)

# amdclang, amdclang++, amdflang, amdlld, ...
set(CLANG_ENABLE_AMDCLANG ON CACHE BOOL "")

set(LLVM_EXTERNAL_ROCM_DEVICE_LIBS_SOURCE_DIR "${_THEROCK_ROOT}/amd/device-libs" CACHE PATH "")
set(LLVM_EXTERNAL_SQTT_MARKER_SOURCE_DIR "${_THEROCK_ROOT}/amd/sqtt-marker" CACHE PATH "")
if(CMAKE_HOST_WIN32)
  set(LLVM_EXTERNAL_PROJECTS "rocm-device-libs;spirv-llvm-translator" CACHE STRING "")
else()
  set(LLVM_EXTERNAL_PROJECTS "rocm-device-libs;spirv-llvm-translator;sqtt-marker" CACHE STRING "")
endif()

set_property(CACHE LLVM_compiler_DISTRIBUTION_COMPONENTS APPEND PROPERTY VALUE
  amdllvm
  device-libs)
# The translator's library, LLVMSPIRVAMDLib, is in llvm-libraries.
set_property(CACHE LLVM_dev_DISTRIBUTION_COMPONENTS APPEND PROPERTY VALUE
  spirv-llvm-translator)
set_property(CACHE LLVM_tools_DISTRIBUTION_COMPONENTS APPEND PROPERTY VALUE
  amd-llvm-spirv)

if(NOT CMAKE_HOST_WIN32)
  # CIR installs MLIR aggregate objects and exports them from the Clang
  # package. artifact-amd-llvm.toml excludes those objects, so consumers
  # fail if the export remains. CACHE+FORCE so MLIR's default of 1 does
  # not replace OFF under CMP0126 OLD, including on reconfigure.
  set(MLIR_INSTALL_AGGREGATE_OBJECTS OFF CACHE BOOL
    "Disable installation of MLIR aggregate object libraries" FORCE)

  set_property(CACHE LLVM_tools_DISTRIBUTION_COMPONENTS APPEND PROPERTY VALUE
    sqtt-marker)

  # Builds compiler-rt for every architecture the host compiler supports.
  # Per-target builds only see BUILTINS_<triple>_* and RUNTIMES_<triple>_*.
  # FORCE so a later -DTHEROCK_COMPILER_RT_DEBUG=ON replaces a cached OFF.
  if(NOT DEFINED THEROCK_COMPILER_RT_DEBUG)
    set(THEROCK_COMPILER_RT_DEBUG OFF)
  endif()
  foreach(_triple ${ROCM_HOST_TRIPLE} ${ROCM_DEVICE_TRIPLE})
    set(BUILTINS_${_triple}_COMPILER_RT_DEBUG "${THEROCK_COMPILER_RT_DEBUG}"
      CACHE BOOL "" FORCE)
    set(RUNTIMES_${_triple}_COMPILER_RT_DEBUG "${THEROCK_COMPILER_RT_DEBUG}"
      CACHE BOOL "" FORCE)
  endforeach()

  set(BUILTINS_${ROCM_HOST_TRIPLE}_COMPILER_RT_DEFAULT_TARGET_ONLY OFF CACHE BOOL "")
  set(RUNTIMES_${ROCM_HOST_TRIPLE}_COMPILER_RT_DEFAULT_TARGET_ONLY OFF CACHE BOOL "")

  # Prefer CONFIG mode for runtime ExternalProjects. LLVM's FindZSTD.cmake is
  # found in module mode and fails to locate TheRock's zstd package.
  # Must use RUNTIMES_<triple>_* (not RUNTIMES_CMAKE_ARGS): with
  # LLVM_RUNTIME_TARGETS set, only runtime_register_target() runs, and that
  # path never expands RUNTIMES_CMAKE_ARGS.
  set(RUNTIMES_${ROCM_HOST_TRIPLE}_CMAKE_FIND_PACKAGE_PREFER_CONFIG ON CACHE BOOL "")

  # dwz does not fully support DWARF5 ("Unknown debugging section
  # .debug_str_offsets"). Force DWARF4 for sanitizer host runtimes.
  if(THEROCK_SANITIZER STREQUAL "ASAN" OR THEROCK_SANITIZER STREQUAL "HOST_ASAN" OR THEROCK_SANITIZER STREQUAL "TSAN")
    set(RUNTIMES_${ROCM_HOST_TRIPLE}_CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -gdwarf-4" CACHE STRING "" FORCE)
    set(RUNTIMES_${ROCM_HOST_TRIPLE}_CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -gdwarf-4" CACHE STRING "" FORCE)
  endif()

  # libomp is loaded from several depths below <rocm>, e.g. lib/llvm/lib/<triple>.
  set(RUNTIMES_${ROCM_HOST_TRIPLE}_LIBOMP_INSTALL_RPATH "$ORIGIN:$ORIGIN/../lib:$ORIGIN/../../lib:$ORIGIN/../../../lib:$ORIGIN/../../../../lib" CACHE STRING "")
  set(RUNTIMES_${ROCM_HOST_TRIPLE}_LIBOMPTARGET_NO_SANITIZER_AMDGPU ON CACHE BOOL "")
  if(SANITIZER_AMDGPU OR SANITIZER_HSA_INCLUDE_PATH)
    set(RUNTIMES_${ROCM_HOST_TRIPLE}_SANITIZER_AMDGPU ON CACHE BOOL "")
    set(RUNTIMES_${ROCM_HOST_TRIPLE}_SANITIZER_COMGR_INCLUDE_PATH "${_THEROCK_ROOT}/amd/comgr/include" CACHE PATH "")
  endif()
else()
  # Default-target builtins and runtimes forward COMPILER_RT_*.
  # FORCE so a later -DTHEROCK_COMPILER_RT_DEBUG=ON replaces a cached OFF.
  if(NOT DEFINED THEROCK_COMPILER_RT_DEBUG)
    set(THEROCK_COMPILER_RT_DEBUG OFF)
  endif()
  set(COMPILER_RT_DEBUG "${THEROCK_COMPILER_RT_DEBUG}" CACHE BOOL "" FORCE)
endif()
