add_custom_target(OffloadUnitTests)
set_target_properties(OffloadUnitTests PROPERTIES FOLDER "Tests/UnitTests")

if (CMAKE_CROSSCOMPILING)
  # TODO: It is possible that LLVM_GTEST_RUN_UNDER defines an emulator or
  #       ssh remote command invocation; for this case provide an option to
  #       enable unittests.
  message(STATUS "Offload unittests disabled because we are cross-compiling")
  return ()
endif ()

if (NOT TARGET llvm_gtest)
  message(WARNING "Offload unittests disabled due to GTest being unavailable; "
                  "Try LLVM_INSTALL_GTEST=ON for the LLVM build")
  return ()
endif ()

set(OFFLOAD_UNITTESTS_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# For level zero kernels add small bitcode library that
# enables special spirv lowering used by SYCL and OpenMP
if("level_zero" IN_LIST LIBOMPTARGET_PLUGINS_TO_BUILD)
  # Fetch datalayout of spirv64-intel, so the small .ll module has the same
  set(spirv_dir ${CMAKE_CURRENT_BINARY_DIR}/OffloadAPI/device_code)
  set(spirv_empty_c ${spirv_dir}/spirv-empty.c)
  file(WRITE ${spirv_empty_c} "")
  execute_process(
    COMMAND ${CMAKE_CXX_COMPILER} --driver-mode=gcc --target=spirv64-intel
            -x c -S -emit-llvm ${spirv_empty_c} -o -
    OUTPUT_VARIABLE spirv_ir
    ERROR_VARIABLE spirv_err
    RESULT_VARIABLE spirv_result)
  string(REGEX MATCH "target datalayout = \"[^\"]*\"" spirv_datalayout
         "${spirv_ir}")
  if(spirv_result EQUAL 0 AND spirv_datalayout)
    # Create .ll file that exports `spirv-dynamic-local-memory` module flag
    set(spirv_flags_ll ${spirv_dir}/spirv-dynamic-local-memory.ll)
    file(WRITE ${spirv_flags_ll}
      "${spirv_datalayout}\n"
      "target triple = \"spirv64-intel\"\n"
      "!llvm.module.flags = !{!0}\n"
      "!0 = !{i32 7, !\"spirv-dynamic-local-memory\", i32 1}\n")
    set(OFFLOAD_SPIRV_FLAGS_BC ${spirv_dir}/spirv-dynamic-local-memory.bc)

    # Build llvm bitcode using .ll file created above. The bitcode
    # should be linked to all freestanding kernels for level zero plugin,
    # so they receive the same lowering as SYCL and OpenMP
    add_custom_command(
      OUTPUT ${OFFLOAD_SPIRV_FLAGS_BC}
      COMMAND ${LLVM_TOOLS_BINARY_DIR}/llvm-as ${spirv_flags_ll}
              -o ${OFFLOAD_SPIRV_FLAGS_BC}
      DEPENDS ${spirv_flags_ll}
    )
    add_custom_target(OffloadSPIRVFlags DEPENDS ${OFFLOAD_SPIRV_FLAGS_BC})
    if(TARGET llvm-as)
      add_dependencies(OffloadSPIRVFlags llvm-as)
    endif()
  else()
    message(STATUS "Offload SPIR-V device tests disabled: cannot get the "
                   "spirv64-intel data layout: ${spirv_err}")
  endif()
endif()

function(add_offload_test_device_code test_filename test_name)
  cmake_parse_arguments(
    "OFFLOAD_TESTS" "WITH_DEVICE_MATH_LIBS" "" "" ${ARGN})

  set(SRC_PATH ${CMAKE_CURRENT_SOURCE_DIR}/${test_filename})
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  set(compile_flags -nostdlibinc -nogpulib)

  # Try to build with support for NVPTX devices.
  if("cuda" IN_LIST LIBOMPTARGET_PLUGINS_TO_BUILD)
    find_package(CUDAToolkit QUIET ${OFFLOAD_MIN_CUDA_VERSION})
    if(CUDAToolkit_FOUND)
      get_filename_component(cuda_path "${CUDAToolkit_BIN_DIR}" DIRECTORY ABSOLUTE)
    endif()
    check_cxx_compiler_flag(
      "--target=nvptx64-nvidia-cuda -march=native --cuda-path=${cuda_path}" PLATFORM_HAS_NVPTX)

    if(OFFLOAD_TESTS_FORCE_NVPTX_ARCH)
      set(nvptx_arch "${OFFLOAD_TESTS_FORCE_NVPTX_ARCH}")
    elseif(PLATFORM_HAS_NVPTX)
      set(nvptx_arch "native")
    endif()

    if(nvptx_arch AND CUDAToolkit_FOUND)
      set(nvptx_compile_flags ${compile_flags} ${OFFLOAD_TESTS_UNPARSED_ARGUMENTS})

      if(OFFLOAD_TESTS_WITH_DEVICE_MATH_LIBS)
        file(GLOB libdevice_paths "${CUDAToolkit_LIBRARY_ROOT}/nvvm/libdevice/libdevice.*.bc")
        if(libdevice_paths)
          list(GET libdevice_paths 0 libdevice_path)
          list(APPEND nvptx_compile_flags "-Xclang" "-mlink-builtin-bitcode")
          list(APPEND nvptx_compile_flags "-Xclang" "${libdevice_path}")
          list(APPEND nvptx_compile_flags "-DCUDA_MATH_FOUND=1")
        endif()
      endif()

      set(output_file "${CMAKE_CURRENT_BINARY_DIR}/${test_name}.nvptx64.bin")
      add_custom_command(
        OUTPUT ${output_file}
        COMMAND ${CMAKE_CXX_COMPILER}
        -I${OFFLOAD_UNITTESTS_DIR}
        --target=nvptx64-nvidia-cuda -march=${nvptx_arch}
        --cuda-path=${cuda_path} -flto ${nvptx_compile_flags}
        ${SRC_PATH} -o ${output_file}
        DEPENDS ${SRC_PATH}
      )
      add_custom_target(${test_name}.nvptx64 DEPENDS ${output_file})
    endif()
  endif()

  # Try to build with support for AMDGPU devices.
  if("amdgpu" IN_LIST LIBOMPTARGET_PLUGINS_TO_BUILD)
    check_cxx_compiler_flag("--target=amdgcn-amd-amdhsa -mcpu=native" PLATFORM_HAS_AMDGPU)

    if(OFFLOAD_TESTS_FORCE_AMDGPU_ARCH)
      set(amdgpu_arch "${OFFLOAD_TESTS_FORCE_AMDGPU_ARCH}")
    elseif(PLATFORM_HAS_AMDGPU)
      set(amdgpu_arch "native")
    endif()

    if(amdgpu_arch)
      set(amdgpu_compile_flags ${compile_flags} ${OFFLOAD_TESTS_UNPARSED_ARGUMENTS})

      if(OFFLOAD_TESTS_WITH_DEVICE_MATH_LIBS)
        find_package(AMDDeviceLibs QUIET HINTS ${CMAKE_INSTALL_PREFIX} PATHS /opt/rocm)
        if(AMDDeviceLibs_FOUND)
          get_target_property(ocml_path ocml IMPORTED_LOCATION)
          list(APPEND amdgpu_compile_flags "-Xclang" "-mlink-builtin-bitcode")
          list(APPEND amdgpu_compile_flags "-Xclang" "${ocml_path}")
          list(APPEND amdgpu_compile_flags "-DHIP_MATH_FOUND=1")
        endif()
      endif()

      set(output_file "${CMAKE_CURRENT_BINARY_DIR}/${test_name}.amdgpu.bin")
      add_custom_command(
        OUTPUT ${output_file}
        COMMAND ${CMAKE_CXX_COMPILER}
        -I${OFFLOAD_UNITTESTS_DIR}
        --target=amdgcn-amd-amdhsa -mcpu=${amdgpu_arch}
        -flto ${amdgpu_compile_flags} ${SRC_PATH} -o ${output_file}
        DEPENDS ${SRC_PATH}
      )
      add_custom_target(${test_name}.amdgpu DEPENDS ${output_file})
    endif()
  endif()

  # Try to build with support for Level Zero SPIRV devices.
  if(TARGET OffloadSPIRVFlags)
    set(spirv_compile_flags ${compile_flags} ${OFFLOAD_TESTS_UNPARSED_ARGUMENTS})
    set(output_file "${CMAKE_CURRENT_BINARY_DIR}/${test_name}.spirv64.bin")
    # TODO: Building for specific devices is not implemented yet.
    # TODO: Remove the -ffreestanding flag once libc can be built for spirv64.
    add_custom_command(
      OUTPUT ${output_file}
      COMMAND ${CMAKE_CXX_COMPILER}
      -I${OFFLOAD_UNITTESTS_DIR}
      --target=spirv64-intel
      -ffreestanding
      -Xclang -mlink-bitcode-file -Xclang ${OFFLOAD_SPIRV_FLAGS_BC}
      -flto ${spirv_compile_flags} ${SRC_PATH} -o ${output_file}
      DEPENDS ${SRC_PATH} ${OFFLOAD_SPIRV_FLAGS_BC}
    )
    add_custom_target(${test_name}.spirv64 DEPENDS ${output_file})
    add_dependencies(${test_name}.spirv64 OffloadSPIRVFlags)
  endif()

  # Create a single dependency target for the device code.
  add_custom_target(${test_name}.bin)
  if(TARGET ${test_name}.amdgpu)
    add_dependencies(${test_name}.bin ${test_name}.amdgpu)
  endif()
  if(TARGET ${test_name}.nvptx64)
    add_dependencies(${test_name}.bin ${test_name}.nvptx64)
  endif()
  if(TARGET ${test_name}.spirv64)
    add_dependencies(${test_name}.bin ${test_name}.spirv64)
  endif()
endfunction()

function(add_offload_unittest test_dirname)
  set(target_name "${test_dirname}.unittests")

  list(TRANSFORM ARGN PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/" OUTPUT_VARIABLE files)

  add_unittest(OffloadUnitTests "${target_name}"
    ${CMAKE_CURRENT_SOURCE_DIR}/common/Environment.cpp
    ${files})
  add_dependencies(${target_name} ${PLUGINS_TEST_COMMON} offload_device_binaries)
  # Define the TARGET_NAME and DEBUG_PREFIX used by the debug macros, so that
  # messages are attributed to the test suite emitting them.
  target_compile_definitions(${target_name} PRIVATE
    DEVICE_CODE_PATH="${OFFLOAD_TEST_DEVICE_CODE_PATH}"
    TARGET_NAME=${target_name}
    DEBUG_PREFIX="${target_name}")
  target_link_libraries(${target_name} PRIVATE ${PLUGINS_TEST_COMMON})
  target_include_directories(${target_name} PRIVATE ${PLUGINS_TEST_INCLUDE})
  set_target_properties(${target_name} PROPERTIES BUILD_RPATH "${LIBOMPTARGET_LIBRARY_DIR}")
endfunction()

function(add_conformance_test test_name)
  set(target_name "${test_name}.conformance")

  list(TRANSFORM ARGN PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/" OUTPUT_VARIABLE files)

  add_executable(${target_name} ${files})
  add_dependencies(${target_name} conformance_device_binaries)
  target_compile_definitions(${target_name}
    PRIVATE DEVICE_BINARY_DIR="${OFFLOAD_CONFORMANCE_DEVICE_BINARY_DIR}")
  target_link_libraries(${target_name} PRIVATE ${PLUGINS_TEST_COMMON} libc)
  set_target_properties(${target_name} PROPERTIES EXCLUDE_FROM_ALL TRUE)

  add_custom_target(offload.conformance.${test_name}
    COMMAND $<TARGET_FILE:${target_name}>
    DEPENDS ${target_name})
  add_dependencies(offload.conformance offload.conformance.${test_name})
endfunction()

set(OFFLOAD_TESTS_FORCE_NVPTX_ARCH "" CACHE STRING
  "Force building of NVPTX device code for Offload unit tests with the given arch, e.g. sm_61")
set(OFFLOAD_TESTS_FORCE_AMDGPU_ARCH "" CACHE STRING
  "Force building of AMDGPU device code for Offload unit tests with the given arch, e.g. gfx1030")

add_subdirectory(OffloadAPI)
add_subdirectory(Conformance)
