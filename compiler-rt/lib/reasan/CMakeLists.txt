include_directories(..)

include(FindLibcCommonUtils)

# The GPU half only reports failed accesses over RPC.
if(COMPILER_RT_GPU_BUILD)
  if(NOT TARGET llvm-libc-common-utilities)
    add_compiler_rt_component(reasan)
    return()
  endif()

  set(REASAN_DEVICE_HEADERS
    reasan_offload_packet.h
    )

  set(REASAN_DEVICE_CFLAGS
    ${SANITIZER_COMMON_CFLAGS}
    -DSANITIZER_COMMON_NO_REDEFINE_BUILTINS)
  append_rtti_flag(OFF REASAN_DEVICE_CFLAGS)

  add_compiler_rt_component(reasan)

  add_compiler_rt_runtime(clang_rt.reasan
    STATIC
    ARCHS ${REASAN_SUPPORTED_ARCH}
    SOURCES reasan_device.cpp
    ADDITIONAL_HEADERS ${REASAN_DEVICE_HEADERS}
    CFLAGS ${REASAN_DEVICE_CFLAGS}
    LINK_LIBS llvm-libc-common-utilities
    PARENT_TARGET reasan)

  return()
endif()

if(NOT OS_NAME MATCHES "Linux" OR NOT TARGET llvm-libc-common-utilities)
  return()
endif()

set(REASAN_SOURCES
  reasan.cpp
  reasan_allocator.cpp
  reasan_host.cpp
  reasan_hsa_interceptors.cpp
  reasan_image.cpp
  reasan_platform.cpp
  reasan_report.cpp
  )

set(REASAN_HEADERS
  reasan.h
  reasan_allocator.h
  reasan_flags.h
  reasan_flags.inc
  reasan_image.h
  reasan_mapping.h
  reasan_offload_packet.h
  reasan_platform.h
  reasan_report.h
  )

set(REASAN_CFLAGS ${SANITIZER_COMMON_CFLAGS})
append_rtti_flag(OFF REASAN_CFLAGS)

set(REASAN_LINK_FLAGS ${SANITIZER_COMMON_LINK_FLAGS})

set(REASAN_DYNAMIC_LIBS
  ${COMPILER_RT_UNWINDER_LINK_LIBS}
  ${SANITIZER_CXX_ABI_LIBRARIES}
  ${SANITIZER_COMMON_LINK_LIBS})

append_list_if(COMPILER_RT_HAS_LIBDL dl REASAN_DYNAMIC_LIBS)
append_list_if(COMPILER_RT_HAS_LIBRT rt REASAN_DYNAMIC_LIBS)
append_list_if(COMPILER_RT_HAS_LIBPTHREAD pthread REASAN_DYNAMIC_LIBS)

add_compiler_rt_object_libraries(RTReasan
  ARCHS ${REASAN_SUPPORTED_ARCH}
  SOURCES ${REASAN_SOURCES}
  ADDITIONAL_HEADERS ${REASAN_HEADERS}
  CFLAGS ${REASAN_CFLAGS})
foreach(arch ${REASAN_SUPPORTED_ARCH})
  target_link_libraries(RTReasan.${arch} PRIVATE llvm-libc-common-utilities)
endforeach()

add_compiler_rt_component(reasan)

add_compiler_rt_runtime(clang_rt.reasan
  STATIC
  ARCHS ${REASAN_SUPPORTED_ARCH}
  OBJECT_LIBS RTReasan
              RTSanitizerOffload
              RTInterception
              RTSanitizerCommon
              RTSanitizerCommonLibc
              RTSanitizerCommonCoverage
              RTSanitizerCommonSymbolizer
  CFLAGS ${REASAN_CFLAGS}
  PARENT_TARGET reasan)

add_compiler_rt_runtime(clang_rt.reasan-preinit
  STATIC
  ARCHS ${REASAN_SUPPORTED_ARCH}
  SOURCES reasan_preinit.cpp
  ADDITIONAL_HEADERS ${REASAN_HEADERS}
  CFLAGS ${REASAN_CFLAGS}
  PARENT_TARGET reasan)

if(COMPILER_RT_HAS_VERSION_SCRIPT)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/dummy.cpp "")
  add_compiler_rt_object_libraries(RTReasan_dynamic_version_script_dummy
    ARCHS ${REASAN_SUPPORTED_ARCH}
    SOURCES ${CMAKE_CURRENT_BINARY_DIR}/dummy.cpp
    CFLAGS ${REASAN_CFLAGS})

  foreach(arch ${REASAN_SUPPORTED_ARCH})
    add_sanitizer_rt_version_list(clang_rt.reasan-dynamic-${arch}
                                  LIBS clang_rt.reasan-${arch}
                                  EXTRA reasan.syms.extra)
    set(VERSION_SCRIPT_FLAG
        -Wl,--version-script,${CMAKE_CURRENT_BINARY_DIR}/clang_rt.reasan-dynamic-${arch}.vers)
    if(COMPILER_RT_HAS_GNU_VERSION_SCRIPT_COMPAT)
      list(APPEND VERSION_SCRIPT_FLAG -Wl,-z,gnu-version-script-compat)
    endif()
    set_property(SOURCE
      ${CMAKE_CURRENT_BINARY_DIR}/dummy.cpp
      APPEND PROPERTY
      OBJECT_DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/clang_rt.reasan-dynamic-${arch}.vers)

    add_compiler_rt_runtime(clang_rt.reasan
      SHARED
      ARCHS ${arch}
      OBJECT_LIBS RTReasan
                  RTSanitizerOffload
                  RTInterception
                  RTSanitizerCommon
                  RTSanitizerCommonLibc
                  RTSanitizerCommonCoverage
                  RTSanitizerCommonSymbolizer
                  RTReasan_dynamic_version_script_dummy
      CFLAGS ${REASAN_CFLAGS}
      LINK_FLAGS ${REASAN_LINK_FLAGS} ${VERSION_SCRIPT_FLAG}
      LINK_LIBS ${REASAN_DYNAMIC_LIBS}
      PARENT_TARGET reasan)
  endforeach()
endif()

# The list of symbols the driver hands the linker as --dynamic-list.
if(SANITIZER_USE_SYMBOLS)
  add_sanitizer_rt_symbols(clang_rt.reasan
    ARCHS ${REASAN_SUPPORTED_ARCH}
    PARENT_TARGET reasan
    EXTRA reasan.syms.extra)
endif()
