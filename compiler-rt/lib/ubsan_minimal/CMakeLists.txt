# Build for the minimal undefined behavior sanitizer runtime support library.

set(UBSAN_MINIMAL_SOURCES
  ubsan_minimal_handlers.cpp
  )

include_directories(..)

set(UBSAN_CFLAGS
  ${SANITIZER_COMMON_CFLAGS}
  -DSANITIZER_COMMON_NO_REDEFINE_BUILTINS)
append_rtti_flag(OFF UBSAN_CFLAGS)

set(UBSAN_LINK_FLAGS ${SANITIZER_COMMON_LINK_FLAGS})

set(UBSAN_DYNAMIC_LIBS ${SANITIZER_COMMON_LINK_LIBS})

add_compiler_rt_component(ubsan-minimal)

# Common parts of minimal UBSan runtime.
add_compiler_rt_object_libraries(RTUbsan_minimal
  OS ${SANITIZER_COMMON_SUPPORTED_OS}
  ARCHS ${UBSAN_COMMON_SUPPORTED_ARCH}
  SOURCES ${UBSAN_MINIMAL_SOURCES} CFLAGS ${UBSAN_CFLAGS})


# Standalone minimal UBSan runtimes.
add_compiler_rt_runtime(clang_rt.ubsan_minimal
  STATIC
  OS ${UBSAN_SUPPORTED_OS}
  ARCHS ${UBSAN_SUPPORTED_ARCH}
  OBJECT_LIBS RTUbsan_minimal
  CFLAGS ${UBSAN_CFLAGS}
  PARENT_TARGET ubsan-minimal)

add_compiler_rt_runtime(clang_rt.ubsan_minimal
  SHARED
  OS ${UBSAN_SUPPORTED_OS}
  ARCHS ${UBSAN_SUPPORTED_ARCH}
  OBJECT_LIBS RTUbsan_minimal
  CFLAGS ${UBSAN_CFLAGS}
  LINK_FLAGS ${UBSAN_LINK_FLAGS}
  LINK_LIBS ${UBSAN_DYNAMIC_LIBS}
  PARENT_TARGET ubsan-minimal)

# For spirv64, produce a combined bitcode file alongside the static archive.
# -mlink-builtin-bitcode expects raw LLVM IR and cannot unpack a static archive,
# so we use llvm-link to merge the archive members into a single .bc file.
foreach(arch ${UBSAN_SUPPORTED_ARCH})
  if(NOT "${arch}" MATCHES "^spirv64")
    continue()
  endif()
  find_program(LLVM_LINK llvm-link
    PATHS ${LLVM_TOOLS_BINARY_DIR}
    NO_DEFAULT_PATH)
  if(NOT LLVM_LINK)
    message(WARNING
      "llvm-link not found (LLVM_TOOLS_BINARY_DIR='${LLVM_TOOLS_BINARY_DIR}'); "
      "skipping libclang_rt.ubsan_minimal.bc for ${arch}")
    continue()
  endif()
  get_compiler_rt_output_dir(${arch} UBSAN_MINIMAL_OUTPUT_DIR)
  set_output_name(UBSAN_MINIMAL_OUTPUT_NAME clang_rt.ubsan_minimal ${arch})
  set(UBSAN_MINIMAL_BC_OUTPUT
    "${UBSAN_MINIMAL_OUTPUT_DIR}/lib${UBSAN_MINIMAL_OUTPUT_NAME}.bc")
  add_custom_command(
    OUTPUT "${UBSAN_MINIMAL_BC_OUTPUT}"
    COMMAND "${LLVM_LINK}"
            "$<TARGET_FILE:clang_rt.ubsan_minimal-${arch}>"
            -o "${UBSAN_MINIMAL_BC_OUTPUT}"
    DEPENDS clang_rt.ubsan_minimal-${arch}
    COMMENT "Linking lib${UBSAN_MINIMAL_OUTPUT_NAME}.bc"
    VERBATIM)
  add_custom_target(clang_rt.ubsan_minimal-${arch}-bc ALL
    DEPENDS "${UBSAN_MINIMAL_BC_OUTPUT}")
  add_dependencies(ubsan-minimal clang_rt.ubsan_minimal-${arch}-bc)
  get_compiler_rt_install_component(clang_rt.ubsan_minimal-${arch} ubsan-minimal
    UBSAN_MINIMAL_COMPONENT)
  get_compiler_rt_install_dir(${arch} UBSAN_MINIMAL_INSTALL_DIR)
  install(FILES "${UBSAN_MINIMAL_BC_OUTPUT}"
    DESTINATION "${UBSAN_MINIMAL_INSTALL_DIR}"
    COMPONENT ${UBSAN_MINIMAL_COMPONENT})
  add_dependencies(install-${UBSAN_MINIMAL_COMPONENT}
    clang_rt.ubsan_minimal-${arch}-bc)
  add_dependencies(install-${UBSAN_MINIMAL_COMPONENT}-stripped
    clang_rt.ubsan_minimal-${arch}-bc)
endforeach()

if (SANITIZER_USE_SYMBOLS AND NOT APPLE)
  set(ARCHS_FOR_SYMBOLS ${UBSAN_SUPPORTED_ARCH})
  list(REMOVE_ITEM ARCHS_FOR_SYMBOLS i386 i686)
  add_sanitizer_rt_symbols(clang_rt.ubsan_minimal
    ARCHS ${ARCHS_FOR_SYMBOLS}
    PARENT_TARGET ubsan-minimal
    EXTRA ubsan.syms.extra)
endif()
