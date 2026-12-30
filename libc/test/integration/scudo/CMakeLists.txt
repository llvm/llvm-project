if(NOT LLVM_LIBC_INCLUDE_SCUDO)
  return()
endif()

# These tests are linked against the full libc archive, which includes the
# SCUDO allocator, and use the LLVM libc startup code, just like a regular
# application would. They do not use the integration test framework, as it
# provides its own malloc.
function(add_scudo_integration_test target_name)
  cmake_parse_arguments("SCUDO_TEST" "" "" "SRCS" ${ARGN})
  add_executable(${target_name} ${SCUDO_TEST_SRCS})
  target_compile_options(${target_name} PRIVATE -nostdinc++)
  target_include_directories(${target_name} SYSTEM PRIVATE ${LIBC_INCLUDE_DIR})
  target_link_options(${target_name} PRIVATE ${LIBC_COMMON_TEST_LINK_OPTIONS})

  set(compiler_runtime "")
  if(NOT LIBC_CC_SUPPORTS_NOSTDLIBPP)
    list(APPEND compiler_runtime ${LIBGCC_S_LOCATION})
  endif()
  target_link_libraries(${target_name}
    PRIVATE
      libc.startup.${LIBC_TARGET_OS}.crt1
      libc
      ${LIBC_TEST_BUILTINS_LIBRARY}
      ${compiler_runtime}
  )
  if(LIBC_TEST_BUILTINS_TARGET)
    target_link_libraries(${target_name}
      PRIVATE $<TARGET_FILE:${LIBC_TEST_BUILTINS_TARGET}>)
    add_dependencies(${target_name} ${LIBC_TEST_BUILTINS_TARGET})
  endif()
endfunction()

add_scudo_integration_test(
  libc-scudo-integration-test
  SRCS
    integration_test.cpp
)

add_scudo_integration_test(
  libc-gwp-asan-uaf-should-crash
  SRCS
    gwp_asan_should_crash.cpp
)

add_custom_command(TARGET libc-scudo-integration-test
  POST_BUILD
  COMMAND $<TARGET_FILE:libc-scudo-integration-test>
  COMMENT "Run the test after it is built."
  VERBATIM)
