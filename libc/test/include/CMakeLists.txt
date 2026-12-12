add_libc_testsuite(libc-include-tests)

add_libc_test(
  alloca_test
  SUITE
    libc-include-tests
  SRCS
    alloca_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.alloca_macros
)

if(LIBC_TARGET_OS_IS_LINUX)
  add_libc_test(
    dirent_macros_test
    SUITE
      libc-include-tests
    SRCS
      dirent_macros_test.cpp
    DEPENDS
      libc.include.llvm-libc-macros.dirent_macros
      libc.include.llvm-libc-macros.sys_stat_macros
  )
endif()

add_libc_test(
  assert_test
  SUITE
    libc-include-tests
  SRCS
    assert_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.assert_macros
)

add_libc_test(
  complex_test
  SUITE
    libc-include-tests
  SRCS
    complex_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.complex_macros
)

add_libc_test(
  unistd_macros_test
  SUITE
    libc-include-tests
  SRCS
    unistd_macros_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.unistd_macros
)
add_libc_test(
  sys_queue_test
  SUITE
    libc-include-tests
  SRCS
    sys/queue_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.sys_queue_macros
    libc.src.__support.char_vector
    libc.src.__support.CPP.string
)

if(LIBC_TARGET_OS_IS_LINUX)
  add_libc_test(
    sys_time_macros_test
    SUITE
      libc-include-tests
    SRCS
      sys_time_macros_test.cpp
    DEPENDS
      libc.include.llvm-libc-macros.sys_time_macros
      libc.include.llvm-libc-types.struct_timeval
      libc.include.llvm-libc-types.suseconds_t
      libc.include.llvm-libc-types.time_t
  )
endif()

add_libc_test(
  stdbit_test
  SUITE
    libc-include-tests
  HDRS
    stdbit_stub.h
  SRCS
    stdbit_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.stdbit_macros
    libc.include.llvm_libc_common_h
    libc.include.stdbit
  # Intentionally do not depend on libc.src.stdbit.*. The include test is
  # simply testing the macros provided by stdbit.h, not the implementation
  # of the underlying functions which the type generic macros may dispatch
  # to.
)
add_libc_test(
  stdbit_c_test
  C_TEST
  SUITE
    libc-include-tests
  HDRS
    stdbit_stub.h
  SRCS
    stdbit_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.stdbit_macros
    libc.include.llvm_libc_common_h
    libc.include.stdbit
    libc.src.assert.__assert_fail
  # Intentionally do not depend on libc.src.stdbit.*. The include test is
  # simply testing the macros provided by stdbit.h, not the implementation
  # of the underlying functions which the type generic macros may dispatch
  # to.
)

add_libc_test(
  stdckdint_test
  SUITE
    libc-include-tests
  SRCS
    stdckdint_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.stdckdint_macros
)

if("libc.include.setjmp" IN_LIST TARGET_PUBLIC_HEADERS AND NOT MSVC)
  if(LIBC_TARGET_ARCHITECTURE_IS_AARCH64)
    set_source_files_properties(
      jmp_buf_nofp.cpp
      PROPERTIES COMPILE_OPTIONS -mgeneral-regs-only
    )
  endif()

  add_libc_test(
    jmp_buf_test
    SUITE
      libc-include-tests
    HDRS
      jmp_buf_test.h
    SRCS
      jmp_buf_test.cpp
      jmp_buf_nofp.cpp
    DEPENDS
      libc.include.llvm-libc-macros.offsetof_macro
      libc.include.llvm-libc-types.__jmp_buf
      libc.include.llvm-libc-types.jmp_buf
      libc.include.llvm-libc-types.sigjmp_buf
      libc.include.llvm-libc-types.size_t
      libc.src.__support.macros.config
  )
endif()

add_libc_test(
  sched_test
  SUITE
    libc-include-tests
  SRCS
    sched_test.cpp
  DEPENDS
    libc.include.sched
    libc.src.sched.sched_getscheduler
)

if(LLVM_LIBC_ALL_HEADERS OR libc.src.string.strnlen_s IN_LIST TARGET_LLVMLIBC_ENTRYPOINTS)
  add_libc_test(
    annex_k_include_order_test
    C_TEST
    FULL_BUILD_ONLY
    SUITE
      libc_include_tests
    SRCS
      annex_k_include_order_test.c
    COMPILE_OPTIONS
      -std=c11
      -Wall
      -Wextra
      -Werror
    DEPENDS
      libc.include.stdio
      libc.include.string
      libc.include.stdlib
  )
endif()

add_libc_test(
  issubnormal_test
  SUITE
    libc-include-tests
  SRCS
    issubnormal_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  issubnormalf_test
  SUITE
    libc-include-tests
  SRCS
    issubnormalf_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  issubnormall_test
  SUITE
    libc-include-tests
  SRCS
    issubnormall_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isnormal_test
  SUITE
    libc-include-tests
  SRCS
    isnormal_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isnormalf_test
  SUITE
    libc-include-tests
  SRCS
    isnormalf_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isnormall_test
  SUITE
    libc-include-tests
  SRCS
    isnormall_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  fpclassify_test
  SUITE
    libc-include-tests
  SRCS
    fpclassify_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  fpclassifyf_test
  SUITE
    libc-include-tests
  SRCS
    fpclassifyf_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  fpclassifyl_test
  SUITE
    libc-include-tests
  SRCS
    fpclassifyl_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  iszero_test
  SUITE
    libc-include-tests
  SRCS
    iszero_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  iszerof_test
  SUITE
    libc-include-tests
  SRCS
    iszerof_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  iszerol_test
  SUITE
    libc-include-tests
  SRCS
    iszerol_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  netinet_in_test
  SUITE
    libc-include-tests
  SRCS
    netinet_in_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.netinet_in_macros
)

add_subdirectory(net)

add_libc_test(
  signbit_test
  SUITE
    libc-include-tests
  SRCS
    signbit_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  signbitf_test
  SUITE
    libc-include-tests
  SRCS
    signbitf_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  signbitl_test
  SUITE
    libc-include-tests
  SRCS
    signbitl_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isnan_test
  SUITE
    libc-include-tests
  SRCS
    isnan_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isnanf_test
  SUITE
    libc-include-tests
  SRCS
    isnanf_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isnanl_test
  SUITE
    libc-include-tests
  SRCS
    isnanl_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isinf_test
  SUITE
    libc-include-tests
  SRCS
    isinf_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isinff_test
  SUITE
    libc-include-tests
  SRCS
    isinff_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isinfl_test
  SUITE
    libc-include-tests
  SRCS
    isinfl_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isfinite_test
  SUITE
    libc-include-tests
  SRCS
    isfinite_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isfinitef_test
  SUITE
    libc-include-tests
  SRCS
    isfinitef_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isfinitel_test
  SUITE
    libc-include-tests
  SRCS
    isfinitel_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  signbit_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    signbit_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isnan_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    isnan_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isnormal_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    isnormal_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_fp_unittest(
  math_comparison_macros_test
  SUITE
    libc-include-tests
  SRCS
    math_comparison_macros_test.cpp
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
    libc.src.__support.macros.properties.types
)

add_libc_test(
  math_comparison_macros_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    math_comparison_macros_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

# TODO(https://github.com/llvm/llvm-project/issues/114618): fix linkage failures
# add_libc_test(
#   issignaling_c_test
#   C_TEST
#   SUITE
#     libc-include-tests
#   SRCS
#     issignaling_test.c
#   COMPILE_OPTIONS
#     -Wall
#     -Werror
#   DEPENDS
#     libc.include.llvm-libc-macros.math_function_macros
#     libc.src.math.issignaling
#     libc.src.math.issignalingf
#     libc.src.math.issignalingl
# )

# add_libc_test(
#   iscanonical_c_test
#   C_TEST
#   SUITE
#     libc-include-tests
#   SRCS
#     iscanonical_test.c
#   COMPILE_OPTIONS
#     -Wall
#     -Werror
#   DEPENDS
#     libc.include.llvm-libc-macros.math_function_macros
#     libc.src.math.iscanonical
#     libc.src.math.iscanonicalf
#     libc.src.math.iscanonicall
#     libc.src.math.iscanonicalf16
#     libc.src.math.iscanonicalf128
# )

add_libc_test(
  isinf_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    isinf_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  isfinite_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    isfinite_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  issubnormal_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    issubnormal_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  fpclassify_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    fpclassify_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  iszero_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    iszero_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_function_macros
)

add_libc_test(
  math_constants_c_test
  C_TEST
  SUITE
    libc-include-tests
  SRCS
    math_constants_test.c
  COMPILE_OPTIONS
    -Wall
    -Werror
  DEPENDS
    libc.include.llvm-libc-macros.math_macros
)

# Test `#include <...>` of each header in each available language mode.
# This is gated on -DLLVM_LIBC_BUILD_HEADER_TESTS=ON until all the bugs
# in headers are fixed so the tests all compile.
set(TEST_STDC_VERSIONS 89;99;11;17;23)
set(TEST_STDCXX_VERSIONS 03;11;14;17;20;23;26)

function(add_header_test target_name source_file deps std_mode)
  if(LLVM_LIBC_BUILD_HEADER_TESTS)
    add_libc_test(
      ${target_name}
      C_TEST
      FULL_BUILD_ONLY
      SUITE
        libc-include-tests
      SRCS
        ${source_file}
      COMPILE_OPTIONS
        -Werror
        -Wsystem-headers
        -Wall
        -Wextra
        -std=${std_mode}
      DEPENDS
        ${deps}
    )
  endif()
endfunction()

foreach(target ${TARGET_PUBLIC_HEADERS})
  string(REPLACE "libc.include." "" header ${target})
  get_target_property(HEADER_NAME ${target} HEADER_NAME)

  set(test_stdc_file "${CMAKE_CURRENT_BINARY_DIR}/${header}_test.c")
  configure_file(header-test-template.c ${test_stdc_file} @ONLY)
  foreach(stdc_version ${TEST_STDC_VERSIONS})
    add_header_test(
      "${header}_c${stdc_version}_test"
      ${test_stdc_file}
      ${target}
      "c${stdc_version}"
    )
    add_header_test(
      "${header}_gnu${stdc_version}_test"
      ${test_stdc_file}
      ${target}
      "gnu${stdc_version}"
    )
  endforeach()

  set(test_stdcxx_file "${CMAKE_CURRENT_BINARY_DIR}/${header}_test.cpp")
  configure_file(header-test-template.c ${test_stdcxx_file} @ONLY)
  foreach(stdcxx_version ${TEST_STDCXX_VERSIONS})
    add_header_test(
      "${header}_cpp${stdcxx_version}_test"
      ${test_stdcxx_file}
      ${target}
      "c++${stdcxx_version}"
    )
    add_header_test(
      "${header}_gnucpp${stdcxx_version}_test"
      ${test_stdcxx_file}
      ${target}
      "gnu++${stdcxx_version}"
    )
  endforeach()
endforeach()
