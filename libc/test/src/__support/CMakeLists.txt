add_libc_testsuite(libc-support-tests)

if(NOT LIBC_TARGET_OS_IS_GPU)
  add_libc_test(
    block_test
    SUITE
      libc-support-tests
    SRCS
      block_test.cpp
    DEPENDS
      libc.src.__support.CPP.array
      libc.src.__support.CPP.bit
      libc.src.__support.CPP.span
      libc.src.__support.block
      libc.src.string.memcpy
  )

  add_libc_test(
    freelist_test
    SUITE
      libc-support-tests
    SRCS
      freelist_test.cpp
    DEPENDS
      libc.src.__support.CPP.array
      libc.src.__support.CPP.span
      libc.src.__support.block
      libc.src.__support.freelist
  )

  add_libc_test(
    freetrie_test
    SUITE
      libc-support-tests
    SRCS
      freetrie_test.cpp
    DEPENDS
      libc.src.__support.CPP.optional
      libc.src.__support.block
      libc.src.__support.freetrie
  )

  add_libc_test(
    freestore_test
    SUITE
      libc-support-tests
    SRCS
      freestore_test.cpp
    DEPENDS
      libc.src.__support.CPP.optional
      libc.src.__support.block
      libc.src.__support.freelist
      libc.src.__support.freestore
      libc.src.__support.freetrie
  )

  add_libc_test(
    tlsf_table_test
    SUITE
      libc-support-tests
    SRCS
      tlsf_table_test.cpp
    DEPENDS
      libc.src.__support.tlsf_table
  )
endif()

# TODO: FreeListHeap uses the _end symbol which conflicts with the _end symbol
# defined by GPU start.cpp files so for now we exclude this test on GPU.
if(LLVM_LIBC_FULL_BUILD AND NOT LIBC_TARGET_OS_IS_GPU)
  add_libc_test(
    freelist_heap_test
    SUITE
      libc-support-tests
    SRCS
      freelist_heap_test.cpp
    DEPENDS
      libc.src.__support.CPP.span
      libc.src.__support.freelist_heap
      libc.src.string.memcmp
      libc.src.string.memcpy
      libc.src.string.memory_utils.inline_memset
  )

  # Same tests, but with the heap rotating between several free stores, so that
  # both configurations get covered by a single build.
  add_libc_test(
    freelist_heap_rotation_test
    SUITE
      libc-support-tests
    SRCS
      freelist_heap_test.cpp
    COMPILE_OPTIONS
      -DLIBC_COPT_BAREMETAL_HEAP_ENABLE_FREESTORE_ROTATION
    DEPENDS
      libc.src.__support.CPP.span
      libc.src.__support.freelist_heap
      libc.src.string.memcmp
      libc.src.string.memcpy
      libc.src.string.memory_utils.inline_memset
  )

  add_libc_test(
    freelist_heap_death_test
    SUITE
      libc-support-tests
    SRCS
      freelist_heap_death_test.cpp
    DEPENDS
      libc.src.__support.CPP.span
      libc.src.__support.freelist_heap
  )

  # Same tests, but always in the fast hardening mode, so that its checks get
  # covered by a build with the default configuration.
  add_libc_test(
    freelist_heap_fast_death_test
    SUITE
      libc-support-tests
    SRCS
      freelist_heap_death_test.cpp
    COMPILE_OPTIONS
      -ULIBC_COPT_HARDENING_MODE
      -DLIBC_COPT_HARDENING_MODE=LIBC_HARDENING_MODE_FAST
    DEPENDS
      libc.src.__support.CPP.span
      libc.src.__support.freelist_heap
  )
endif()

add_libc_test(
  blockstore_test
  SUITE
    libc-support-tests
  SRCS
    blockstore_test.cpp
  DEPENDS
    libc.src.__support.blockstore
)

add_libc_test(
  checked_ptr_test
  SUITE
    libc-support-tests
  SRCS
    checked_ptr_test.cpp
  DEPENDS
    libc.src.__support.alloc_checker
    libc.src.__support.checked_ptr
    libc.src.__support.CPP.nullptr_t
    libc.src.__support.CPP.type_traits
    libc.src.__support.CPP.unique_ptr
    libc.src.__support.CPP.utility
)

add_libc_test(
  endian_internal_test
  SUITE
    libc-support-tests
  SRCS
    endian_internal_test.cpp
  DEPENDS
    libc.src.__support.common
)

add_libc_test(
  math_extras_test
  SUITE
    libc-support-tests
  SRCS
    math_extras_test.cpp
  DEPENDS
    libc.src.__support.integer_literals
    libc.src.__support.math_extras
    libc.src.__support.uint128
)

add_libc_test(
  high_precision_decimal_test
  SUITE
    libc-support-tests
  SRCS
    high_precision_decimal_test.cpp
  DEPENDS
    libc.src.__support.high_precision_decimal
    libc.src.__support.uint128
)

add_libc_test(
  str_to_float_test
  SUITE
    libc-support-tests
  SRCS
    str_to_float_test.cpp
    str_to_float128_test.cpp
    str_to_double_test.cpp
    str_to_long_double_test.cpp
  HDRS
    str_to_fp_test.h
  DEPENDS
    libc.hdr.stdint_proxy
    libc.src.__support.FPUtil.fp_bits
    libc.src.__support.FPUtil.float128
    libc.src.__support.integer_literals
    libc.src.__support.macros.config
    libc.src.__support.macros.properties.types
    libc.src.__support.str_to_float
    libc.src.__support.uint128
)

add_libc_test(
  str_to_integer_test
  SUITE
    libc-support-tests
  SRCS
    str_to_integer_test.cpp
  DEPENDS
    libc.src.__support.integer_literals
    libc.src.__support.str_to_integer
)

add_libc_test(
  wcs_to_integer_test
  SUITE
    libc-support-tests
  SRCS
    wcs_to_integer_test.cpp
  DEPENDS
    libc.src.__support.integer_literals
    libc.src.__support.str_to_integer
)

add_libc_test(
  integer_to_string_test
  SUITE
    libc-support-tests
  SRCS
    integer_to_string_test.cpp
  DEPENDS
    libc.src.__support.big_int
    libc.src.__support.CPP.limits
    libc.src.__support.CPP.string_view
    libc.src.__support.integer_literals
    libc.src.__support.integer_to_string
    libc.src.__support.macros.properties.types
    libc.src.__support.uint128
)

add_libc_test(
  arg_list_test
  SUITE
    libc-support-tests
  SRCS
    arg_list_test.cpp
  DEPENDS
    libc.src.__support.arg_list
    libc.src.__support.macros.properties.os
)

# TODO: clang-cl generates calls into runtime library functions to
# handle 128-bit integer arithmetics and conversions which are not yet
# available on Windows. Re-enable 128-bit integer support on Windows once
# these functions are ready.
if(NOT LIBC_TARGET_ARCHITECTURE_IS_NVPTX AND NOT LIBC_TARGET_OS_IS_WINDOWS)
  add_libc_test(
    big_int_test
    SUITE
      libc-support-tests
    SRCS
      big_int_test.cpp
    DEPENDS
      libc.src.__support.big_int
      libc.src.__support.CPP.optional
      libc.src.__support.macros.properties.types
  )
endif()

add_libc_test(
  integer_literals_test
  SUITE
    libc-support-tests
  SRCS
    integer_literals_test.cpp
  DEPENDS
    libc.src.__support.CPP.optional
    libc.src.__support.integer_literals
    libc.src.__support.macros.properties.types
)

add_libc_test(
  fixedvector_test
  SUITE
    libc-support-tests
  SRCS
    fixedvector_test.cpp
  DEPENDS
    libc.src.__support.CPP.array
    libc.src.__support.fixedvector
)

add_libc_test(
  c_string_test
  SUITE
    libc-support-tests
  SRCS
    c_string_test.cpp
  DEPENDS
    libc.src.__support.c_string
    libc.src.__support.CPP.string
    libc.src.__support.CPP.string_view
    libc.src.__support.CPP.utility
)

add_libc_test(
  char_vector_test
  SUITE
    libc-support-tests
  SRCS
    char_vector_test.cpp
  DEPENDS
    libc.src.__support.char_vector
)

add_libc_test(
  hash_test
  SUITE
    libc-support-tests
  SRCS
    hash_test.cpp
  DEPENDS
    libc.src.__support.hash
    libc.src.__support.CPP.bit
    libc.src.__support.CPP.new
    libc.src.stdlib.rand
    libc.src.stdlib.srand
    libc.src.string.memset
)

add_libc_test(
  memory_size_test
  SUITE
    libc-support-tests
  SRCS
    memory_size_test.cpp
  DEPENDS
    libc.src.__support.memory_size
)

if(LIBC_TARGET_OS_IS_BAREMETAL AND
    NOT LLVM_LIBC_HERMETIC_TEST_USE_INTERNAL_STARTUP)
  add_object_library(
    minimal_external_crt1_for_test
    SRCS
      minimal_external_crt1_for_test.cpp
  )

  add_libc_test(
    external_startup_link_test
    FULL_BUILD_ONLY
    BUILD_ONLY
    STARTUP
      .minimal_external_crt1_for_test
    SUITE
      libc-support-tests
    SRCS
      external_startup_link_test.cpp
  )
endif()

add_libc_test(
  str_to_float_comparison_test
  BUILD_ONLY
  SUITE
    libc-support-tests
  SRCS
    str_to_float_comparison_test.cpp
  DEPENDS
    libc.hdr.stdint_proxy
    libc.src.stdio.printf
    libc.src.stdio.fopen
    libc.src.stdio.fclose
    libc.src.stdio.fgets
    libc.src.stdlib.strtof
    libc.src.stdlib.strtod
    libc.src.stdlib.getenv
    libc.src.string.strtok
    libc.src.string.strdup
    libc.src.__support.CPP.bit
)

add_libc_test(
  weak_avl_test
  SUITE
    libc-support-tests
  SRCS
    weak_avl_test.cpp
  DEPENDS
    libc.src.__support.weak_avl
)

add_libc_test(
  wctype_utils_test
  SUITE
    libc-support-tests
  SRCS
    wctype_utils_test.cpp
  DEPENDS
    libc.src.__support.wctype_utils
    libc.src.__support.wctype.wctype_classification_utils
    libc.src.__support.macros.properties.os
)

add_libc_test(
  bytes_test
  SUITE
    libc-support-tests
  SRCS
    bytes_test.cpp
  DEPENDS
    libc.src.__support.bytes
    libc.hdr.stdint_proxy
)

add_subdirectory(CPP)
add_subdirectory(File)
add_subdirectory(pwd)
add_subdirectory(printf_core)
add_subdirectory(RPC)
add_subdirectory(OSUtil)
add_subdirectory(FPUtil)
add_subdirectory(fixed_point)
add_subdirectory(HashTable)
add_subdirectory(macros)
add_subdirectory(net)
add_subdirectory(StringUtil)
add_subdirectory(time)
add_subdirectory(threads)
add_subdirectory(wchar)
add_subdirectory(wctype)
if(LLVM_LIBC_FULL_BUILD)
  add_subdirectory(regex)
endif()
