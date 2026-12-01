if(NOT "libc.src.search.hsearch" IN_LIST TARGET_LLVMLIBC_ENTRYPOINTS)
  return()
endif()

add_libc_test(
  bitmask_test
  SUITE
    libc-support-tests
  SRCS
    bitmask_test.cpp
  DEPENDS
    libc.src.__support.HashTable.bitmask
)

add_libc_test(
  table_test
  SUITE
    libc-support-tests
  SRCS
    table_test.cpp
  DEPENDS
    libc.hdr.types.ENTRY
    libc.src.__support.CPP.bit
    libc.src.__support.HashTable.randomness
    libc.src.__support.HashTable.table
    libc.src.__support.common
    libc.src.__support.macros.sanitizer
    libc.src.__support.memory_size
)

add_libc_test(
  group_test
  SUITE
    libc-support-tests
  SRCS
    group_test.cpp
  DEPENDS
    libc.hdr.stdint_proxy
    libc.src.__support.HashTable.bitmask
    libc.src.stdlib.rand
)
