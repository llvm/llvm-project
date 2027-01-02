if(LIBC_CONF_PRINTF_DISABLE_INDEX_MODE)
  libc_add_definition(parser_test_copts "LIBC_COPT_PRINTF_DISABLE_INDEX_MODE")
endif()
if(LIBC_CONF_PRINTF_DISABLE_WRITE_INT)
  libc_add_definition(parser_test_copts "LIBC_COPT_PRINTF_DISABLE_WRITE_INT")
  libc_add_definition(converter_test_copts "LIBC_COPT_PRINTF_DISABLE_WRITE_INT")
endif()
if(LIBC_CONF_PRINTF_DISABLE_STRERROR)
  libc_add_definition(converter_test_copts "LIBC_COPT_PRINTF_DISABLE_STRERROR")
endif()

add_libc_test(
  parser_test
  SUITE
    libc-support-tests
  SRCS
    parser_test.cpp
  DEPENDS
    libc.src.__support.printf_core.parser
    libc.src.__support.printf_core.core_structs
    libc.src.__support.CPP.bit
    libc.src.__support.CPP.string_view
    libc.src.__support.CPP.type_traits
    libc.src.__support.CPP.utility
    libc.src.__support.arg_list
    libc.src.__support.macros.properties.types
    libc.test.UnitTest.CharLiteralUtils
    libc.test.UnitTest.PrintfMatcher
  COMPILE_OPTIONS
    ${parser_test_copts}
)

add_libc_test(
  writer_test
  SUITE
    libc-support-tests
  SRCS
    writer_test.cpp
  DEPENDS
    libc.test.UnitTest.CharLiteralUtils
    libc.src.__support.printf_core.writer
    libc.src.string.memory_utils.inline_memcpy
    libc.src.__support.CPP.string_view
)

add_libc_test(
  converter_test
  SUITE
    libc-support-tests
  SRCS
    converter_test.cpp
  DEPENDS
    libc.hdr.errno_macros
    libc.hdr.stdint_proxy
    libc.hdr.types.size_t
    libc.src.__support.printf_core.converter
    libc.src.__support.printf_core.writer
    libc.src.__support.printf_core.core_structs
    libc.test.UnitTest.CharLiteralUtils
  COMPILE_OPTIONS
    ${converter_test_copts}
)
