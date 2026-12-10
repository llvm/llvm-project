if(NOT (LIBC_CONF_THREAD_MODE STREQUAL LIBC_THREAD_MODE_PLATFORM AND
    TARGET libc.src.__support.threads.thread AND
    TARGET libc.src.__support.File.file_mutex AND
    TARGET libc.test.integration.src.__support.threads.thread_test_support))
  return()
endif()

add_libc_testsuite(
  libc-support-file-integration-tests
  PARENT libc-integration-tests
)

add_integration_test(
  file_mutex_test
  SUITE
    libc-support-file-integration-tests
  SRCS
    file_mutex_test.cpp
  DEPENDS
    libc.src.__support.CPP.atomic
    libc.src.__support.File.file_mutex
    libc.src.__support.threads.sleep
    libc.test.integration.src.__support.threads.thread_test_support
)
