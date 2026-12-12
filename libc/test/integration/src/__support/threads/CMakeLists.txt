if(NOT (TARGET libc.src.__support.threads.thread AND
    TARGET libc.src.__support.threads.mutex))
  return()
endif()

add_libc_testsuite(libc-support-threads-integration-tests PARENT libc-integration-tests)

if(TARGET libc.src.__support.threads.futex_utils)
  add_header_library(
    thread_test_support
    HDRS
      thread_test_support.h
    DEPENDS
      libc.hdr.stdint_proxy
      libc.hdr.types.size_t
      libc.src.__support.CPP.atomic
      libc.src.__support.CPP.type_traits
      libc.src.__support.CPP.utility
      libc.src.__support.macros.attributes
      libc.src.__support.macros.config
      libc.src.__support.threads.futex_utils
      libc.src.__support.threads.sleep
      libc.src.__support.threads.thread
      libc.src.__support.threads.thread_attributes
  )
endif()

if(TARGET libc.src.__support.threads.callonce AND
    TARGET libc.test.integration.src.__support.threads.thread_test_support)
  add_integration_test(
    callonce_spurious_wake_test
    SUITE
      libc-support-threads-integration-tests
    SRCS
      callonce_spurious_wake_test.cpp
    DEPENDS
      .thread_test_support
      libc.src.__support.threads.callonce
  )

  add_integration_test(
    callonce_publication_test
    SUITE
      libc-support-threads-integration-tests
    SRCS
      callonce_publication_test.cpp
    DEPENDS
      .thread_test_support
      libc.src.__support.CPP.atomic
      libc.src.__support.threads.callonce
  )
endif()

if(TARGET libc.src.__support.threads.cleanup_scope AND
    TARGET libc.test.integration.src.__support.threads.thread_test_support)
  add_integration_test(
    cleanup_scope_test
    SUITE
      libc-support-threads-integration-tests
    SRCS
      cleanup_scope_test.cpp
    DEPENDS
      .thread_test_support
      libc.hdr.stdint_proxy
      libc.src.__support.threads.cleanup_scope
  )
endif()

if(TARGET libc.src.__support.threads.callonce_cleanup AND
    TARGET libc.test.integration.src.__support.threads.thread_test_support)
  add_integration_test(
    callonce_exit_recovery_test
    SUITE
      libc-support-threads-integration-tests
    SRCS
      callonce_exit_recovery_test.cpp
    DEPENDS
      .thread_test_support
      libc.hdr.stdint_proxy
      libc.src.__support.CPP.atomic
      libc.src.__support.threads.callonce
      libc.src.__support.threads.callonce_cleanup
  )

  add_integration_test(
    callonce_nested_exit_test
    SUITE
      libc-support-threads-integration-tests
    SRCS
      callonce_nested_exit_test.cpp
    DEPENDS
      .thread_test_support
      libc.hdr.stdint_proxy
      libc.src.__support.CPP.atomic
      libc.src.__support.threads.callonce
      libc.src.__support.threads.callonce_cleanup
  )
endif()

add_integration_test(
  thread_detach_test
  SUITE
    libc-support-threads-integration-tests
  SRCS
    thread_detach_test.cpp
  DEPENDS
    libc.src.__support.threads.mutex
    libc.src.__support.threads.thread
)

add_integration_test(
  thread_tls_test
  SUITE
    libc-support-threads-integration-tests
  SRCS
    thread_tls_test.cpp
  DEPENDS
    libc.src.__support.threads.thread
)

add_integration_test(
  main_exit_test
  SUITE
    libc-support-threads-integration-tests
  SRCS
    main_exit_test.cpp
  DEPENDS
    libc.src.stdlib.__cxa_thread_atexit_impl
)

add_integration_test(
  double_exit_test
  SUITE
    libc-support-threads-integration-tests
  SRCS
    double_exit_test.cpp
  DEPENDS
    libc.src.stdlib.exit
    libc.src.stdlib.__cxa_thread_atexit_impl
)

add_integration_test(
  futex_requeue_test
  SUITE
    libc-support-threads-integration-tests
  SRCS
    futex_requeue_test.cpp
  DEPENDS
    libc.hdr.errno_macros
    libc.include.pthread
    libc.src.pthread.pthread_create
    libc.src.pthread.pthread_join
)

add_integration_test(
  cndvar_test
  SUITE
    libc-support-threads-integration-tests
  SRCS
    cndvar_test.cpp
  DEPENDS
    libc.hdr.time_macros
    libc.src.__support.CPP.expected
    libc.src.__support.threads.CndVar
    libc.src.__support.threads.mutex
    libc.src.__support.threads.mutex_common
    libc.src.__support.threads.sleep
    libc.src.__support.time.clock_gettime
    libc.src.threads.thrd_create
    libc.src.threads.thrd_join
)
