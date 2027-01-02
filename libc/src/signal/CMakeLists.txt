if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${LIBC_TARGET_OS})
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/${LIBC_TARGET_OS})
endif()

add_entrypoint_object(
  raise
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.raise
)

add_entrypoint_object(
  kill
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.kill
)

add_entrypoint_object(
  killpg
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.killpg
)

add_entrypoint_object(
  sigaction
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigaction
)

add_entrypoint_object(
  sigpending
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigpending
)

add_entrypoint_object(
  sigaltstack
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigaltstack
)

add_entrypoint_object(
  sigprocmask
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigprocmask
)

add_entrypoint_object(
  sigsuspend
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigsuspend
)

add_entrypoint_object(
  sigtimedwait
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigtimedwait
)

add_entrypoint_object(
  sigwait
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigwait
)

add_entrypoint_object(
  sigwaitinfo
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigwaitinfo
)

add_entrypoint_object(
  pthread_sigmask
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.pthread_sigmask
)

add_entrypoint_object(
  pthread_kill
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.pthread_kill
)

add_entrypoint_object(
  sigemptyset
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigemptyset
)

add_entrypoint_object(
  sigaddset
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigaddset
)

add_entrypoint_object(
  signal
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.signal
)

add_entrypoint_object(
  sigfillset
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigfillset
)

add_entrypoint_object(
  sigdelset
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigdelset
)

add_entrypoint_object(
  sigismember
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sigismember
)

add_entrypoint_object(
  sig2str
  SRCS
    sig2str.cpp
  HDRS
    sig2str.h
  DEPENDS
    libc.hdr.signal_macros
    libc.src.__support.CPP.span
    libc.src.__support.CPP.string_view
    libc.src.__support.StringUtil.signal_to_string
    libc.src.__support.common
    libc.src.__support.macros.config
    libc.src.__support.macros.null_check
)

add_entrypoint_object(
  str2sig
  SRCS
    str2sig.cpp
  HDRS
    str2sig.h
  DEPENDS
    libc.src.__support.CPP.string_view
    libc.src.__support.StringUtil.signal_to_string
    libc.src.__support.common
    libc.src.__support.macros.config
    libc.src.__support.macros.null_check
)
