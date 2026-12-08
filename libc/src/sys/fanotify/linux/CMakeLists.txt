add_entrypoint_object(
  fanotify_init
  SRCS
    fanotify_init.cpp
  HDRS
    ../fanotify_init.h
  DEPENDS
    libc.src.__support.OSUtil.linux.syscall_wrappers.fanotify_init
    libc.src.__support.error_or
    libc.src.__support.libc_errno
    libc.src.errno.errno
)

