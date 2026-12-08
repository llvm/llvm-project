add_entrypoint_object(
  msgctl
  SRCS
    msgctl.cpp
  HDRS
    ../msgctl.h
  DEPENDS
    libc.hdr.types.struct_msqid_ds
    libc.src.__support.OSUtil.linux.syscall_wrappers.msgctl
    libc.src.__support.error_or
    libc.src.__support.libc_errno
    libc.src.errno.errno
)

