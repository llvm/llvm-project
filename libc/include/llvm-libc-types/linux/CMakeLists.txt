add_header(
  loff_t
  HDR
    loff_t.h
)

add_header(
  struct_sysinfo
  HDR
    struct_sysinfo.h
)

add_header(
  struct_tcp_info
  HDR
    struct_tcp_info.h
  DEPENDS
    libc.include.llvm-libc-macros.stdint_macros
)

add_header(
  struct_ifmap
  HDR
    struct_ifmap.h
)

add_header(
  struct_ifreq
  HDR
    struct_ifreq.h
  DEPENDS
    .struct_ifmap
    libc.include.llvm-libc-macros.net_if_macros
    libc.include.llvm-libc-types.struct_sockaddr
)

add_header(
  struct_msqid_ds
  HDR
    struct_msqid_ds.h
  DEPENDS
    libc.include.llvm-libc-types.msglen_t
    libc.include.llvm-libc-types.msgqnum_t
    libc.include.llvm-libc-types.pid_t
    libc.include.llvm-libc-types.struct_ipc_perm
    libc.include.llvm-libc-types.time_t
)
