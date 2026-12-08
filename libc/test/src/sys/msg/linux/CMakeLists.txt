add_libc_testsuite(libc-sys-msg-tests)

add_libc_test(
  msgctl_test
  SUITE
    libc-sys-msg-tests
  SRCS
    msgctl_test.cpp
  DEPENDS
    libc.hdr.errno_macros
    libc.hdr.sys_ipc_macros
    libc.hdr.sys_msg_macros
    libc.hdr.types.struct_msginfo
    libc.hdr.types.struct_msqid_ds
    libc.src.sys.msg.msgctl
    libc.test.UnitTest.ErrnoCheckingTest
)

