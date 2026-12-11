// RUN: %clangxx_msan -O0 %s -o %t && %run %t

// readlink/readlinkat return the byte count in res and do not NUL-terminate;
// getsockopt writes *optlen bytes of binary option data; accept, accept4,
// getsockname, getpeername, and recvfrom write *addrlen bytes of sockaddr data.
// Verify that the POST hooks unpoison the exact length written by the kernel
// and safely handle null pointers.

#include <assert.h>
#include <fcntl.h>
#include <string.h>
#include <sys/socket.h>

#include <sanitizer/linux_syscall_hooks.h>
#include <sanitizer/msan_interface.h>

template <typename PreFn, typename PostFn>
static void test_sockaddr_hooks(PreFn pre, PostFn post,
                                bool unpoisons_len_when_addr_null) {
  // Unpoisons *addrlen bytes (> sizeof(sockaddr), e.g. IPv6 28B).
  sockaddr_storage addr;
  socklen_t len = 28;
  pre(&addr, &len);
  __msan_poison(&addr, sizeof(addr));
  __msan_poison(&len, sizeof(len));
  post(&addr, &len);
  assert(__msan_test_shadow(&len, sizeof(len)) == -1);
  assert(__msan_test_shadow(&addr, sizeof(addr)) == 28);

  // NULL addrlen: safe and addr stays untouched.
  __msan_poison(&addr, sizeof(addr));
  pre(&addr, nullptr);
  post(&addr, nullptr);
  assert(__msan_test_shadow(&addr, sizeof(addr)) == 0);

  // NULL addr: accept/accept4/recvfrom ignore addrlen; getsockname/getpeername
  // still unpoison addrlen without dereferencing addr.
  __msan_poison(&len, sizeof(len));
  if (!unpoisons_len_when_addr_null)
    pre(nullptr, &len);
  post(nullptr, &len);
  assert(__msan_test_shadow(&len, sizeof(len)) ==
         (unpoisons_len_when_addr_null ? -1 : 0));
}

int main() {
  {
    char buf[64];
    memset(buf, 'x', 64);
    buf[63] = 0; // in-bounds NUL so a stray strlen would run to 63, not OOB
    __msan_poison(buf, 64);
    __sanitizer_syscall_post_readlink(3, "/x", buf, 64);
    assert(__msan_test_shadow(buf, 64) == 3); // exactly res bytes
  }
  {
    char buf[64];
    memset(buf, 'x', 64);
    buf[63] = 0;
    __msan_poison(buf, 64);
    __sanitizer_syscall_post_readlinkat(3, AT_FDCWD, "/x", buf, 64);
    assert(__msan_test_shadow(buf, 64) == 3);
  }
  {
    unsigned char ov[16];
    __msan_poison(ov, 16);
    socklen_t ol = 4;
    __sanitizer_syscall_post_getsockopt(0, 3, 1, 2, ov, &ol);
    assert(__msan_test_shadow(ov, 16) == 4); // exactly *optlen bytes
  }
  {
    // optlen == NULL: the hook must not dereference it and must leave optval
    // untouched (getsockopt cannot succeed with a NULL optlen, but the hook is
    // called with raw arguments and must stay safe regardless).
    unsigned char ov[16];
    __msan_poison(ov, 16);
    __sanitizer_syscall_post_getsockopt(0, 3, 1, 2, ov, nullptr);
    assert(__msan_test_shadow(ov, 16) == 0); // nothing unpoisoned
  }
  {
    // optval == NULL: only optlen is unpoisoned, optval is never dereferenced.
    socklen_t ol = 4;
    __msan_poison(&ol, sizeof(ol));
    __sanitizer_syscall_post_getsockopt(0, 3, 1, 2, nullptr, &ol);
    assert(__msan_test_shadow(&ol, sizeof(ol)) == -1);
  }
  test_sockaddr_hooks(
      [](void *a, void *l) { __sanitizer_syscall_pre_accept(3, a, l); },
      [](void *a, void *l) { __sanitizer_syscall_post_accept(4, 3, a, l); },
      /*unpoisons_len_when_addr_null=*/false);
  test_sockaddr_hooks(
      [](void *a, void *l) { __sanitizer_syscall_pre_accept4(3, a, l, 0); },
      [](void *a, void *l) { __sanitizer_syscall_post_accept4(4, 3, a, l, 0); },
      /*unpoisons_len_when_addr_null=*/false);
  test_sockaddr_hooks(
      [](void *a, void *l) { __sanitizer_syscall_pre_getsockname(3, a, l); },
      [](void *a, void *l) {
        __sanitizer_syscall_post_getsockname(0, 3, a, l);
      },
      /*unpoisons_len_when_addr_null=*/true);
  test_sockaddr_hooks(
      [](void *a, void *l) { __sanitizer_syscall_pre_getpeername(3, a, l); },
      [](void *a, void *l) {
        __sanitizer_syscall_post_getpeername(0, 3, a, l);
      },
      /*unpoisons_len_when_addr_null=*/true);
  {
    char buf[16];
    test_sockaddr_hooks(
        [&](void *a, void *l) {
          __sanitizer_syscall_pre_recvfrom(3, buf, sizeof(buf), 0, a, l);
        },
        [&](void *a, void *l) {
          __msan_poison(buf, sizeof(buf));
          __sanitizer_syscall_post_recvfrom(5, 3, buf, sizeof(buf), 0, a, l);
          assert(__msan_test_shadow(buf, sizeof(buf)) == 5);
        },
        /*unpoisons_len_when_addr_null=*/false);
  }
  return 0;
}
