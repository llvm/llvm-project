// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -DEXPECT_4096 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple aarch64-linux-android -DEXPECT_4096 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple arm64-apple-macosx11.0 -DEXPECT_1024 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple i686-unknown-gnu -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-unknown-freebsd -fsyntax-only -verify %s

char *realpath(const char *path, char *resolved_path);

void test_realpath(const char *path, char *unknown_buf) {
  realpath(path, (char *)0);
  realpath(path, unknown_buf);

#if defined(EXPECT_4096)
  char ok_buf[4096];
  char small_buf[4095];
  char darwin_buf[1024];
  realpath(path, ok_buf);
  realpath(path, small_buf);  // expected-warning {{'realpath' may overflow; destination buffer has size 4095, but at least 4096 bytes are required (or pass a null pointer to dynamically allocate)}}
  realpath(path, darwin_buf); // expected-warning {{'realpath' may overflow; destination buffer has size 1024, but at least 4096 bytes are required (or pass a null pointer to dynamically allocate)}}
#elif defined(EXPECT_1024)
  char ok_buf[1024];
  char small_buf[1023];
  realpath(path, ok_buf);
  realpath(path, small_buf); // expected-warning {{'realpath' may overflow; destination buffer has size 1023, but at least 1024 bytes are required (or pass a null pointer to dynamically allocate)}}
#else
  // expected-no-diagnostics
  char tiny_buf[16];
  realpath(path, tiny_buf);
#endif
}
