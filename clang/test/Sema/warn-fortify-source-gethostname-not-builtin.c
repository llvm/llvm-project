// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x c %s -verify
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x c++ %s -verify
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x c %s -DMISMATCHED_SIG -verify
// expected-no-diagnostics

// Declarations that are not POSIX/BSD gethostname, getdomainname, or getgroups
// should not trigger -Wfortify-source diagnostics:
//   * file-local declarations with internal linkage;
//   * in C++, declarations without C language linkage;
//   * C-linkage declarations whose argument count or parameter types do not
//     match POSIX/BSD signatures.

typedef unsigned long size_t;
typedef unsigned int gid_t;

#ifdef MISMATCHED_SIG
int gethostname(char *name);
int getdomainname(const char *name, size_t len);
int getgroups(int size, char *list);

void call_mismatched(void) {
  char buf[4];
  (void)gethostname(buf);
  (void)getdomainname(buf, 10);
  (void)getgroups(10, buf);
}
#else
static int gethostname(char *name, size_t len) {
  (void)name;
  (void)len;
  return 0;
}

static int getdomainname(char *name, size_t len) {
  (void)name;
  (void)len;
  return 0;
}

static int getgroups(int size, gid_t *list) {
  (void)size;
  (void)list;
  return 0;
}

void call_static(void) {
  char buf[4];
  gid_t list[2];
  (void)gethostname(buf, 10);
  (void)getdomainname(buf, 10);
  (void)getgroups(10, list);
  (void)getgroups(-1, list);
}

#ifdef __cplusplus
namespace user {
int gethostname(char *, size_t);
int getdomainname(char *, size_t);
int getgroups(int, gid_t *);

void call(void) {
  char buf[4];
  gid_t list[2];
  (void)user::gethostname(buf, 10);
  (void)user::getdomainname(buf, 10);
  (void)user::getgroups(10, list);
  (void)user::getgroups(-1, list);
}
} // namespace user
#endif
#endif
