// RUN: %clang_cc1 -triple x86_64-apple-macosx10.14.0 %s -verify
// RUN: %clang_cc1 -triple x86_64-apple-macosx10.14.0 %s -verify -DUSE_BUILTINS
// RUN: %clang_cc1 -xc++ -triple x86_64-apple-macosx10.14.0 %s -verify
// RUN: %clang_cc1 -xc++ -triple x86_64-apple-macosx10.14.0 %s -verify -DUSE_BUILTINS

// RUN: %clang_cc1 -triple x86_64-apple-macosx10.14.0 %s -verify -fexperimental-new-constant-interpreter
// RUN: %clang_cc1 -triple x86_64-apple-macosx10.14.0 %s -verify -DUSE_BUILTINS -fexperimental-new-constant-interpreter
// RUN: %clang_cc1 -xc++ -triple x86_64-apple-macosx10.14.0 %s -verify -fexperimental-new-constant-interpreter
// RUN: %clang_cc1 -xc++ -triple x86_64-apple-macosx10.14.0 %s -verify -DUSE_BUILTINS -fexperimental-new-constant-interpreter

typedef unsigned long size_t;
typedef long ssize_t;
typedef unsigned int socklen_t;
struct sockaddr;
struct pollfd {
  int fd;
  short events;
  short revents;
};
struct timespec;
typedef unsigned long sigset_t;
typedef unsigned long sigset64_t;
typedef struct _IO_FILE FILE;

#ifdef __cplusplus
extern "C" {
#endif

extern int sprintf(char *str, const char *format, ...);
extern int vsprintf(char *str, const char *format, __builtin_va_list ap);

#if defined(USE_BUILTINS)
#define memcpy(x,y,z) __builtin_memcpy(x,y,z)
#define sprintf(x, ...) __builtin_sprintf(x, __VA_ARGS__)
#define vsprintf(x, y, z) __builtin_vsprintf(x, y, z)
// Also test the Windows winsock2.h signature where len is a signed int.
int recv(int, char *, int, int);
int recvfrom(int, char *, int, int, struct sockaddr *, int *);
int send(int, const char *, int, int);
int sendto(int, const char *, int, int, const struct sockaddr *, int);
// Windows winsock2.h gethostname and Darwin/FreeBSD getdomainname take int.
int gethostname(char *, int);
int getdomainname(char *, int);
typedef unsigned short gid_t;
typedef unsigned int nfds_t;
#else
void *memcpy(void *dst, const void *src, size_t c);
ssize_t recv(int, void *, size_t, int);
ssize_t recvfrom(int, void *, size_t, int, struct sockaddr *, socklen_t *);
ssize_t send(int, const void *, size_t, int);
#ifndef __cplusplus
// Under _GNU_SOURCE in C mode, glibc's <sys/socket.h> declares sendto's
// dest_addr parameter as a transparent_union (__CONST_SOCKADDR_ARG) so callers
// can pass struct sockaddr_in *, etc. without casting to struct sockaddr *.
struct sockaddr_in;
typedef union {
  const struct sockaddr *__sockaddr__;
  const struct sockaddr_in *__sockaddr_in__;
} __CONST_SOCKADDR_ARG __attribute__((transparent_union));
ssize_t sendto(int, const void *, size_t, int, __CONST_SOCKADDR_ARG, socklen_t);
#else
ssize_t sendto(int, const void *, size_t, int, const struct sockaddr *,
               socklen_t);
#endif
int gethostname(char *, size_t);
int getdomainname(char *, size_t);
typedef unsigned int gid_t;
typedef unsigned long nfds_t;
#endif
int getgroups(int, gid_t *);
int poll(struct pollfd *, nfds_t, int);
int ppoll(struct pollfd *, nfds_t, const struct timespec *, const sigset_t *);
int ppoll64(struct pollfd *, nfds_t, const struct timespec *,
            const sigset64_t *);
void bcopy(const void *src, void *dst, size_t n);
void bzero(void *dst, size_t n);
size_t fread(void *ptr, size_t size, size_t nmemb, FILE *stream);
size_t fwrite(const void *ptr, size_t size, size_t nmemb, FILE *stream);
char *fgets(char *s, int size, FILE *stream);
void *memccpy(void *dst, const void *src, int c, size_t n);
void *memset_explicit(void *dst, int c, size_t n);
void explicit_bzero(void *dst, size_t n);
size_t fread_unlocked(void *ptr, size_t size, size_t nmemb, FILE *stream);
size_t fwrite_unlocked(const void *ptr, size_t size, size_t nmemb, FILE *stream);
char *fgets_unlocked(char *s, int size, FILE *stream);

#ifdef __cplusplus
}
#endif

// umask is recognized as a builtin by name; this header just supplies a
// realistic system-header declaration and the mode_t typedef used below.
#include "Inputs/warn-fortify-source-umask.h"

void call_memcpy(void) {
  char dst[10];
  char src[20];
  memcpy(dst, src, 20); // expected-warning {{memcpy' will always overflow; destination buffer has size 10, but size argument is 20}}

  if (sizeof(dst) == sizeof(src))
    memcpy(dst, src, 20); // no warning, unreachable
}

void call_memcpy_type(void) {
  struct pair {
    int first;
    int second;
  };
  struct pair p;
  char buf[20];
  memcpy(&p.first, buf, 20); // expected-warning {{memcpy' will always overflow; destination buffer has size 8, but size argument is 20}}
}

void call_strncat(void) {
  char s1[10], s2[20];
  __builtin_strncat(s2, s1, 20);
  __builtin_strncat(s1, s2, 20); // expected-warning {{'strncat' size argument is too large; destination buffer has size 10, but size argument is 20}}
}

void call_strncpy(void) {
  char s1[10], s2[20];
  __builtin_strncpy(s2, s1, 20);
  __builtin_strncpy(s1, s2, 20); // expected-warning {{'strncpy' size argument is too large; destination buffer has size 10, but size argument is 20}}
}

void call_stpncpy(void) {
  char s1[10], s2[20];
  __builtin_stpncpy(s2, s1, 20);
  __builtin_stpncpy(s1, s2, 20); // expected-warning {{'stpncpy' size argument is too large; destination buffer has size 10, but size argument is 20}}
}

void call_strlcat(void) {
  char s1[10], s2[20];
  __builtin_strlcat(s2, s1, 20);
  __builtin_strlcat(s1, s2, 20); // expected-warning {{'strlcat' size argument is too large; destination buffer has size 10, but size argument is 20}}
}

void call_strlcpy(void) {
  char s1[10], s2[20];
  __builtin_strlcpy(s2, s1, 20);
  __builtin_strlcpy(s1, s2, 20); // expected-warning {{'strlcpy' size argument is too large; destination buffer has size 10, but size argument is 20}}
}

void call_strcpy(void) {
  const char *const src = "abcd";
  char dst[4];
  __builtin_strcpy(dst, src); // expected-warning {{'strcpy' will always overflow; destination buffer has size 4, but the source string has length 5 (including NUL byte)}}
}

void call_strcpy_nowarn(void) {
  const char *const src = "abcd";
  char dst[5];
  // We should not get a warning here.
  __builtin_strcpy(dst, src);
}

void call_strcat(void) {
  const char *const src = "abcd";
  char dst1[5];
  char dst2[4];
  __builtin_strcat(dst1, src);
  __builtin_strcat(dst2, src); // expected-warning {{'strcat' will always overflow; destination buffer has size 4, but the source string has length 5 (including NUL byte)}}
}

void call_stpcpy(void) {
  const char *const src = "abcd";
  char dst1[5];
  char dst2[4];
  __builtin_stpcpy(dst1, src);
  __builtin_stpcpy(dst2, src); // expected-warning {{'stpcpy' will always overflow; destination buffer has size 4, but the source string has length 5 (including NUL byte)}}
}

void call_memmove(void) {
  char s1[10], s2[20];
  __builtin_memmove(s2, s1, 20); // expected-warning {{'memmove' reading 20 bytes from a region of size 10}}
  __builtin_memmove(s1, s2, 20); // expected-warning {{'memmove' will always overflow; destination buffer has size 10, but size argument is 20}}
}

void call_memset(void) {
  char buf[10];
  __builtin_memset(buf, 0xff, 10);
  __builtin_memset(buf, 0xff, 11); // expected-warning {{'memset' will always overflow; destination buffer has size 10, but size argument is 11}}
}

void call_bcopy_bzero(void) {
  char src[20], dst[10];
  bcopy(src, dst, 20); // expected-warning {{'bcopy' will always overflow; destination buffer has size 10, but size argument is 20}}
  bzero(dst, 11); // expected-warning {{'bzero' will always overflow; destination buffer has size 10, but size argument is 11}}
  __builtin_bcopy(src, dst, 10);
  __builtin_bcopy(src, dst, 20); // expected-warning {{'bcopy' will always overflow; destination buffer has size 10, but size argument is 20}}
  __builtin_bzero(dst, 10);
  __builtin_bzero(dst, 11); // expected-warning {{'bzero' will always overflow; destination buffer has size 10, but size argument is 11}}
}

void call_memccpy_explicit_zero(size_t runtime_n) {
  char src[20], dst[10];
  memccpy(dst, src, '\0', 0);
  memccpy(dst, src, '\0', 10);
  memccpy(dst, src, '\0', 11); // expected-warning {{'memccpy' size argument is too large; destination buffer has size 10, but size argument is 11}}
  memccpy(dst, src, '\0', -1); // expected-warning {{'memccpy' size argument is too large; destination buffer has size 10, but size argument is 18446744073709551615}}
  // memccpy stops at the stop byte, so passing sizeof(dst) with a shorter
  // source string should not trigger an overread warning.
  memccpy(dst, "hi", '\0', sizeof(dst));
  memccpy(dst, src, '\0', runtime_n);

  memset_explicit(dst, 0, 0);
  memset_explicit(dst, 0, 10);
  memset_explicit(dst, 0, 11); // expected-warning {{'memset_explicit' will always overflow; destination buffer has size 10, but size argument is 11}}
  memset_explicit(dst, 0, -1); // expected-warning {{'memset_explicit' will always overflow; destination buffer has size 10, but size argument is 18446744073709551615}}
  memset_explicit(dst, 0, runtime_n);

  explicit_bzero(dst, 0);
  explicit_bzero(dst, 10);
  explicit_bzero(dst, 11); // expected-warning {{'explicit_bzero' will always overflow; destination buffer has size 10, but size argument is 11}}
  explicit_bzero(dst, -1); // expected-warning {{'explicit_bzero' will always overflow; destination buffer has size 10, but size argument is 18446744073709551615}}
  explicit_bzero(dst, runtime_n);
}

void call_fread_fwrite_fgets(FILE *fp) {
  char src[4];
  fread(src, 2, 3, fp); // expected-warning {{'fread' will always overflow; destination buffer has size 4, but size argument is 6}}
  fread(src, 1ULL << 32, 1ULL << 32, fp); // expected-warning {{'fread' will always overflow; destination buffer has size 4, but size argument is 18446744073709551616}}
  fwrite(src, 2, 3, fp); // expected-warning {{'fwrite' will always read past the end of the source buffer; source buffer has size 4, but the size is 6}}
  fgets(src, 5, fp); // expected-warning {{'fgets' size argument is too large; destination buffer has size 4, but size argument is 5}}
  fgets(src, -1, fp); // expected-warning {{'fgets' size argument is negative}}

  fread(src, 2, 2, fp);
  fread(src, 0, 10, fp);
  fwrite(src, 2, 2, fp);
  fgets(src, 4, fp);
  fgets(src, 0, fp);
}

void call_fread_fwrite_fgets_unlocked(FILE *fp, size_t runtime_n,
                                      int runtime_int) {
  char buf[4];
  fread_unlocked(buf, 2, 3, fp); // expected-warning {{'fread_unlocked' will always overflow; destination buffer has size 4, but size argument is 6}}
  fread_unlocked(buf, 1ULL << 32, 1ULL << 32, fp); // expected-warning {{'fread_unlocked' will always overflow; destination buffer has size 4, but size argument is 18446744073709551616}}
  fread_unlocked(buf, -1, 1, fp); // expected-warning {{'fread_unlocked' will always overflow; destination buffer has size 4, but size argument is 18446744073709551615}}
  fwrite_unlocked(buf, 2, 3, fp); // expected-warning {{'fwrite_unlocked' will always read past the end of the source buffer; source buffer has size 4, but the size is 6}}
  fwrite_unlocked(buf, 1ULL << 32, 1ULL << 32, fp); // expected-warning {{'fwrite_unlocked' will always read past the end of the source buffer; source buffer has size 4, but the size is 18446744073709551616}}
  fwrite_unlocked(buf, -1, 1, fp); // expected-warning {{'fwrite_unlocked' will always read past the end of the source buffer; source buffer has size 4, but the size is 18446744073709551615}}
  fgets_unlocked(buf, 5, fp); // expected-warning {{'fgets_unlocked' size argument is too large; destination buffer has size 4, but size argument is 5}}
  fgets_unlocked(buf, -1, fp); // expected-warning {{'fgets_unlocked' size argument is negative}}

  fread_unlocked(buf, 2, 2, fp);
  fread_unlocked(buf, 0, 10, fp);
  fread_unlocked(buf, 10, 0, fp);
  fread_unlocked(buf, runtime_n, 2, fp);
  fwrite_unlocked(buf, 2, 2, fp);
  fwrite_unlocked(buf, 0, 10, fp);
  fwrite_unlocked(buf, 10, 0, fp);
  fwrite_unlocked(buf, runtime_n, 2, fp);
  fgets_unlocked(buf, 4, fp);
  fgets_unlocked(buf, 0, fp);
  fgets_unlocked(buf, runtime_int, fp);
}

void call_snprintf(double d, int n) {
  char buf[10];
  __builtin_snprintf(buf, 10, "merp");
  __builtin_snprintf(buf, 11, "merp"); // expected-warning {{'snprintf' size argument is too large; destination buffer has size 10, but size argument is 11}}
  __builtin_snprintf(buf, 0, "merp");
  __builtin_snprintf(buf, 3, "merp"); // expected-warning {{'snprintf' will always be truncated; specified size is 3, but format string expands to at least 5}}
  __builtin_snprintf(buf, 4, "merp"); // expected-warning {{'snprintf' will always be truncated; specified size is 4, but format string expands to at least 5}}
  __builtin_snprintf(buf, 5, "merp");
  __builtin_snprintf(buf, 1, "%.1000g", d); // expected-warning {{'snprintf' will always be truncated; specified size is 1, but format string expands to at least 2}}
  __builtin_snprintf(buf, 5, "%.1000g", d);
  __builtin_snprintf(buf, 5, "%.1000G", d);
  __builtin_snprintf(buf, 10, " %#08x", n);
  __builtin_snprintf(buf, 2, "%#x", n);
  __builtin_snprintf(buf, 2, "%#X", n);
  __builtin_snprintf(buf, 2, "%#o", n);
  __builtin_snprintf(buf, 1, "%#x", n); // expected-warning {{'snprintf' will always be truncated; specified size is 1, but format string expands to at least 2}}
  __builtin_snprintf(buf, 1, "%#X", n); // expected-warning {{'snprintf' will always be truncated; specified size is 1, but format string expands to at least 2}}
  __builtin_snprintf(buf, 1, "%#o", n); // expected-warning {{'snprintf' will always be truncated; specified size is 1, but format string expands to at least 2}}
}

void call_vsnprintf(void) {
  char buf[10];
  __builtin_va_list list;
  __builtin_vsnprintf(buf, 10, "merp", list);
  __builtin_vsnprintf(buf, 11, "merp", list); // expected-warning {{'vsnprintf' size argument is too large; destination buffer has size 10, but size argument is 11}}
  __builtin_vsnprintf(buf, 0, "merp", list);
  __builtin_vsnprintf(buf, 3, "merp", list); // expected-warning {{'vsnprintf' will always be truncated; specified size is 3, but format string expands to at least 5}}
  __builtin_vsnprintf(buf, 4, "merp", list); // expected-warning {{'vsnprintf' will always be truncated; specified size is 4, but format string expands to at least 5}}
  __builtin_vsnprintf(buf, 5, "merp", list);
  __builtin_vsnprintf(buf, 1, "%.1000g", list); // expected-warning {{'vsnprintf' will always be truncated; specified size is 1, but format string expands to at least 2}}
  __builtin_vsnprintf(buf, 5, "%.1000g", list);
  __builtin_vsnprintf(buf, 5, "%.1000G", list);
  __builtin_vsnprintf(buf, 10, " %#08x", list);
  __builtin_vsnprintf(buf, 2, "%#x", list);
  __builtin_vsnprintf(buf, 2, "%#X", list);
  __builtin_vsnprintf(buf, 2, "%#o", list);
  __builtin_vsnprintf(buf, 1, "%#x", list); // expected-warning {{'vsnprintf' will always be truncated; specified size is 1, but format string expands to at least 2}}
  __builtin_vsnprintf(buf, 1, "%#X", list); // expected-warning {{'vsnprintf' will always be truncated; specified size is 1, but format string expands to at least 2}}
  __builtin_vsnprintf(buf, 1, "%#o", list); // expected-warning {{'vsnprintf' will always be truncated; specified size is 1, but format string expands to at least 2}}
}

void call_sprintf_chk(char *buf) {
  __builtin___sprintf_chk(buf, 1, 6, "hell\n");
  __builtin___sprintf_chk(buf, 1, 5, "hell\n");     // expected-warning {{'sprintf' will always overflow; destination buffer has size 5, but format string expands to at least 6}}
  __builtin___sprintf_chk(buf, 1, 6, "hell\0 boy"); // expected-warning {{format string contains '\0' within the string body}}
  __builtin___sprintf_chk(buf, 1, 2, "hell\0 boy"); // expected-warning {{format string contains '\0' within the string body}} \
                                                    // expected-warning {{'sprintf' will always overflow; destination buffer has size 2, but format string expands to at least 5}}
  __builtin___sprintf_chk(buf, 1, 6, "hello");
  __builtin___sprintf_chk(buf, 1, 5, "hello"); // expected-warning {{'sprintf' will always overflow; destination buffer has size 5, but format string expands to at least 6}}
  __builtin___sprintf_chk(buf, 1, 2, "%c", '9');
  __builtin___sprintf_chk(buf, 1, 1, "%c", '9'); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%d", 9);
  __builtin___sprintf_chk(buf, 1, 1, "%d", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%i", 9);
  __builtin___sprintf_chk(buf, 1, 1, "%i", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%o", 9);
  __builtin___sprintf_chk(buf, 1, 1, "%o", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%u", 9);
  __builtin___sprintf_chk(buf, 1, 1, "%u", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%x", 9);
  __builtin___sprintf_chk(buf, 1, 1, "%x", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%X", 9);
  __builtin___sprintf_chk(buf, 1, 1, "%X", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%hhd", (char)9);
  __builtin___sprintf_chk(buf, 1, 1, "%hhd", (char)9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%hd", (short)9);
  __builtin___sprintf_chk(buf, 1, 1, "%hd", (short)9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%ld", 9l);
  __builtin___sprintf_chk(buf, 1, 1, "%ld", 9l); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%lld", 9ll);
  __builtin___sprintf_chk(buf, 1, 1, "%lld", 9ll); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 2, "%%");
  __builtin___sprintf_chk(buf, 1, 1, "%%"); // expected-warning {{'sprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___sprintf_chk(buf, 1, 4, "%#x", 9);
  __builtin___sprintf_chk(buf, 1, 3, "%#x", 9);
  __builtin___sprintf_chk(buf, 1, 4, "%p", (void *)9);
  __builtin___sprintf_chk(buf, 1, 3, "%p", (void *)9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 3, but format string expands to at least 4}}
  __builtin___sprintf_chk(buf, 1, 3, "%+d", 9);
  __builtin___sprintf_chk(buf, 1, 2, "%+d", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 2, but format string expands to at least 3}}
  __builtin___sprintf_chk(buf, 1, 3, "% i", 9);
  __builtin___sprintf_chk(buf, 1, 2, "% i", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 2, but format string expands to at least 3}}
  __builtin___sprintf_chk(buf, 1, 6, "%5d", 9);
  __builtin___sprintf_chk(buf, 1, 5, "%5d", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 5, but format string expands to at least 6}}
  __builtin___sprintf_chk(buf, 1, 9, "%f", 9.f);
  __builtin___sprintf_chk(buf, 1, 8, "%f", 9.f); // expected-warning {{'sprintf' will always overflow; destination buffer has size 8, but format string expands to at least 9}}
  __builtin___sprintf_chk(buf, 1, 9, "%Lf", (long double)9.);
  __builtin___sprintf_chk(buf, 1, 8, "%Lf", (long double)9.); // expected-warning {{'sprintf' will always overflow; destination buffer has size 8, but format string expands to at least 9}}
  __builtin___sprintf_chk(buf, 1, 10, "%+f", 9.f);
  __builtin___sprintf_chk(buf, 1, 9, "%+f", 9.f); // expected-warning {{'sprintf' will always overflow; destination buffer has size 9, but format string expands to at least 10}}
  __builtin___sprintf_chk(buf, 1, 12, "%e", 9.f);
  __builtin___sprintf_chk(buf, 1, 11, "%e", 9.f); // expected-warning {{'sprintf' will always overflow; destination buffer has size 11, but format string expands to at least 12}}
}

void call_sprintf(void) {
  char buf[6];
  sprintf(buf, "hell\0 boy"); // expected-warning {{format string contains '\0' within the string body}}
  sprintf(buf, "hello b\0y"); // expected-warning {{format string contains '\0' within the string body}} \
                              // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 8}}
  sprintf(buf, "hello");
  sprintf(buf, "hello!"); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "1234%%");
  sprintf(buf, "12345%%"); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "1234%c", '9');
  sprintf(buf, "12345%c", '9'); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "1234%d", 9);
  sprintf(buf, "12345%d", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "1234%lld", 9ll);
  sprintf(buf, "12345%lld", 9ll); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "12%#x", 9);
  sprintf(buf, "123%#x", 9);
  sprintf(buf, "12%p", (void *)9);
  sprintf(buf, "123%p", (void *)9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "123%+d", 9);
  sprintf(buf, "1234%+d", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "123% i", 9);
  sprintf(buf, "1234% i", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "%5d", 9);
  sprintf(buf, "1%5d", 9); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "%.3f", 9.f);
  sprintf(buf, "5%.3f", 9.f); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "%+.2f", 9.f);
  sprintf(buf, "%+.3f", 9.f); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  sprintf(buf, "%.0e", 9.f);
  sprintf(buf, "5%.1e", 9.f); // expected-warning {{'sprintf' will always overflow; destination buffer has size 6, but format string expands to at least 8}}
}

void call_vsprintf_chk(char *buf) {
  __builtin_va_list list;
  __builtin___vsprintf_chk(buf, 1, 6, "hell\n", list);
  __builtin___vsprintf_chk(buf, 1, 5, "hell\n", list); // expected-warning {{'vsprintf' will always overflow; destination buffer has size 5, but format string expands to at least 6}}
  __builtin___vsprintf_chk(buf, 1, 6, "hell\0 boy", list); // expected-warning {{format string contains '\0' within the string body}}
  __builtin___vsprintf_chk(buf, 1, 2, "hell\0 boy", list); // expected-warning {{format string contains '\0' within the string body}} \
                                                           // expected-warning {{'vsprintf' will always overflow; destination buffer has size 2, but format string expands to at least 5}}
  __builtin___vsprintf_chk(buf, 1, 2, "%d", list);
  __builtin___vsprintf_chk(buf, 1, 1, "%d", list); // expected-warning {{'vsprintf' will always overflow; destination buffer has size 1, but format string expands to at least 2}}
  __builtin___vsprintf_chk(buf, 1, 9, "%f", list);
  __builtin___vsprintf_chk(buf, 1, 8, "%f", list); // expected-warning {{'vsprintf' will always overflow; destination buffer has size 8, but format string expands to at least 9}}
}

void call_vsprintf(void) {
  char buf[6];
  __builtin_va_list list;
  vsprintf(buf, "hell\0 boy", list); // expected-warning {{format string contains '\0' within the string body}}
  vsprintf(buf, "hello b\0y", list); // expected-warning {{format string contains '\0' within the string body}} \
                                     // expected-warning {{'vsprintf' will always overflow; destination buffer has size 6, but format string expands to at least 8}}
  vsprintf(buf, "hello", list);
  vsprintf(buf, "hello!", list); // expected-warning {{'vsprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  vsprintf(buf, "1234%d", list);
  vsprintf(buf, "12345%d", list); // expected-warning {{'vsprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
  vsprintf(buf, "%.3f", list);
  vsprintf(buf, "5%.3f", list); // expected-warning {{'vsprintf' will always overflow; destination buffer has size 6, but format string expands to at least 7}}
}

void call_umask(mode_t runtime_mode) {
  umask(0);
  umask(022);
  umask(0644);
  umask(0777);
  umask(01000);   // expected-warning {{'umask' argument sets non-file-permission bits (01000); those bits are ignored}}
  umask(0xFFFF);  // expected-warning {{'umask' argument sets non-file-permission bits (0177000); those bits are ignored}}
  umask(7777);    // expected-warning {{'umask' argument sets non-file-permission bits (017000); those bits are ignored}}
  umask(-1);      // expected-warning {{'umask' argument sets non-file-permission bits (}}
  umask(runtime_mode); // no warning, not a constant
}

void call_recv(int fd) {
  char buf[10];
  recv(fd, buf, 10, 0);
  recv(fd, buf, 11, 0); // expected-warning {{'recv' size argument is too large; destination buffer has size 10, but size argument is 11}}
  recv(fd, buf, -1, 0); // expected-warning {{'recv' size argument is too large; destination buffer has size 10, but size argument is 18446744073709551615}}
}

void call_recvfrom(int fd) {
  char buf[10];
  recvfrom(fd, buf, 10, 0, (struct sockaddr *)0, 0);
  recvfrom(fd, buf, 11, 0, (struct sockaddr *)0, 0); // expected-warning {{'recvfrom' size argument is too large; destination buffer has size 10, but size argument is 11}}
  recvfrom(fd, buf, -1, 0, (struct sockaddr *)0, 0); // expected-warning {{'recvfrom' size argument is too large; destination buffer has size 10, but size argument is 18446744073709551615}}
}

void call_recv_subobject(int fd) {
  struct {
    char first[10];
    char second[20];
  } s;
  recv(fd, s.first, 35, 0); // expected-warning {{'recv' size argument is too large; destination buffer has size 30, but size argument is 35}}
}

void call_recv_runtime(int fd, int n) {
  char buf[10];
  recv(fd, buf, n, 0);
  recvfrom(fd, buf, n, 0, (struct sockaddr *)0, 0);
}

void call_send(int fd) {
  char buf[10];
  send(fd, buf, 0, 0);
  send(fd, buf, 10, 0);
  send(fd, buf, 11, 0); // expected-warning {{'send' will always read past the end of the source buffer; source buffer has size 10, but the size is 11}}
  send(fd, buf, -1, 0); // expected-warning {{'send' will always read past the end of the source buffer; source buffer has size 10, but the size is 18446744073709551615}}
}

void call_sendto(int fd) {
  char buf[10];
  sendto(fd, buf, 0, 0, (const struct sockaddr *)0, 0);
  sendto(fd, buf, 10, 0, (const struct sockaddr *)0, 0);
  sendto(fd, buf, 11, 0, (const struct sockaddr *)0, 0); // expected-warning {{'sendto' will always read past the end of the source buffer; source buffer has size 10, but the size is 11}}
  sendto(fd, buf, -1, 0, (const struct sockaddr *)0, 0); // expected-warning {{'sendto' will always read past the end of the source buffer; source buffer has size 10, but the size is 18446744073709551615}}
}

void call_send_subobject(int fd) {
  struct {
    char first[10];
    char second[20];
  } s;
  send(fd, s.first, 35, 0); // expected-warning {{'send' will always read past the end of the source buffer; source buffer has size 30, but the size is 35}}
}

void call_send_runtime(int fd, int n) {
  char buf[10];
  send(fd, buf, n, 0);
  sendto(fd, buf, n, 0, (const struct sockaddr *)0, 0);
}

#if !defined(__cplusplus) && !defined(USE_BUILTINS)
void call_sendto_transparent_union(int fd, const struct sockaddr *addr,
                                   const struct sockaddr_in *addr_in) {
  char buf[10];
  sendto(fd, buf, 10, 0, addr, 0);
  sendto(fd, buf, 11, 0, addr, 0); // expected-warning {{'sendto' will always read past the end of the source buffer; source buffer has size 10, but the size is 11}}
  sendto(fd, buf, 10, 0, addr_in, 0);
  sendto(fd, buf, 11, 0, addr_in, 0); // expected-warning {{'sendto' will always read past the end of the source buffer; source buffer has size 10, but the size is 11}}
}
#endif

void call_poll(void) {
  struct pollfd fds[2];
  struct pollfd single_fd;
  poll(fds, 2, 0);
  poll(fds, 3, 0); // expected-warning {{'poll' size argument is too large; destination buffer has size 16, but size argument is 24}}
  poll(fds, -1, 0); // expected-warning-re {{'poll' size argument is too large; destination buffer has size 16, but size argument is {{34359738360|147573952589676412920}}}}
#if !defined(USE_BUILTINS)
  poll(fds, ((nfds_t)1 << 61) + 1, 0); // expected-warning {{'poll' size argument is too large; destination buffer has size 16, but size argument is 18446744073709551624}}
#endif
  poll(&single_fd, 1, 0);
  poll(&single_fd, 2, 0); // expected-warning {{'poll' size argument is too large; destination buffer has size 8, but size argument is 16}}
}

void call_ppoll(void) {
  struct pollfd fds[2];
  ppoll(fds, 2, (const struct timespec *)0, (const sigset_t *)0);
  ppoll(fds, 3, (const struct timespec *)0, (const sigset_t *)0); // expected-warning {{'ppoll' size argument is too large; destination buffer has size 16, but size argument is 24}}
  ppoll(fds, -1, (const struct timespec *)0, (const sigset_t *)0); // expected-warning-re {{'ppoll' size argument is too large; destination buffer has size 16, but size argument is {{34359738360|147573952589676412920}}}}
  ppoll64(fds, 2, (const struct timespec *)0, (const sigset64_t *)0);
  ppoll64(fds, 3, (const struct timespec *)0, (const sigset64_t *)0); // expected-warning {{'ppoll64' size argument is too large; destination buffer has size 16, but size argument is 24}}
  ppoll64(fds, -1, (const struct timespec *)0, (const sigset64_t *)0); // expected-warning-re {{'ppoll64' size argument is too large; destination buffer has size 16, but size argument is {{34359738360|147573952589676412920}}}}
}

void call_poll_runtime(nfds_t n) {
  struct pollfd fds[2];
  poll(fds, n, 0);
  ppoll(fds, n, (const struct timespec *)0, (const sigset_t *)0);
  ppoll64(fds, n, (const struct timespec *)0, (const sigset64_t *)0);
}

void call_gethostname_getdomainname(int runtime_n) {
  char buf[10];
  gethostname(buf, 0);
  gethostname(buf, 10);
  gethostname(buf, 11); // expected-warning {{'gethostname' size argument is too large; destination buffer has size 10, but size argument is 11}}
  gethostname((char *)0, 0);
  gethostname(buf, runtime_n);

  getdomainname(buf, 0);
  getdomainname(buf, 10);
  getdomainname(buf, 11); // expected-warning {{'getdomainname' size argument is too large; destination buffer has size 10, but size argument is 11}}
  getdomainname((char *)0, 0);
  getdomainname(buf, runtime_n);

#if defined(USE_BUILTINS)
  gethostname(buf, -1); // expected-warning {{'gethostname' size argument is negative}}
  getdomainname(buf, -1); // expected-warning {{'getdomainname' size argument is negative}}
#else
  gethostname(buf, -1); // expected-warning {{'gethostname' size argument is too large; destination buffer has size 10, but size argument is 18446744073709551615}}
  getdomainname(buf, -1); // expected-warning {{'getdomainname' size argument is too large; destination buffer has size 10, but size argument is 18446744073709551615}}
#endif

  struct {
    char first[10];
    char second[20];
  } s;
  gethostname(s.first, 35); // expected-warning {{'gethostname' size argument is too large; destination buffer has size 30, but size argument is 35}}
}

void call_getgroups(int runtime_n) {
  gid_t list[2];
  gid_t single;
  getgroups(0, (gid_t *)0);
  getgroups(0, list);
  getgroups(2, (gid_t *)0);
  getgroups(2, list);
  getgroups(1, &single);
  getgroups(runtime_n, list);
  getgroups(-1, list); // expected-warning {{'getgroups' size argument is negative}}
#if defined(USE_BUILTINS)
  getgroups(3, list); // expected-warning {{'getgroups' size argument is too large; destination buffer has size 4, but size argument is 6}}
  getgroups(0x40000001, list); // expected-warning {{'getgroups' size argument is too large; destination buffer has size 4, but size argument is 2147483650}}
  getgroups(2, &single); // expected-warning {{'getgroups' size argument is too large; destination buffer has size 2, but size argument is 4}}
#else
  getgroups(3, list); // expected-warning {{'getgroups' size argument is too large; destination buffer has size 8, but size argument is 12}}
  getgroups(0x40000001, list); // expected-warning {{'getgroups' size argument is too large; destination buffer has size 8, but size argument is 4294967300}}
  getgroups(2, &single); // expected-warning {{'getgroups' size argument is too large; destination buffer has size 4, but size argument is 8}}
#endif
}

#ifdef __cplusplus
template <class> struct S {
  void mf() const {
    __builtin_memset(const_cast<char *>(mv), 0, 0);
  }

  char mv[10];
};

template <int A, int B>
void call_memcpy_dep() {
  char bufferA[A];
  char bufferB[B];
  memcpy(bufferA, bufferB, 10);
}

void call_call_memcpy() {
  call_memcpy_dep<10, 9>(); // expected-note {{in instantiation of function template specialization 'call_memcpy_dep<10, 9>' requested here}}
                            // expected-warning@-5 {{'memcpy' reading 10 bytes from a region of size 9}}
  call_memcpy_dep<9, 10>(); // expected-note {{in instantiation of function template specialization 'call_memcpy_dep<9, 10>' requested here}}
                            // expected-warning@-7 {{'memcpy' will always overflow; destination buffer has size 9, but size argument is 10}}
}

namespace non_c_linkage {
void *memccpy(void *dst, const void *src, int c, size_t n);
void *memset_explicit(void *dst, int c, size_t n);
void explicit_bzero(void *dst, size_t n);
size_t fread_unlocked(void *ptr, size_t size, size_t nmemb, FILE *stream);
size_t fwrite_unlocked(const void *ptr, size_t size, size_t nmemb, FILE *stream);
char *fgets_unlocked(char *s, int size, FILE *stream);

void call_non_builtins(FILE *fp) {
  char src[20], dst[10];
  memccpy(dst, src, '\0', 20);
  memset_explicit(dst, 0, 20);
  explicit_bzero(dst, 20);
  non_c_linkage::fread_unlocked(dst, 2, 10, fp);
  non_c_linkage::fwrite_unlocked(dst, 2, 10, fp);
  non_c_linkage::fgets_unlocked(dst, 20, fp);
}
} // namespace non_c_linkage
#endif
