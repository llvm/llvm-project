// RUN: %clang_cc1 -triple i686-w64-mingw32 -emit-llvm -o - %s | FileCheck %s

typedef unsigned int size_t;

char *strdup(const char *s) __attribute__((regparm(3), stdcall));
void *memcpy(void *dst, const void *src, size_t n) __attribute__((stdcall));

// CHECK-LABEL: define dso_local ptr @caller(
// CHECK: call x86_stdcallcc ptr @"\01_strdup@4"(ptr inreg noundef %{{.*}})
// CHECK: call x86_stdcallcc ptr @"\01_memcpy@12"(ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 4)
void *caller(void *dst, const char *s) {
  char *p = strdup(s);
  return memcpy(dst, p, 4);
}

// CHECK: define dso_local x86_stdcallcc ptr @"\01_strdup@4"(ptr inreg noundef %{{.*}})
char *strdup(const char *s) { return (char *)s; }

// CHECK: declare dso_local x86_stdcallcc ptr @"\01_memcpy@12"(ptr noundef, ptr noundef, i32 noundef)
