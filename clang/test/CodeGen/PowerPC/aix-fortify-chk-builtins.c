// AIX libc does not provide the fortified *_chk functions. Check that the
// __builtin___*_chk builtins are lowered to the plain library function with
// the trailing object-size argument dropped, and that other targets still call
// the *_chk function.

// RUN: %clang_cc1 -triple=powerpc-ibm-aix-xcoff -emit-llvm -o - %s | \
// RUN:   FileCheck --check-prefixes=AIX --implicit-check-not=_chk %s
// RUN: %clang_cc1 -triple=powerpc64-ibm-aix-xcoff -emit-llvm -o - %s | \
// RUN:   FileCheck --check-prefixes=AIX --implicit-check-not=_chk %s
// RUN: %clang_cc1 -triple=powerpc64le-unknown-linux-gnu -emit-llvm -o - %s | \
// RUN:   FileCheck --check-prefixes=OTHER %s

typedef __SIZE_TYPE__ size_t;

// String builtins.

// AIX-LABEL: @test_strcpy(
// AIX:         call ptr @strcpy(ptr {{.*}}, ptr {{.*}})
// OTHER-LABEL: @test_strcpy(
// OTHER:       call ptr @__strcpy_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
char *test_strcpy(char *d, const char *s, size_t sz) {
  return __builtin___strcpy_chk(d, s, sz);
}

// AIX-LABEL: @test_stpcpy(
// AIX:         call ptr @stpcpy(ptr {{.*}}, ptr {{.*}})
// OTHER-LABEL: @test_stpcpy(
// OTHER:       call ptr @__stpcpy_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
char *test_stpcpy(char *d, const char *s, size_t sz) {
  return __builtin___stpcpy_chk(d, s, sz);
}

// AIX-LABEL: @test_strcat(
// AIX:         call ptr @strcat(ptr {{.*}}, ptr {{.*}})
// OTHER-LABEL: @test_strcat(
// OTHER:       call ptr @__strcat_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
char *test_strcat(char *d, const char *s, size_t sz) {
  return __builtin___strcat_chk(d, s, sz);
}

// AIX-LABEL: @test_strncpy(
// AIX:         call ptr @strncpy(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
// OTHER-LABEL: @test_strncpy(
// OTHER:       call ptr @__strncpy_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}}, {{i32|i64}} {{.*}})
char *test_strncpy(char *d, const char *s, size_t n, size_t sz) {
  return __builtin___strncpy_chk(d, s, n, sz);
}

// AIX-LABEL: @test_stpncpy(
// AIX:         call ptr @stpncpy(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
// OTHER-LABEL: @test_stpncpy(
// OTHER:       call ptr @__stpncpy_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}}, {{i32|i64}} {{.*}})
char *test_stpncpy(char *d, const char *s, size_t n, size_t sz) {
  return __builtin___stpncpy_chk(d, s, n, sz);
}

// AIX-LABEL: @test_strncat(
// AIX:         call ptr @strncat(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
// OTHER-LABEL: @test_strncat(
// OTHER:       call ptr @__strncat_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}}, {{i32|i64}} {{.*}})
char *test_strncat(char *d, const char *s, size_t n, size_t sz) {
  return __builtin___strncat_chk(d, s, n, sz);
}

// AIX-LABEL: @test_strlcpy(
// AIX:         call {{i32|i64}} @strlcpy(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
// OTHER-LABEL: @test_strlcpy(
// OTHER:       call {{i32|i64}} @__strlcpy_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}}, {{i32|i64}} {{.*}})
size_t test_strlcpy(char *d, const char *s, size_t n, size_t sz) {
  return __builtin___strlcpy_chk(d, s, n, sz);
}

// AIX-LABEL: @test_strlcat(
// AIX:         call {{i32|i64}} @strlcat(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
// OTHER-LABEL: @test_strlcat(
// OTHER:       call {{i32|i64}} @__strlcat_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}}, {{i32|i64}} {{.*}})
size_t test_strlcat(char *d, const char *s, size_t n, size_t sz) {
  return __builtin___strlcat_chk(d, s, n, sz);
}

// Memory builtins with non-constant sizes (cannot be folded to an intrinsic).

// AIX-LABEL: @test_memcpy(
// AIX:         call ptr @memcpy(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
// OTHER-LABEL: @test_memcpy(
// OTHER:       call ptr @__memcpy_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}}, {{i32|i64}} {{.*}})
void *test_memcpy(void *d, const void *s, size_t n, size_t sz) {
  return __builtin___memcpy_chk(d, s, n, sz);
}

// AIX-LABEL: @test_memmove(
// AIX:         call ptr @memmove(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}})
// OTHER-LABEL: @test_memmove(
// OTHER:       call ptr @__memmove_chk(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}}, {{i32|i64}} {{.*}})
void *test_memmove(void *d, const void *s, size_t n, size_t sz) {
  return __builtin___memmove_chk(d, s, n, sz);
}

// AIX-LABEL: @test_memset(
// AIX:         call ptr @memset(ptr {{.*}}, i32 {{.*}}, {{i32|i64}} {{.*}})
// OTHER-LABEL: @test_memset(
// OTHER:       call ptr @__memset_chk(ptr {{.*}}, i32 {{.*}}, {{i32|i64}} {{.*}}, {{i32|i64}} {{.*}})
void *test_memset(void *d, int c, size_t n, size_t sz) {
  return __builtin___memset_chk(d, c, n, sz);
}

// AIX-LABEL: @test_memccpy(
// AIX:         call ptr @memccpy(ptr {{.*}}, ptr {{.*}}, i32 {{.*}}, {{i32|i64}} {{.*}})
// OTHER-LABEL: @test_memccpy(
// OTHER:       call ptr @__memccpy_chk(ptr {{.*}}, ptr {{.*}}, i32 {{.*}}, {{i32|i64}} {{.*}}, {{i32|i64}} {{.*}})
void *test_memccpy(void *d, const void *s, int c, size_t n, size_t sz) {
  return __builtin___memccpy_chk(d, s, c, n, sz);
}

// Constant sizes that are known to fit are still folded to the intrinsics on
// every target, so the AIX redirect must not change them.

// AIX-LABEL: @test_memcpy_fold(
// AIX:         call void @llvm.memcpy.p0.p0.{{i32|i64}}(
// AIX-NOT:     @memcpy
// OTHER-LABEL: @test_memcpy_fold(
// OTHER:       call void @llvm.memcpy.p0.p0.i64(
void test_memcpy_fold(char *d, char *s) {
  __builtin___memcpy_chk(d, s, 128, 128);
}

// AIX-LABEL: @test_memset_fold(
// AIX:         call void @llvm.memset.p0.{{i32|i64}}(
// AIX-NOT:     @memset
// OTHER-LABEL: @test_memset_fold(
// OTHER:       call void @llvm.memset.p0.i64(
void test_memset_fold(char *d) {
  __builtin___memset_chk(d, 42, 128, 128);
}

// A constant size that does not fit is not folded; AIX falls back to the
// plain function, other targets keep the checking call.

// AIX-LABEL: @test_memcpy_overflow(
// AIX:         call ptr @memcpy(ptr {{.*}}, ptr {{.*}}, {{i32|i64}} {{.*}}128)
// OTHER-LABEL: @test_memcpy_overflow(
// OTHER:       call ptr @__memcpy_chk(ptr {{.*}}, ptr {{.*}}, i64 {{.*}}128, i64 {{.*}}16)
void test_memcpy_overflow(char *d, char *s) {
  __builtin___memcpy_chk(d, s, 128, 16);
}
