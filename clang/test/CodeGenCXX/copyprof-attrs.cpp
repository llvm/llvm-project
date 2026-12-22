// REQUIRES: x86-registered-target
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -disable-llvm-passes -fcopyprof %s -o - | FileCheck %s --check-prefix=DEFAULT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -disable-llvm-passes -fcopyprof -fcopyprof-static-size-threshold=16 %s -o - | FileCheck %s --check-prefix=T16
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -disable-llvm-passes -fcopyprof -fcopyprof-static-size-threshold=8 %s -o - | FileCheck %s --check-prefix=T8

// Asserts that special member functions are annotated depending on whether the object size is above the static size threshold.

struct Small {
  long a;
  Small() : a(0) {}
  Small(const Small &other) : a(other.a) {}
  Small &operator=(const Small &other) {
    a = other.a;
    return *this;
  }
  ~Small() {}
};
static_assert(sizeof(Small) == 8);

struct Large {
  long a[2];
  Large() : a{0, 0} {}
  Large(const Large &other) {
    a[0] = other.a[0];
    a[1] = other.a[1];
  }
  Large &operator=(const Large &other) {
    a[0] = other.a[0];
    a[1] = other.a[1];
    return *this;
  }
  ~Large() {}
};
static_assert(sizeof(Large) == 16);

struct ExtraLarge {
  long a[3];
  ExtraLarge() : a{0, 0, 0} {}
  ExtraLarge(const ExtraLarge &other) {
    for (int i = 0; i < 3; ++i)
      a[i] = other.a[i];
  }
  ExtraLarge &operator=(const ExtraLarge &other) {
    for (int i = 0; i < 3; ++i)
      a[i] = other.a[i];
    return *this;
  }
  ~ExtraLarge() {}
};
static_assert(sizeof(ExtraLarge) == 24);

void test() {
  Small s1;
  Small s2(s1);
  s1 = s2;

  Large l1;
  Large l2(l1);
  l1 = l2;

  ExtraLarge xl1;
  ExtraLarge xl2(xl1);
  xl1 = xl2;
}

// Default threshold (24): only `ExtraLarge` is annotated.

// DEFAULT: define {{.*}} @_ZN5SmallC1Ev({{.*}}#[[UNANNOTATED:[0-9]+]]
// DEFAULT: define {{.*}} @_ZN5SmallC1ERKS_({{.*}}#[[UNANNOTATED]]
// DEFAULT: define {{.*}} @_ZN5SmallaSERKS_({{.*}}#[[UNANNOTATED]]
// DEFAULT: define {{.*}} @_ZN5LargeC1Ev({{.*}}#[[UNANNOTATED]]
// DEFAULT: define {{.*}} @_ZN5LargeC1ERKS_({{.*}}#[[UNANNOTATED]]
// DEFAULT: define {{.*}} @_ZN5LargeaSERKS_({{.*}}#[[UNANNOTATED]]
// DEFAULT: define {{.*}} @_ZN10ExtraLargeC1Ev({{.*}}#[[XL_CTOR:[0-9]+]]
// DEFAULT: define {{.*}} @_ZN10ExtraLargeC1ERKS_({{.*}}#[[XL_COPY_CTOR:[0-9]+]]
// DEFAULT: define {{.*}} @_ZN10ExtraLargeaSERKS_({{.*}}#[[XL_ASSIGN:[0-9]+]]
// DEFAULT: define {{.*}} @_ZN10ExtraLargeD1Ev({{.*}}#[[XL_DTOR:[0-9]+]]
// DEFAULT: define {{.*}} @_ZN5LargeD1Ev({{.*}}#[[UNANNOTATED]]
// DEFAULT: define {{.*}} @_ZN5SmallD1Ev({{.*}}#[[UNANNOTATED]]

// DEFAULT: attributes #[[UNANNOTATED]] =
// DEFAULT-NOT: "copyprof-
// DEFAULT: attributes #[[XL_CTOR]] = {{{.*}}"copyprof-ctor"="24"{{.*}}}
// DEFAULT: attributes #[[XL_COPY_CTOR]] = {{{.*}}"copyprof-copy-ctor"="24"{{.*}}}
// DEFAULT: attributes #[[XL_ASSIGN]] = {{{.*}}"copyprof-copy-assign-op"="24"{{.*}}}
// DEFAULT: attributes #[[XL_DTOR]] = {{{.*}}"copyprof-dtor"="24"{{.*}}}

// Threshold 16: `Small` must not be annotated but `Large` must be.

// T16: define {{.*}} @_ZN5SmallC1Ev({{.*}}#[[SMALL:[0-9]+]]
// T16: define {{.*}} @_ZN5SmallC1ERKS_({{.*}}#[[SMALL]]
// T16: define {{.*}} @_ZN5SmallaSERKS_({{.*}}#[[SMALL]]
// T16: define {{.*}} @_ZN5LargeC1Ev({{.*}}#[[LARGE_CTOR:[0-9]+]]
// T16: define {{.*}} @_ZN5LargeC1ERKS_({{.*}}#[[LARGE_COPY_CTOR:[0-9]+]]
// T16: define {{.*}} @_ZN5LargeaSERKS_({{.*}}#[[LARGE_ASSIGN:[0-9]+]]
// T16: define {{.*}} @_ZN5LargeD1Ev({{.*}}#[[LARGE_DTOR:[0-9]+]]
// T16: define {{.*}} @_ZN5SmallD1Ev({{.*}}#[[SMALL]]

// T16: attributes #[[SMALL]] =
// T16-NOT: "copyprof-
// T16: attributes #[[LARGE_CTOR]] = {{{.*}}"copyprof-ctor"="16"{{.*}}}
// T16: attributes #[[LARGE_COPY_CTOR]] = {{{.*}}"copyprof-copy-ctor"="16"{{.*}}}
// T16: attributes #[[LARGE_ASSIGN]] = {{{.*}}"copyprof-copy-assign-op"="16"{{.*}}}
// T16: attributes #[[LARGE_DTOR]] = {{{.*}}"copyprof-dtor"="16"{{.*}}}

// Threshold 8: both structs are annotated.

// T8: define {{.*}} @_ZN5SmallC1Ev({{.*}}#[[SMALL_CTOR:[0-9]+]]
// T8: define {{.*}} @_ZN5SmallC1ERKS_({{.*}}#[[SMALL_COPY_CTOR:[0-9]+]]
// T8: define {{.*}} @_ZN5SmallaSERKS_({{.*}}#[[SMALL_ASSIGN:[0-9]+]]
// T8: define {{.*}} @_ZN5LargeC1Ev({{.*}}#[[LARGE_CTOR8:[0-9]+]]
// T8: define {{.*}} @_ZN5LargeC1ERKS_({{.*}}#[[LARGE_COPY_CTOR8:[0-9]+]]
// T8: define {{.*}} @_ZN5LargeaSERKS_({{.*}}#[[LARGE_ASSIGN8:[0-9]+]]
// T8: define {{.*}} @_ZN5LargeD1Ev({{.*}}#[[LARGE_DTOR8:[0-9]+]]
// T8: define {{.*}} @_ZN5SmallD1Ev({{.*}}#[[SMALL_DTOR:[0-9]+]]

// T8: attributes #[[SMALL_CTOR]] = {{{.*}}"copyprof-ctor"="8"{{.*}}}
// T8: attributes #[[SMALL_COPY_CTOR]] = {{{.*}}"copyprof-copy-ctor"="8"{{.*}}}
// T8: attributes #[[SMALL_ASSIGN]] = {{{.*}}"copyprof-copy-assign-op"="8"{{.*}}}
// T8: attributes #[[LARGE_CTOR8]] = {{{.*}}"copyprof-ctor"="16"{{.*}}}
// T8: attributes #[[LARGE_COPY_CTOR8]] = {{{.*}}"copyprof-copy-ctor"="16"{{.*}}}
// T8: attributes #[[LARGE_ASSIGN8]] = {{{.*}}"copyprof-copy-assign-op"="16"{{.*}}}
// T8: attributes #[[LARGE_DTOR8]] = {{{.*}}"copyprof-dtor"="16"{{.*}}}
// T8: attributes #[[SMALL_DTOR]] = {{{.*}}"copyprof-dtor"="8"{{.*}}}
