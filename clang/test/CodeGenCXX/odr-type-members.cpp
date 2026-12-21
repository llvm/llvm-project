// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -DVARIANT -emit-llvm \
// RUN:   -fodr-type-check -o - | FileCheck %s --check-prefix=HASH
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm \
// RUN:   -fodr-type-check -o - | FileCheck %s --check-prefix=HASH
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -std=c++17 -emit-llvm \
// RUN:   -fodr-type-check -o - | grep '_ZTS24OdrStaticMemberReference' > %t.cxx17
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -std=c++20 -emit-llvm \
// RUN:   -fodr-type-check -o - | grep '_ZTS24OdrStaticMemberReference' > %t.cxx20
// RUN: diff %t.cxx17 %t.cxx20

struct OdrTypeMembers {
  int value;
#ifdef VARIANT
  static double static_value;
  void method() const { (void)value; }
  static void static_method() { (void)sizeof(double); }
#else
  static int static_value;
  void method() const { (void)sizeof(int); }
  static void static_method() { (void)sizeof(int); }
#endif
};

#ifdef VARIANT
double OdrTypeMembers::static_value = 0;
#else
int OdrTypeMembers::static_value = 0;

#if __cpp_constinit >= 201907L
#define ODR_STATIC_INIT constinit
#else
#define ODR_STATIC_INIT [[clang::require_constant_initialization]]
#endif

struct OdrStaticMemberReference {
  ODR_STATIC_INIT static int static_value;
  int *value = &static_value;
};

#undef ODR_STATIC_INIT
#endif

// Changing static data members and methods must not change the type hash.
// HASH-NOT: !{!"_ZN14OdrTypeMembers12static_valueE"
// HASH-NOT: !{!"_ZNK14OdrTypeMembers6methodEv"
// HASH: !{{[0-9]+}} = !{!"_ZTS14OdrTypeMembers", !"{{[^"]+}}", i32 {{[0-9]+}}, i32 -605673757, !""}
// HASH-NOT: !{!"_ZN14OdrTypeMembers12static_valueE"
// HASH-NOT: !{!"_ZNK14OdrTypeMembers6methodEv"
