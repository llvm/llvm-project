// RUN: %clang_cc1 -triple arm64-apple-ios -fptrauth-calls -fptrauth-intrinsics -fptrauth-objc-interface-sel -Wno-objc-root-class -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple arm64-apple-ios -fptrauth-calls -fptrauth-intrinsics -fptrauth-objc-interface-sel -Wno-objc-root-class -fsyntax-only -verify -DTYPEDEF_SEL %s

// expected-no-diagnostics

// Check that SEL ivars spelled with a qualified name (::SEL) get the implicit
// __ptrauth qualifier, with or without an explicit SEL typedef, e.g., the one
// in objc/objc.h.

#ifdef TYPEDEF_SEL
typedef struct objc_selector *SEL;
#endif

#define SIGNED __ptrauth(3, 1, 22466)

// Compare the types of the ivars' addresses so that the __ptrauth qualifier
// on the ivar is not ignored.
#define HAS_TYPE(ivar, type) __is_same(decltype(&(ivar)), type *)

@interface C {
  SEL a;
  ::SEL b;
  const ::SEL c;
}
@property ::SEL p1;
@end

@implementation C
- (void)test {
  static_assert(HAS_TYPE(a, SEL SIGNED), "");
  // The comparison is sensitive to the __ptrauth qualifier.
  static_assert(!HAS_TYPE(a, SEL), "");
  static_assert(HAS_TYPE(b, SEL SIGNED), "");
  static_assert(HAS_TYPE(c, const SEL SIGNED), "");
  static_assert(HAS_TYPE(_p1, SEL SIGNED), "");
}
@end
