// RUN: %clang_cc1 -triple arm64-apple-ios -fptrauth-calls -fptrauth-intrinsics -fptrauth-objc-interface-sel -Wno-objc-root-class -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple arm64-apple-ios -fptrauth-calls -fptrauth-intrinsics -fptrauth-objc-interface-sel -Wno-objc-root-class -fsyntax-only -verify -DTYPEDEF_SEL %s

// expected-no-diagnostics

// Check which SEL ivars get the implicit __ptrauth qualifier. An explicit
// SEL typedef, e.g., the one in objc/objc.h, behaves like the implicit one.
// FIXME: Other typedefs of SEL are not looked through, so ivars declared
// with them are not signed. They should be signed.

#ifdef TYPEDEF_SEL
typedef struct objc_selector *SEL;
#endif

typedef SEL MySEL;
typedef volatile SEL VSEL;
typedef volatile MySEL VMySEL;

#define SIGNED __ptrauth(3, 1, 22466)

// __builtin_types_compatible_p ignores top-level qualifiers, including
// __ptrauth, so compare the types of the ivars' addresses.
#define HAS_TYPE(ivar, type)                                                   \
  __builtin_types_compatible_p(__typeof__(&(ivar)), type *)

@interface C {
  SEL a;
  const SEL b;
  VSEL c;
  MySEL d;
  VMySEL e;
}
@property SEL p1;
@property volatile SEL p2;
@property MySEL p3;
@property VSEL p4;
@end

@implementation C
- (void)test {
  _Static_assert(HAS_TYPE(a, SEL SIGNED), "");
  // The comparison is sensitive to the __ptrauth qualifier.
  _Static_assert(!HAS_TYPE(a, SEL), "");
  _Static_assert(HAS_TYPE(b, const SEL SIGNED), "");
  _Static_assert(HAS_TYPE(c, VSEL SIGNED), "");
  _Static_assert(HAS_TYPE(d, MySEL), ""); // FIXME: should be signed.
  _Static_assert(HAS_TYPE(e, VMySEL), ""); // FIXME: should be signed.

  _Static_assert(HAS_TYPE(_p1, SEL SIGNED), "");
  _Static_assert(HAS_TYPE(_p2, volatile SEL SIGNED), "");
  _Static_assert(HAS_TYPE(_p3, MySEL), ""); // FIXME: should be signed.
  _Static_assert(HAS_TYPE(_p4, VSEL), ""); // FIXME: should be signed.
}
@end
