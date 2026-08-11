// REQUIRES: objc-gnustep
// XFAIL: system-windows
//
// RUN: %build %s --compiler=clang --objc-gnustep --output=%t

#import "objc/runtime.h"

@protocol NSCoding
@end

#ifdef __has_attribute
#if __has_attribute(objc_root_class)
__attribute__((objc_root_class))
#endif
#endif
@interface NSObject <NSCoding> {
  id isa;
  int refcount;
}
@end
@implementation NSObject
+ (id)new {
  return class_createInstance(self, 0);
}
@end

@interface Foo : NSObject
@end
@implementation Foo
@end

@interface Bar : NSObject
@end
@implementation Bar
@end

static char key;

__attribute__((noinline)) static void look(id object) { (void)object; }

// Associating an object gives it a hidden subclass of its class, which
// libobjc2 frees with the object, so the same address can later hold another
// object's hidden class. The second stop stands that reuse up deterministically
// by pointing the hidden class at Bar, as a reused allocation would be.
//
// RUN: %lldb -b -o "b look" -o "run" -o "frame variable -d run-target object" \
// RUN:          -o "continue" -o "frame variable -d run-target object" \
// RUN:          -- %t | FileCheck %s
//
// CHECK: (lldb) frame variable -d run-target object
// CHECK-NEXT: (Foo *) object = 0x
// CHECK: (lldb) frame variable -d run-target object
// CHECK-NEXT: (Bar *) object = 0x
int main() {
  id object = [Foo new];
  objc_setAssociatedObject(object, &key, object, OBJC_ASSOCIATION_ASSIGN);
  look(object);

  // The leading fields of `struct objc_class` are its metaclass, its
  // superclass and its name.
  Class bar = objc_getClass("Bar");
  void **hidden = *(void ***)object;
  hidden[0] = *(void **)bar;
  hidden[1] = (void *)bar;
  hidden[2] = (void *)class_getName(bar);
  look(object);
  return 0;
}
