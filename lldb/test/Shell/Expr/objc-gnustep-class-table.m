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
@end

@interface Base : NSObject
@end
@implementation Base
@end

@interface Derived : Base
@end
@implementation Derived
@end

int main() { return 0; }

// No instance of Derived exists when the process stops, so nothing has read
// its class structure yet: the class table knows it only from the class
// symbol clang emits for it.
//
// RUN: %lldb -b -o "b main" -o "run" \
// RUN:          -o "language objc class-table dump Derived" -- %t \
// RUN:   | FileCheck %s
//
// CHECK: (lldb) language objc class-table dump Derived
// CHECK-NEXT: isa = 0x{{[0-9a-f]+}} name = Derived instance size = {{8|12}} num ivars = 0 superclass = Base
