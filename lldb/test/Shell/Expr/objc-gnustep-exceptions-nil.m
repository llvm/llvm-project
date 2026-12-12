// REQUIRES: objc-gnustep
//
// RUN: %build %s --compiler=clang --objc-gnustep --output=%t

// What is thrown need not have a dynamic type: `@throw nil`, a class object
// or a corrupted pointer all reach objc_exception_throw. The recognizer must
// still describe the argument instead of handing `frame variable` an empty
// value.

#import "objc/runtime.h"

// Give the Objective-C registration section a payload. With only @throw nil,
// its COFF boundary symbols are in an empty section that lld-link discards.
__attribute__((objc_root_class))
@interface NilExceptionFixture {
  Class isa;
}
@end
@implementation NilExceptionFixture
@end

int main() {
  @try {
    @throw nil;
  } @catch (id caught) {
  }
  return 0;
}

// RUN: %lldb %inferior_abi -b -o "breakpoint set -E objc" -o "run" \
// RUN:     -o "frame variable" -o "thread exception" \
// RUN:     -o "script print('still alive')" -- %t | FileCheck %s
//
// CHECK: stop reason = hit Objective-C exception
// CHECK: (lldb) frame variable
// CHECK: exception = 0x0
// CHECK: (lldb) thread exception
// CHECK: still alive
