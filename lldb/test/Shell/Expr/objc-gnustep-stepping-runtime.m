// REQUIRES: objc-gnustep
//
// RUN: %build %s --compiler=clang --objc-gnustep --output=%t
//
// Compiled code calls the runtime's own functions: ARC, for one, calls
// objc_autoreleasePoolPush, objc_retain and objc_release on nearly every line.
// Stepping into such a call must step back out to the caller, as it does with
// Apple's libobjc, which has no debug information, rather than stop inside a
// libobjc2 that has some.
//
// RUN: %lldb %inferior_abi -b -o "breakpoint set -p \"break [h]ere\" -X main" \
// RUN:     -o "run" -o "step" -o "frame info" -- %t | FileCheck %s
//
// CHECK: (lldb) step
// CHECK: stop reason = step in
// CHECK: (lldb) frame info
// CHECK: frame #0: {{.*}}main at objc-gnustep-stepping-runtime.m:37

#import "objc/runtime.h"
// After runtime.h, which defines the types it uses.
#import "objc/objc-arc.h"

// Keep a nonempty Objective-C registration section on COFF. The calls
// below do not emit class or selector metadata on their own.
__attribute__((objc_root_class))
@interface SteppingFixture {
  Class isa;
}
@end
@implementation SteppingFixture
@end

int main() {
  // The calls ARC would make for an @autoreleasepool block; ARC itself can't
  // be enabled for one Shell test.
  void *pool = objc_autoreleasePoolPush(); // break here
  objc_autoreleasePoolPop(pool);
  return 0;
}
