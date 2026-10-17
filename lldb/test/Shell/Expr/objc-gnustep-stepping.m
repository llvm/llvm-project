// REQUIRES: objc-gnustep
//
// RUN: %build %s --compiler=clang --objc-gnustep --output=%t

#import "objc/runtime.h"
// After runtime.h, which defines the types it uses.
#import "objc/hooks.h"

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

@interface Doubler : NSObject
- (int)twice:(int)value;
@end
@implementation Doubler
- (int)twice:(int)value {
  return value * 2;
}
@end

// A class without -twice:, whose sends go to a forwarding hook that hands out
// a different implementation on each lookup, as gnustep-base's does (it
// builds a new closure every time). The lookup LLDB makes to step in gets the
// first, and the send itself the second.
@interface Forwarded : NSObject
@end
@implementation Forwarded
@end
static int forwarded_first(id self, SEL _cmd, int value) { return value; }
static int forwarded_second(id self, SEL _cmd, int value) { return -value; }
static int lookups;
static IMP alternate(id receiver, SEL selector) {
  return lookups++ % 2 ? (IMP)forwarded_second : (IMP)forwarded_first;
}

//
// RUN: %lldb %inferior_abi -b -o "b objc-gnustep-stepping.m:66" -o "run" -o "step" \
// RUN:     -- %t | FileCheck %s --check-prefix=STEP_IN
//
// A message to nil dispatches nowhere, so the step must land back in the
// caller rather than in the runtime's dispatch assembly. The assertion is on
// the frame's source location because the function name alone looks
// plausible either way.
//
// RUN: %lldb %inferior_abi -b -o "b objc-gnustep-stepping.m:68" -o "run" -o "step" \
// RUN:     -o "frame info" -- %t | FileCheck %s --check-prefix=STEP_OVER_NIL
//
int main() {
  Doubler *doubler = [Doubler new];
  int value = [doubler twice:21]; // STEP_IN breaks here
  Doubler *nothing = (Doubler *)0;
  int none = [nothing twice:1]; // STEP_OVER_NIL breaks here
  Doubler *forwarded = (Doubler *)[Forwarded new];
  none += [forwarded twice:4]; // STEP_UNIMPLEMENTED breaks here
  __objc_msg_forward2 = alternate;
  none += [forwarded twice:3]; // STEP_FORWARDED breaks here
  // A receiver whose class has no dispatch table, so looking the method up
  // faults: in the lookup LLDB calls to step in, as in the send itself. The
  // other cases stop before they get here.
  static void *bad_class[32];
  static void *bad_object[] = {bad_class};
  Doubler *bad = (Doubler *)(void *)bad_object;
  none += [bad twice:2]; // STEP_BAD_RECEIVER breaks here
  return value + none;
}
//
// STEP_IN: (lldb) step
// STEP_IN: stop reason = step in
// STEP_IN: -[Doubler twice:]
//
// STEP_OVER_NIL: (lldb) step
// STEP_OVER_NIL: stop reason = step in
// STEP_OVER_NIL-NOT: -[Doubler twice:]
// STEP_OVER_NIL: (lldb) frame info
// STEP_OVER_NIL: frame #0: {{.*}}main at objc-gnustep-stepping.m:{{[0-9]+}}
//
// A selector the class doesn't implement resolves into the runtime's own
// forwarding, which has nothing to step into: the step ends back in the
// sender, as stepping over the send would.
//
// RUN: %lldb %inferior_abi -b -o "b objc-gnustep-stepping.m:70" -o "run" \
// RUN:     -o "step" -o "frame info" -- %t \
// RUN:     | FileCheck %s --check-prefix=STEP_UNIMPLEMENTED
//
// STEP_UNIMPLEMENTED: (lldb) step
// STEP_UNIMPLEMENTED: stop reason = step in
// STEP_UNIMPLEMENTED: (lldb) frame info
// STEP_UNIMPLEMENTED: frame #0: {{.*}}main at objc-gnustep-stepping.m:{{[0-9]+}}
//
// Stepping into a send that runs a different implementation from the one
// LLDB's own lookup found must still stop, rather than let the process run
// on. The dispatch runs that implementation itself, so the step ends back in
// the sender, as stepping over the send would.
//
// RUN: %lldb %inferior_abi -b -o "b objc-gnustep-stepping.m:72" -o "run" \
// RUN:     -o "step" -o "frame info" -- %t \
// RUN:     | FileCheck %s --check-prefix=STEP_FORWARDED
//
// STEP_FORWARDED: (lldb) step
// STEP_FORWARDED-NOT: exited
// STEP_FORWARDED: stop reason = step in
// STEP_FORWARDED: (lldb) frame info
// STEP_FORWARDED: frame #0: {{.*}}main at objc-gnustep-stepping.m:{{[0-9]+}}
//
// Stepping into a send whose method lookup faults must stop at the fault, as
// continuing would, rather than lose the process. The lookup LLDB calls to
// find the method faults first, and its signal must not be passed on when the
// step carries on.
//
// RUN: %lldb %inferior_abi -b -o "b objc-gnustep-stepping.m:79" -o "run" -o "step" \
// RUN:     -- %t | FileCheck %s --check-prefix=STEP_BAD_RECEIVER
//
// STEP_BAD_RECEIVER: (lldb) step
// STEP_BAD_RECEIVER-NOT: exited
// STEP_BAD_RECEIVER: stop reason = {{(signal SIGSEGV|Exception 0xc0000005)}}
