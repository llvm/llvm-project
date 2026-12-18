// REQUIRES: objc-gnustep
//
// RUN: %build %s --compiler=clang --objc-gnustep --output=%t

// A string's character count is inferior data. Asking for its summary without
// a length limit, as the SB API allows, must not let the count size LLDB's
// buffers: a corrupt count here would ask for gigabytes, and for a wide
// string overflow StringPrinter's 32-bit size. Only libobjc2 is needed, as the
// formatter keys on the class name and reads gnustep-base's ivars by name.

#import "objc/runtime.h"

#ifdef __has_attribute
#if __has_attribute(objc_root_class)
__attribute__((objc_root_class))
#endif
#endif
@interface GSCString {
  Class isa;
@public
  union {
    unsigned short *u;
    unsigned char *c;
  } _contents;
  unsigned int _count;
  struct {
    unsigned int wide : 1;
    unsigned int owned : 1;
    unsigned int unused : 2;
    unsigned int hash : 28;
  } _flags;
}
@end
@implementation GSCString
@end

// Large enough that a capped read stays inside them.
static unsigned char narrow_text[4096] = "hello";
static unsigned short wide_text[4096] = {'h', 'i'};

int main() {
  Class cls = objc_getClass("GSCString");
  GSCString *narrow = class_createInstance(cls, 0);
  narrow->_contents.c = narrow_text;
  narrow->_count = 0xffffffffu;
  GSCString *wide = class_createInstance(cls, 0);
  wide->_contents.u = wide_text;
  wide->_count = 0xffffffffu;
  wide->_flags.wide = 1;
  return narrow == wide; // break here
}

// RUN: %lldb %inferior_abi -b -o "b objc-gnustep-string-huge-count.m:50" -o "run" \
// RUN:     -o "script opts = lldb.SBTypeSummaryOptions(); opts.SetCapping(lldb.eTypeSummaryUncapped)" \
// RUN:     -o "script s = lldb.SBStream(); lldb.frame.FindVariable('narrow').GetSummary(s, opts); print('narrow:', s.GetData()[:7])" \
// RUN:     -o "script s = lldb.SBStream(); lldb.frame.FindVariable('wide').GetSummary(s, opts); print('wide:', s.GetData()[:4])" \
// RUN:     -o "script print('still alive')" -- %t | FileCheck %s
//
// CHECK: narrow: @"hello
// CHECK: wide: @"hi
// CHECK: still alive
