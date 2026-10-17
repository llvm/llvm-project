// REQUIRES: objc-gnustep
//
// RUN: %build %s --compiler=clang --objc-gnustep --output=%t

// The dictionary formatter takes GSIMap's layout from the debug info, which
// belongs to the program being debugged. A bucket type far larger than
// gnustep-base's must be refused, not used to size the reads of the walk:
// this one asked for a terabyte per bucket. Only libobjc2 is needed, as the
// formatter keys on the class name.

#include <stdint.h>
#import "objc/runtime.h"

struct Node {
  struct Node *nextInBucket;
  void *key;
  void *value;
};
struct Bucket {
  uintptr_t nodeCount;
  struct Node *firstNode;
  char pad[1ULL << 40];
};
struct Table {
  void *zone;
  uintptr_t nodeCount;
  uintptr_t bucketCount;
  struct Bucket *buckets;
};

#ifdef __has_attribute
#if __has_attribute(objc_root_class)
__attribute__((objc_root_class))
#endif
#endif
@interface GSDictionary {
  Class isa;
@public
  struct Table map;
}
@end
@implementation GSDictionary
@end

int main() {
  static uintptr_t storage[4];
  GSDictionary *d = class_createInstance(objc_getClass("GSDictionary"), 0);
  d->map.nodeCount = 1;
  d->map.bucketCount = 1;
  d->map.buckets = (struct Bucket *)storage;
  return d == 0; // break here
}

// RUN: %lldb %inferior_abi -b -o "b objc-gnustep-corrupt-map.m:51" -o "run" \
// RUN:     -o "p d" -o "script print(lldb.frame.FindVariable('d').GetChildAtIndex(0).IsValid())" \
// RUN:     -o "script print('still alive')" -- %t | FileCheck %s
//
// CHECK: (lldb) p d
// CHECK: 1 key/value pair
// CHECK: False
// CHECK: still alive
