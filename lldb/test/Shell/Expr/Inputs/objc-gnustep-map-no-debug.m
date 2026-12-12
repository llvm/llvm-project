#include <stdint.h>
#import "objc/runtime.h"

struct Node {
  struct Node *next;
  id key;
  id value;
};

struct Bucket {
  uintptr_t count;
  struct Node *first;
};

struct Table {
  void *zone;
  uintptr_t count;
  uintptr_t bucket_count;
  struct Bucket *buckets;
  struct Node *free_nodes;
  uintptr_t chunk_count;
  struct Node **chunks;
  uintptr_t increment;
};

__attribute__((objc_root_class))
@interface GSDictionary {
  Class isa;
@public
  struct Table map;
}
@end
@implementation GSDictionary
@end

id make_dictionary(void) {
  static struct Node node = {0, (id)(uintptr_t)0x1234, (id)(uintptr_t)0x5678};
  static struct Bucket bucket = {1, &node};
  GSDictionary *dict =
      class_createInstance(objc_getClass("GSDictionary"), 0);
  dict->map.count = 1;
  dict->map.bucket_count = 1;
  dict->map.buckets = &bucket;
  return dict;
}
