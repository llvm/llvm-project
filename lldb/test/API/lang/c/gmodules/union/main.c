#include "unions.h"

int main(void) {
  union SimpleUnion simple_union;
  simple_union.i = 0x01020304;
  struct StructWithUnion struct_with_union = {1, {.f = 2.5f}};
  union UnionWithStruct union_with_struct;
  union_with_struct.parts.lo = 1;
  union_with_struct.parts.hi = 2;
  return simple_union.i + struct_with_union.tag +
         union_with_struct.whole; // break here
}
