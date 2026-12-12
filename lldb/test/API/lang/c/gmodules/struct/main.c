#include "structs.h"

struct LocalStruct {
  struct StructWithPointer *outer;
};

struct SimpleStruct g_struct = {1, 2};

int main(void) {
  struct StructWithStructMembers nested = {{3, 4}, {5, 6}};
  struct SimpleStruct array[2] = {{7, 8}, {9, 10}};
  const struct SimpleStruct const_struct = {11, 12};
  struct SelfReferentialStruct second = {2, 0};
  struct SelfReferentialStruct first = {1, &second};
  int storage = 42;
  struct StructWithPointer outer = {(struct PointeeStruct *)&storage, 7};
  struct LocalStruct local = {&outer};
  return nested.member_a.x + array[1].y + const_struct.x + first.next->value +
         local.outer->k; // break here
}
