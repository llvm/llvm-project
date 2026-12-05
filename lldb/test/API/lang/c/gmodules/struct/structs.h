#ifndef STRUCTS_H
#define STRUCTS_H

struct SimpleStruct {
  int x;
  int y;
};

struct StructWithStructMembers {
  struct SimpleStruct member_a;
  struct SimpleStruct member_b;
};

struct SelfReferentialStruct {
  int value;
  struct SelfReferentialStruct *next;
};

struct PointeeStruct {
  int q;
};

struct StructWithPointer {
  struct PointeeStruct *inner;
  int k;
};

#endif
