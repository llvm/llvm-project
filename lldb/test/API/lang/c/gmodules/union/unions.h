#ifndef UNIONS_H
#define UNIONS_H

union SimpleUnion {
  int i;
  float f;
  unsigned char bytes[4];
};

struct StructWithUnion {
  int tag;
  union SimpleUnion value;
};

union UnionWithStruct {
  struct {
    short lo;
    short hi;
  } parts;
  int whole;
};

#endif
