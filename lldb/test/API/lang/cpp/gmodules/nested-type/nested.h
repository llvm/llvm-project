#ifndef NESTED_H
#define NESTED_H

struct StructWithNestedTypes {
  struct NestedStruct {
    int value;
  };
  enum NestedEnum { NestedEnumA, NestedEnumB };
  typedef int NestedTypedef;
  NestedStruct nested_struct;
  NestedEnum nested_enum;
  NestedTypedef nested_typedef;
};

#endif
