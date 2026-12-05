#include "nested.h"

int main() {
  StructWithNestedTypes with_nested = {
      {1}, StructWithNestedTypes::NestedEnumB, 3};
  StructWithNestedTypes::NestedStruct nested_struct = {4};
  StructWithNestedTypes::NestedEnum nested_enum =
      StructWithNestedTypes::NestedEnumA;
  StructWithNestedTypes::NestedTypedef nested_typedef = 5;
  return with_nested.nested_struct.value + nested_struct.value + nested_enum +
         nested_typedef; // break here
}
