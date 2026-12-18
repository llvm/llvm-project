#include "enums.h"

int main(void) {
  enum SimpleEnum simple_enum = SimpleB;
  enum EnumWithNegativeValue negative_enum = NegativeValue;
  enum FlagEnum flag_enum = FlagA | FlagC;
  enum PackedEnum packed_enum = PackedB;
  struct StructWithEnums struct_with_enums = {SimpleC, PackedA};
  return simple_enum + negative_enum + flag_enum + packed_enum +
         struct_with_enums.simple_enum; // break here
}
