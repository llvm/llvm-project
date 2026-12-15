#ifndef ENUMS_H
#define ENUMS_H

enum SimpleEnum { SimpleA, SimpleB, SimpleC };

enum EnumWithNegativeValue { NegativeValue = -5, PositiveValue = 5 };

enum FlagEnum { FlagA = 1, FlagB = 2, FlagC = 4 };

enum __attribute__((packed)) PackedEnum { PackedA, PackedB };

struct StructWithEnums {
  enum SimpleEnum simple_enum;
  enum PackedEnum packed_enum;
};

#endif
