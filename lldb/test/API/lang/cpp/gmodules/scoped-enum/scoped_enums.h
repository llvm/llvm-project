#ifndef SCOPED_ENUMS_H
#define SCOPED_ENUMS_H

enum class ScopedCharEnum : unsigned char { A, B, C };

namespace ns {
enum class ScopedLongLongEnum : long long {
  Min = -9000000000LL,
  Max = 9000000000LL
};
}

struct StructWithScopedEnum {
  enum class NestedScopedEnum { Off, On };
  NestedScopedEnum nested_enum;
};

#endif
