#include "scoped_enums.h"

int main() {
  ScopedCharEnum char_enum = ScopedCharEnum::C;
  ns::ScopedLongLongEnum long_long_enum = ns::ScopedLongLongEnum::Min;
  StructWithScopedEnum with_nested_enum = {
      StructWithScopedEnum::NestedScopedEnum::On};
  StructWithScopedEnum::NestedScopedEnum nested_enum =
      StructWithScopedEnum::NestedScopedEnum::Off;
  return static_cast<int>(char_enum) +
         static_cast<int>(with_nested_enum.nested_enum) +
         static_cast<int>(nested_enum) +
         (long_long_enum == ns::ScopedLongLongEnum::Min); // break here
}
