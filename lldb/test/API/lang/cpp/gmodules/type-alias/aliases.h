#ifndef ALIASES_H
#define ALIASES_H

template <typename T> struct ClassTemplate {
  T value;
};

struct SimpleStruct {
  int value;
};

using AliasToStruct = SimpleStruct;
using AliasToTemplateInstance = ClassTemplate<int>;
template <typename T> using AliasTemplate = ClassTemplate<T>;

namespace ns {
using AliasToUnnamedStruct = struct {
  int a;
};
} // namespace ns

#endif
