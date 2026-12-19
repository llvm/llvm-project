#ifndef NAMESPACES_H
#define NAMESPACES_H

namespace outer {
struct SameNameStruct {
  int value;
};

namespace inner {
struct SameNameStruct {
  long value;
};
} // namespace inner

inline namespace v1 {
struct InInlineNamespace {
  int member;
};
} // namespace v1
} // namespace outer

namespace {
struct InAnonNamespace {
  int member;
};
} // namespace

struct SameNameStruct {
  char value;
};

#endif
