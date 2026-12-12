#ifndef TEMPLATES_H
#define TEMPLATES_H

template <typename T> struct ClassTemplate {
  T value;
  T get() const { return value; }
};

template <> struct ClassTemplate<bool> {
  int specialized_member;
};

template <typename T, int N> struct TemplateWithNonTypeParam {
  T elements[N];
};

struct UsesTemplates {
  ClassTemplate<long> long_instance;
  TemplateWithNonTypeParam<short, 2> short_instance;
};

#endif
