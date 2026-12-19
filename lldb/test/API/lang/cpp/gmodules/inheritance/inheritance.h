#ifndef INHERITANCE_H
#define INHERITANCE_H

struct Base {
  int base_value;
};

struct PolymorphicBase {
  virtual ~PolymorphicBase() = default;
  virtual int virtual_func() const { return 0; }
  int base_member = 1;
};

struct PolymorphicDerived : PolymorphicBase {
  int derived_member = 3;
  int virtual_func() const override { return derived_member * derived_member; }
};

struct VirtualBase {
  int vbase_value = 7;
};

struct Left : virtual VirtualBase {
  int left = 8;
};

struct Right : virtual VirtualBase {
  int right = 9;
};

struct Diamond : Left, Right {
  int diamond = 10;
};

#endif
