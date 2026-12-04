#include "classes.h"

int ClassWithMethods::s_static_member = 1;

int ClassWithMethods::add(int amount) {
  m_value += amount;
  return m_value; // break in method
}

struct LocalStruct {
  StructWithPointer *outer;
};

int main() {
  ClassWithMethods object(5);
  ClassWithMethods &ref = object;
  int storage = 21;
  StructWithPointer outer = {reinterpret_cast<PointeeStruct *>(&storage)};
  LocalStruct local = {&outer};
  object.add(1);
  return ref.get() + local.outer->inner->q; // break here
}
