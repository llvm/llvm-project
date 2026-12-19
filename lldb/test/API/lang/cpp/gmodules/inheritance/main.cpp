#include "inheritance.h"

struct Derived : Base {
  int derived_value;
};

int main() {
  Derived derived;
  derived.base_value = 1;
  derived.derived_value = 2;
  PolymorphicDerived polymorphic_derived;
  PolymorphicBase *polymorphic_base_ptr = &polymorphic_derived;
  Diamond diamond;
  return derived.base_value + polymorphic_base_ptr->virtual_func() +
         diamond.vbase_value; // break here
}
