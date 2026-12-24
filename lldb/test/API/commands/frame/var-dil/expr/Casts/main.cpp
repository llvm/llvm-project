// Type Casting, main.cpp

#include <limits>
#include <cstddef>
#include <cstdint>

namespace ns {

typedef int myint;

class Foo {};

namespace inner {

using mydouble = double;

class Foo {};

} // namespace inner

} // namespace ns

// Global variable
bool myGlobalName = true;

enum UnscopedEnum { kZero, kOne, kTwo };
enum UnscopedEnumInt8 : int8_t { kMinusOne8 = -1, kZero8, kOne8 };

struct BaseA {
  int a = 1;
};
struct BaseB {
  int b = 2;
};
struct Derived : BaseA, BaseB {
  int d = 3;
};
struct MoreDerived : Derived {
  int e = 4;
};
struct VirtualBase {
  int vb = 5;
};
struct VirtualDerived : virtual VirtualBase {
  int vd = 6;
};
struct Left : BaseB {};
struct Right : BaseB {};
struct Diamond : Left, Right {};
struct Holder {
  BaseB b_member;
  Derived d_member;
};
using BaseBMP = BaseB Holder::*;
using DerivedMP = Derived Holder::*;

int main(int argc, char **argv) {
  int a = 1;
  int *ap = &a;
  void *vp = &a;
  int arr[2] = {1, 2};

  int na = -1;
  float f = 1.1;

  typedef int myint;
  std::nullptr_t std_nullptr_t = nullptr;
  bool found_it = false;
  if (std_nullptr_t) {
    found_it = true;
  } else {
    found_it = (bool)0;
  }

  myint myint_ = 1;
  ns::myint ns_myint_ = 2;
  ns::Foo ns_foo_;
  ns::Foo *ns_foo_ptr_ = &ns_foo_;

  ns::inner::mydouble ns_inner_mydouble_ = 1.2;
  ns::inner::Foo ns_inner_foo_;
  ns::inner::Foo *ns_inner_foo_ptr_ = &ns_inner_foo_;

  float finf = std::numeric_limits<float>::infinity();
  float fnan = std::numeric_limits<float>::quiet_NaN();
  float fsnan = std::numeric_limits<float>::signaling_NaN();
  float fmax = std::numeric_limits<float>::max();
  float fdenorm = std::numeric_limits<float>::denorm_min();

  struct InnerFoo {
    int a;
    int b;
  };

  InnerFoo ifoo;
  (void)ifoo;

  int arr_1d[] = {1, 2, 3, 4};
  int arr_2d[2][3] = {{1, 2, 3}, {4, 5, 6}};

  struct myName {
    int x;
    int y;
  };

  struct myName myStruct = {98, 99};
  int myName = 37;

  struct myGlobalName {
    int m;
    bool bval;
  };

  struct myGlobalName secondStruct = {42, false};

  auto enum_one = UnscopedEnum::kOne;
  auto enum_one8 = UnscopedEnumInt8::kOne8;

  Derived derived;
  Derived *derived_ptr = &derived;
  BaseB *base_b_ptr = &derived;
  Derived *derived_null = nullptr;
  BaseB *base_b_null = nullptr;
  Derived derived_arr[2];
  MoreDerived more_derived;
  MoreDerived *more_derived_ptr = &more_derived;
  VirtualDerived virtual_derived;
  VirtualDerived *virtual_derived_ptr = &virtual_derived;
  VirtualBase *virtual_base_ptr = &virtual_derived;
  Diamond diamond;
  Diamond *diamond_ptr = &diamond;
  DerivedMP derived_mp = &Holder::d_member;
  BaseBMP base_mp = (BaseBMP)derived_mp;

  return 0; // Set a breakpoint here
}
