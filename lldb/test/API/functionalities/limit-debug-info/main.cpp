#include "onetwo.h"

struct InheritsFromOne : One {
  int member = 47;
} inherits_from_one;

struct InheritsFromTwo : Two {
  int member = 47;
} inherits_from_two;

struct OneAsMember {
  member::One one;
  int member = 47;
} one_as_member;

struct TwoAsMember {
  member::Two two;
  int member = 47;
} two_as_member;

array::One array_of_one[3];
array::Two array_of_two[3];

result::One get_one() { return result::One(124); }
result::Two get_two() { return result::Two(224); }

// Note that there's also a function with the name func_shadow::One.
struct ShadowedOne : func_shadow::One {
  int member = 47;
} shadowed_one;

struct InheritsFromBox : tmpl::Box<int> {
  constexpr InheritsFromBox() : Box(342) {}
  int member = 47;
} inherits_from_box;

struct BoxAsMember {
  tmpl::Box<int> box{343};
  int member = 47;
} box_as_member;

using OneAlias = member::One;
using ConstOneAlias = const OneAlias;
using ChainAlias = ConstOneAlias;
struct TypedefMember {
  OneAlias one;
  ChainAlias chain;
  volatile OneAlias volatile_one;
  int member = 47;
} typedef_member;

member::One *one_ptr = &one_as_member.one;

struct ConstMember {
  const member::One one;
  int member = 47;
} const_member;

struct RefMember {
  RefMember(member::One &one) : one(one) {}
  member::One &one;
  int member = 47;
} ref_member(one_as_member.one);

int main() { return get_one().member; }
