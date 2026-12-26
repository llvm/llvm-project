#include "namespaces.h"

int main() {
  SameNameStruct global_struct = {'g'};
  outer::SameNameStruct outer_struct = {1};
  outer::inner::SameNameStruct inner_struct = {2};
  outer::InInlineNamespace in_inline_namespace = {3};
  InAnonNamespace in_anon_namespace = {4};
  return global_struct.value + outer_struct.value + inner_struct.value +
         in_inline_namespace.member + in_anon_namespace.member; // break here
}
