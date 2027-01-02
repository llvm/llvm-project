#include "aliases.h"

int main() {
  AliasToStruct alias_to_struct = {1};
  AliasToTemplateInstance alias_to_instance = {2};
  AliasTemplate<char> alias_template_instance = {'c'};
  ns::AliasToUnnamedStruct alias_to_unnamed = {3};
  return alias_to_struct.value + alias_to_instance.value +
         alias_template_instance.value + alias_to_unnamed.a; // break here
}
