#include "templates.h"

int main() {
  ClassTemplate<int> int_instance = {1};
  ClassTemplate<bool> bool_specialization = {2};
  UsesTemplates uses_templates = {{3}, {{4, 5}}};
  TemplateWithNonTypeParam<char, 3> char_instance = {{'a', 'b', 'c'}};
  return int_instance.get() + bool_specialization.specialized_member +
         uses_templates.long_instance.value +
         char_instance.elements[0]; // break here
}
