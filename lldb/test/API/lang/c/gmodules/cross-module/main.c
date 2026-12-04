#include "a.h"

int main(void) {
  struct FromOtherModule other = {9};
  struct ReferencesOtherModule a = {{1}, &other, OtherModuleEnumB, {2}};
  return a.b.x + a.pb->x + a.e + a.alias.x; // break here
}
