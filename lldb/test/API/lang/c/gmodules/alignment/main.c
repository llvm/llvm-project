#include "alignment.h"

int main(void) {
  struct ContainsAlignedStruct container = {'a', {'b'}};
  struct PackedStruct packed = {'c', 5};
  return container.c + packed.i; // break here
}
