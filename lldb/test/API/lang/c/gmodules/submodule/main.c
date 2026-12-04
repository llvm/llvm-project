#include "right.h"

int main(void) {
  struct ReferencesLeftSubmodule right = {{1}, 2};
  struct FromLeftSubmodule left = {3};
  return right.left.l + right.r + left.l; // break here
}
