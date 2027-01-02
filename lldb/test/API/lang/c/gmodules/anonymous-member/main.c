#include "anon.h"

int main(void) {
  struct StructWithAnonMembers with_anon;
  with_anon.kind = 1;
  with_anon.i = 2;
  with_anon.x = 3;
  with_anon.y = 4;
  return with_anon.kind + with_anon.i + with_anon.x; // break here
}
