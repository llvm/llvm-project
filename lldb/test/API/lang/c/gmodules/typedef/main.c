#include "typedefs.h"

typedef TypedefToStruct LocalTypedef;

static int add(int a, int b) { return a + b; }

int main(void) {
  TypedefToStruct to_struct = {1, 2};
  TypedefToTypedef to_typedef = {3, 4};
  TypedefToPointer to_pointer = &to_struct;
  TypedefToInt to_int = 5;
  UnnamedStruct unnamed_struct = {6, 1.5f};
  UnnamedUnion unnamed_union;
  unnamed_union.i = 7;
  UnnamedEnum unnamed_enum = UnnamedEnumB;
  FuncPtrTypedef func_ptr = add;
  LocalTypedef local = {8, 9};
  return to_struct.x + to_typedef.y + to_pointer->x + to_int +
         unnamed_struct.a + unnamed_union.i + unnamed_enum + func_ptr(1, 2) +
         local.x; // break here
}
