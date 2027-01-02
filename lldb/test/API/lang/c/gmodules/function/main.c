#include "functions.h"

int takes_struct(struct SimpleStruct simple) { return simple.x + simple.y; }
struct SimpleStruct returns_struct(int x, int y) {
  struct SimpleStruct simple = {x, y};
  return simple;
}

int main(void) {
  struct SimpleStruct simple = returns_struct(1, 2);
  struct StructWithFuncPtrs func_ptrs = {takes_struct, returns_struct};
  return func_ptrs.takes_struct_ptr(simple) +
         func_ptrs.returns_struct_ptr(3, 4).y; // break here
}
