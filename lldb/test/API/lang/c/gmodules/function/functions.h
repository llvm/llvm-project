#ifndef FUNCTIONS_H
#define FUNCTIONS_H

struct SimpleStruct {
  int x;
  int y;
};

typedef int (*TakesStructFn)(struct SimpleStruct);

struct StructWithFuncPtrs {
  TakesStructFn takes_struct_ptr;
  struct SimpleStruct (*returns_struct_ptr)(int, int);
};

int takes_struct(struct SimpleStruct simple);
struct SimpleStruct returns_struct(int x, int y);

#endif
