#ifndef TYPEDEFS_H
#define TYPEDEFS_H

struct SimpleStruct {
  int x;
  int y;
};

typedef struct SimpleStruct TypedefToStruct;
typedef TypedefToStruct TypedefToTypedef;
typedef struct SimpleStruct *TypedefToPointer;
typedef int TypedefToInt;

typedef struct {
  int a;
  float b;
} UnnamedStruct;

typedef union {
  int i;
  char c;
} UnnamedUnion;

typedef enum { UnnamedEnumA, UnnamedEnumB } UnnamedEnum;

typedef int (*FuncPtrTypedef)(int, int);

#endif
