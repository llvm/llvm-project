#ifndef ANON_H
#define ANON_H

struct StructWithAnonMembers {
  int kind;
  union {
    int i;
    float f;
  };
  struct {
    int x;
    int y;
  };
};

#endif
