#ifndef BITFIELDS_H
#define BITFIELDS_H

struct StructWithBitfields {
  unsigned a : 1;
  unsigned b : 3;
  int c : 4;
  unsigned long long wide : 40;
  char tail;
};

#endif
