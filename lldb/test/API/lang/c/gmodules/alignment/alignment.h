#ifndef ALIGNMENT_H
#define ALIGNMENT_H

struct __attribute__((aligned(16))) AlignedStruct {
  char c;
};

struct ContainsAlignedStruct {
  char c;
  struct AlignedStruct aligned;
};

struct __attribute__((packed)) PackedStruct {
  char c;
  int i;
};

#endif
