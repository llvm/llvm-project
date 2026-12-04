#ifndef A_H
#define A_H

#include "b.h"

struct ReferencesOtherModule {
  struct FromOtherModule b;
  struct FromOtherModule *pb;
  enum EnumFromOtherModule e;
  TypedefFromOtherModule alias;
};

#endif
