#ifndef B_H
#define B_H

struct FromOtherModule {
  int x;
};

enum EnumFromOtherModule { OtherModuleEnumA, OtherModuleEnumB };

typedef struct FromOtherModule TypedefFromOtherModule;

#endif
