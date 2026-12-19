#ifndef DECLARATIONS_H
#define DECLARATIONS_H
#include "view.h"

void function(const View &V);

struct Class {
  void method(const View &V) const;
  static void inlineMethod(const View &V) {}
};

#endif
