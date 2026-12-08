#include "color.h"

int c_frame(enum Color a, enum Color b) {
  return (int)a + (int)b + (int)g_k1 + (int)g_k2; // Set a breakpoint in C here
}
