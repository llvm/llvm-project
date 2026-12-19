#include "opaque.h"

struct DefinedInMain {
  int secret;
};

static struct DefinedInMain g_defined = {5};

struct NeverDefined *get_never_defined(void) { return 0; }
struct DefinedInMain *get_defined_in_main(void) { return &g_defined; }

int main(void) {
  struct NeverDefined *never_defined = get_never_defined();
  struct DefinedInMain *defined_in_main = get_defined_in_main();
  return (never_defined != 0) + defined_in_main->secret; // break here
}
