#ifndef OPAQUE_H
#define OPAQUE_H

struct NeverDefined;
struct DefinedInMain;

struct NeverDefined *get_never_defined(void);
struct DefinedInMain *get_defined_in_main(void);

#endif
