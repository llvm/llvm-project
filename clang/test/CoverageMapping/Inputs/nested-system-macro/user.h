#include "system.h"
#define USER_NOP() do {} while (SYSTEM_FALSE)
#define USER_NOP_ALIAS() do {} while (SYSTEM_FALSE_ALIAS)
#define USER_ASSERT(expr) USER_NOP_ALIAS()
#define DECLARE_COMMON(c) \
  static inline c *c##_cast(void *p) { \
    USER_ASSERT(p); \
    return (c *)p; \
  }
#define DECLARE_CLASS(c) DECLARE_COMMON(c)

#define APPLY_BEFORE(a, b) APPLY(SYSTEM_MAX, a, b)
#define APPLY(f, a, b) f(a, b)
#define APPLY_AFTER(a, b) APPLY(SYSTEM_MAX, a, b)
#define USER_MAX(a, b) SYSTEM_MAX(a, b)
#define USER_ALIAS SYSTEM_MAX
#define PASTE(x, y) x##y
#define FORWARD(a, b) SYSTEM_APPLY(SYSTEM_MAX, a, b)
