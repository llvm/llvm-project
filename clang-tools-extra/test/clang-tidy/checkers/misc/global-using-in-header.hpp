// RUN: %check_clang_tidy %s misc-global-using-in-header %t

namespace foo {
class Bar;
}

using foo::Bar;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: using declarations in the global namespace in headers are prohibited [misc-global-using-in-header]

using namespace foo;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: using declarations in the global namespace in headers are prohibited [misc-global-using-in-header]

namespace ns {
using foo::Bar;
using namespace foo;
}

void f() {
  using foo::Bar;
  using namespace foo;
}

// Declarations from macros are ignored.
#define USING_BAR using foo::Bar
USING_BAR;
