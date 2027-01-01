// RUN: %check_clang_tidy %s misc-using-namespace-directive %t

namespace std {
inline namespace literals {
inline namespace chrono_literals {
}
inline namespace complex_literals {
}
inline namespace string_literals {
}
}
}

namespace spaaaace {
class core;
namespace nested {}
}

using namespace spaaaace;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]

using namespace spaaaace::nested;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]

using spaaaace::core; // no-warning

// The implicit using-directive of an unnamed namespace is ignored.
namespace {
int x;
}

void function() {
  using namespace spaaaace;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]

  using namespace std;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]

  using namespace std::chrono_literals; // no-warning
  using spaaaace::core;                 // no-warning
}

namespace outer {
namespace inner {
using namespace spaaaace;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]
}
}

using namespace std::chrono_literals;            // no-warning
using namespace std::complex_literals;           // no-warning
using namespace std::literals;                   // no-warning
using namespace std::literals::chrono_literals;  // no-warning
using namespace std::literals::complex_literals; // no-warning
using namespace std::literals::string_literals;  // no-warning
using namespace std::string_literals;            // no-warning

namespace literals {}

using namespace literals;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]

namespace foo {
inline namespace literals {
inline namespace bar_literals {}
}
}

using namespace foo::literals;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]

using namespace foo::bar_literals;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]

using namespace foo::literals::bar_literals;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]

namespace foo_literals {}

using namespace foo_literals;
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: do not use namespace using-directives; use using-declarations instead [misc-using-namespace-directive]
