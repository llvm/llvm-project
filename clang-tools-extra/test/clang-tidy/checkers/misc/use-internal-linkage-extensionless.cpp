// RUN: split-file %s %t
// RUN: %check_clang_tidy -std=c++17 -check-suffix=DEFAULT %t/main.cpp \
// RUN:   misc-use-internal-linkage %t/default -- -header-filter=.*
// RUN: %check_clang_tidy -std=c++17 -check-suffix=CUSTOM %t/main.cpp \
// RUN:   misc-use-internal-linkage %t/custom -- -header-filter=.* \
// RUN:   -config="{HeaderFileExtensions: [hpp]}"

//--- sample
inline void demo() {}

//--- main.cpp
#include "sample"
// CHECK-MESSAGES-CUSTOM: sample:1:13: warning: function 'demo' can be made 'static' or moved into an anonymous namespace to enforce internal linkage
