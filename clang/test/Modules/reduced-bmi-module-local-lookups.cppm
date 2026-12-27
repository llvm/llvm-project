// Check that generating a reduced BMI does not emit merged module-local lookup
// tables from imported modules (when >4 imported tables condense in
// MultiOnDiskHashTable). Changing an unreferenced module-local or TU-local
// declaration in an imported module must not change the importer's reduced BMI.
//
// RUN: rm -rf %t
// RUN: split-file %s %t
//
// RUN: %clang_cc1 -std=c++20 %t/a1.cppm -emit-reduced-module-interface -o %t/a1.pcm
// RUN: %clang_cc1 -std=c++20 %t/a1.v2.cppm -emit-reduced-module-interface -o %t/a1.v2.pcm
// RUN: %clang_cc1 -std=c++20 %t/a2.cppm -emit-reduced-module-interface -o %t/a2.pcm
// RUN: %clang_cc1 -std=c++20 %t/a3.cppm -emit-reduced-module-interface -o %t/a3.pcm
// RUN: %clang_cc1 -std=c++20 %t/a4.cppm -emit-reduced-module-interface -o %t/a4.pcm
// RUN: %clang_cc1 -std=c++20 %t/a5.cppm -emit-reduced-module-interface -o %t/a5.pcm
//
// RUN: %clang_cc1 -std=c++20 %t/b.cppm -emit-reduced-module-interface -o %t/b.pcm \
// RUN:   -fmodule-file=a1=%t/a1.pcm -fmodule-file=a2=%t/a2.pcm \
// RUN:   -fmodule-file=a3=%t/a3.pcm -fmodule-file=a4=%t/a4.pcm \
// RUN:   -fmodule-file=a5=%t/a5.pcm
// RUN: %clang_cc1 -std=c++20 %t/b.cppm -emit-reduced-module-interface -o %t/b.v2.pcm \
// RUN:   -fmodule-file=a1=%t/a1.v2.pcm -fmodule-file=a2=%t/a2.pcm \
// RUN:   -fmodule-file=a3=%t/a3.pcm -fmodule-file=a4=%t/a4.pcm \
// RUN:   -fmodule-file=a5=%t/a5.pcm
// RUN: diff %t/b.pcm %t/b.v2.pcm &> /dev/null
//
// Also verify full BMI generation with >4 module-local and TU-local lookup
// tables succeeds, compiles cleanly as the main file (MK_MainFile), and
// preserves module-local lookups in a consumer.
// RUN: %clang_cc1 -std=c++20 %t/a1.cppm -emit-module-interface -o %t/a1.full.pcm
// RUN: %clang_cc1 -std=c++20 %t/a2.cppm -emit-module-interface -o %t/a2.full.pcm
// RUN: %clang_cc1 -std=c++20 %t/a3.cppm -emit-module-interface -o %t/a3.full.pcm
// RUN: %clang_cc1 -std=c++20 %t/a4.cppm -emit-module-interface -o %t/a4.full.pcm
// RUN: %clang_cc1 -std=c++20 %t/a5.cppm -emit-module-interface -o %t/a5.full.pcm
// RUN: %clang_cc1 -std=c++20 %t/b.cppm -emit-module-interface -o %t/b.full.pcm \
// RUN:   -fmodule-file=a1=%t/a1.full.pcm -fmodule-file=a2=%t/a2.full.pcm \
// RUN:   -fmodule-file=a3=%t/a3.full.pcm -fmodule-file=a4=%t/a4.full.pcm \
// RUN:   -fmodule-file=a5=%t/a5.full.pcm
// RUN: %clang_cc1 -std=c++20 %t/b.full.pcm -emit-llvm-only \
// RUN:   -fmodule-file=a1=%t/a1.full.pcm -fmodule-file=a2=%t/a2.full.pcm \
// RUN:   -fmodule-file=a3=%t/a3.full.pcm -fmodule-file=a4=%t/a4.full.pcm \
// RUN:   -fmodule-file=a5=%t/a5.full.pcm
// RUN: %clang_cc1 -std=c++20 %t/a1_impl.cpp -fsyntax-only -verify \
// RUN:   -fmodule-file=a1=%t/a1.full.pcm -fmodule-file=a2=%t/a2.full.pcm \
// RUN:   -fmodule-file=a3=%t/a3.full.pcm -fmodule-file=a4=%t/a4.full.pcm \
// RUN:   -fmodule-file=a5=%t/a5.full.pcm -fmodule-file=b=%t/b.full.pcm

//--- a1.cppm
export module a1;
int secret1();
static int tu_local1() { return 1; }
export int pub1() { return 1; }

//--- a1.v2.cppm
export module a1;
int secret1_renamed();
static int tu_local1_renamed() { return 1; }
export int pub1() { return 1; }

//--- a2.cppm
export module a2;
int secret2();
static int tu_local2() { return 2; }
export int pub2() { return 2; }

//--- a3.cppm
export module a3;
int secret3();
static int tu_local3() { return 3; }
export int pub3() { return 3; }

//--- a4.cppm
export module a4;
int secret4();
static int tu_local4() { return 4; }
export int pub4() { return 4; }

//--- a5.cppm
export module a5;
int secret5();
static int tu_local5() { return 5; }
export int pub5() { return 5; }

//--- b.cppm
export module b;
import a1;
import a2;
import a3;
import a4;
import a5;
int helper_b();
static int tu_local_b() { return 0; }
export int ok() { return tu_local_b(); }

//--- a1_impl.cpp
// expected-no-diagnostics
module a1;
import b;
int use_secret1() { return secret1(); }
