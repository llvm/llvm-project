// With -fcache-directory-listings, headers are found where they are found
// without it, and a file that is nowhere is still not found.

// RUN: rm -rf %t && split-file %s %t
// RUN: %clang_cc1 -E -P -I %t/a -I %t/b -I %t/c %t/main.c \
// RUN:   | FileCheck %s
// RUN: %clang_cc1 -E -P -fcache-directory-listings -I %t/a -I %t/b -I %t/c \
// RUN:   %t/main.c -print-stats 2> %t/stats.txt | FileCheck %s
// RUN: FileCheck --check-prefix=STATS %s < %t/stats.txt

// Headers reached through the search directory "." and through "..", and
// lookups below directories that do not exist.
// RUN: cd %t && %clang_cc1 -E -P -fcache-directory-listings -I . -I a \
// RUN:   %t/dot.c -print-stats 2> %t/stats-dot.txt \
// RUN:   | FileCheck --check-prefix=DOT %s
// RUN: FileCheck --check-prefix=DOT-STATS %s < %t/stats-dot.txt

// The same with a working directory that is not the one of the process.
// RUN: %clang_cc1 -E -P -fcache-directory-listings -working-directory %t \
// RUN:   -I . -I a dot.c | FileCheck --check-prefix=DOT %s

// Without the option, and with its negative spelling after it, nothing is
// listed.
// RUN: %clang_cc1 -E -P -fcache-directory-listings \
// RUN:   -fno-cache-directory-listings -I %t/a -I %t/b -I %t/c %t/main.c \
// RUN:   -print-stats 2> %t/stats-off.txt | FileCheck %s
// RUN: FileCheck --check-prefix=OFF-STATS %s < %t/stats-off.txt
// OFF-STATS-NOT: Directory Listing Cache Stats

// The driver takes both spellings, and the last one wins.
// RUN: %clang -### -c %t/main.c -fno-cache-directory-listings \
// RUN:   -fcache-directory-listings 2>&1 | FileCheck --check-prefix=ON %s
// RUN: %clang -### -c %t/main.c -fcache-directory-listings \
// RUN:   -fno-cache-directory-listings 2>&1 | FileCheck --check-prefix=OFF %s
// ON: "-fcache-directory-listings"
// OFF-NOT: "-fcache-directory-listings"

// DOT: int from_b;
// DOT: int from_c_up;
// DOT: int no_missing;
// DOT-STATS: Directory Listing Cache Stats
// DOT-STATS: {{[1-9][0-9]*}} directories known not to exist

// CHECK: int from_a;
// CHECK: int from_b;
// CHECK: int from_b_sub;
// CHECK: int from_c_beside;
// CHECK: int from_c_up;
// CHECK-NOT: wrong
// CHECK: int no_missing;

// The three directories, b/sub, c/sub/.. and the directory of main.c are
// listed.
// STATS: Directory Listing Cache Stats
// STATS-NEXT: {{[4-9]}} directories listed
// STATS-NEXT: {{[1-9][0-9]*}} lookups answered from a listing

//--- a/first.h
int from_a;
//--- b/second.h
int from_b;
//--- b/sub/third.h
int from_b_sub;
//--- c/second.h
int wrong;
//--- c/fourth.h
#include "beside.h"
#include "sub/../up.h"
//--- c/beside.h
int from_c_beside;
//--- c/up.h
int from_c_up;
//--- c/sub/unused.h
int wrong;
//--- dot.c
#include <b/second.h>
#include <b/../c/up.h>
#if __has_include(<nodir/sub/missing.h>) || __has_include(<b/nodir/missing.h>)
#error found a file that does not exist
#endif
int no_missing;
//--- main.c
#include "first.h"
#include "second.h"
#include <sub/third.h>
#include <fourth.h>
#if __has_include("missing.h") || __has_include(<sub/missing.h>)
#error found a file that does not exist
#endif
int no_missing;
