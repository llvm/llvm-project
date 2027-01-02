// RUN: %clang_cc1 -E -verify %s

// expected-warning@file_to_include.h:2 3 {{file successfully included}}

// XX expands to nothing.
#define XX

// expand macros to get to file to include
#define FILE "file_to_include.h"
#include XX FILE

#include FILE

// normal include
#include "file_to_include.h"

