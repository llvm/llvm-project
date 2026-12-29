// RUN: %clang_cc1 -include %S/file_to_include.h -E -verify %s

// expected-warning@file_to_include.h:2 {{file successfully included}}

// PR3464

