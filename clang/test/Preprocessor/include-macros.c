// RUN: %clang_cc1 -E -Dtest=FOO -imacros %S/pr2086.h %s | FileCheck %s

// CHECK: HERE: test

// This should not be expanded into FOO because pr2086.h undefs 'test'.
HERE: test
