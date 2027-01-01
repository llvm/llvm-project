// RUN: %clang_cc1 -E -P -H %s 2>&1 | FileCheck %s

// CHECK: multiple-inclusion-opt.h
// CHECK-NOT: multiple-inclusion-opt.h

#include "multiple-inclusion-opt.h"
#include "multiple-inclusion-opt.h"
#include "multiple-inclusion-opt.h"
#include "multiple-inclusion-opt.h"
#include "multiple-inclusion-opt.h"
