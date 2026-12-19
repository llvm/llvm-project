// RUN: rm -rf %t && split-file %s %t
// RUN: not %clang_cc1 -fsyntax-only -fapinotes %t/main.cpp -I %t/Inputs 2>&1 | FileCheck %s

// CHECK: error: invalid SwiftDefaultOwnership 'retain', expected 'retained' or 'unretained'

//--- Inputs/BadOwnership.h
struct BadOwnershipType {};

//--- Inputs/APINotes.apinotes
Name: BadOwnership
Tags:
- Name: BadOwnershipType
  SwiftImportAs: reference
  SwiftDefaultOwnership: retain

//--- main.cpp
#include "BadOwnership.h"
