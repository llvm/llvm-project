// RUN: clang-tidy %s -checks='-*,misc-anonymous-namespace-in-header' -header-filter='.*' -- | FileCheck %s -implicit-check-not="{{warning|error}}:"
#include "Inputs/anonymous-namespace.h"
// CHECK: warning: do not use unnamed namespaces in header files [misc-anonymous-namespace-in-header]
