// RUN: clang-tidy %s -checks='-*,performance-unnecessary-const-ref-param' \
// RUN:   -header-filter='.*' \
// RUN:   -config="{CheckOptions: {performance-unnecessary-const-ref-param.ValueTypes: '^::View$'}}" \
// RUN:   -- -I %S/Inputs/unnecessary-const-ref-param \
// RUN:   | FileCheck %s -implicit-check-not='{{warning|error}}:'

// The type is complete here, so that it is complete in every header below in
// this translation unit, and the include guard skips their own includes of it.
#include "view.h"

// A header that only declares the type cannot take it by value: another file
// may include the header without the definition.
#include "forward-declared.h"

// A header that includes the definition, directly or through another header,
// can.
#include "transitive.h"
// CHECK-DAG: direct.h:4:40: warning: the parameter 'V' of type 'View'
// CHECK-DAG: transitive.h:2:44: warning: the parameter 'V' of type 'View'

void positiveMainFile(const View &V) {}
// CHECK: :[[@LINE-1]]:35: warning: the parameter 'V' of type 'View'
