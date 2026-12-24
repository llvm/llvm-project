include "llvm/Option/LibraryOptions.td"

// RUN: llvm-tblgen -gen-opt-parser-defs -I %p/../../include %s 2>&1 | FileCheck %s

// Check that an empty switch is not emitted when there are no options with
// ValuesCode. Empty switches raise warnings in some compilers

// CHECK:#ifdef OPTTABLE_VALUES_CODE
// CHECK: getOptionValuesCode
// CHECK-NOT: switch
// CHECK:#endif
