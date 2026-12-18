// ARECORDS: "-gcodeview-alias-records"
// NO_ARECORDS-NOT: "-gcodeview-alias-records"

// default
// RUN: %clang_cl -target x86_64-windows /Z7 -### -- %s 2>&1 | FileCheck -check-prefix=NO_ARECORDS %s

// enabled
// RUN: %clang_cl -target x86_64-windows /Z7 -gcodeview-alias-records -### -- %s 2>&1 | FileCheck -check-prefix=ARECORDS %s
// RUN: %clang_cl -target x86_64-windows /Z7 /d1typeAliasDebugRecords -### -- %s 2>&1 | FileCheck -check-prefix=ARECORDS %s

// disabled
// RUN: %clang_cl -target x86_64-windows /Z7 -gcodeview-alias-records -gno-codeview-alias-records -### -- %s 2>&1 | FileCheck -check-prefix=NO_ARECORDS %s
// RUN: %clang_cl -target x86_64-windows /Z7 /d1typeAliasDebugRecords /d1typeAliasDebugRecords- -### -- %s 2>&1 | FileCheck -check-prefix=NO_ARECORDS %s
// RUN: %clang_cl -target x86_64-windows /Z7 /d1typeAliasDebugRecords -gno-codeview-alias-records -### -- %s 2>&1 | FileCheck -check-prefix=NO_ARECORDS %s

// enabled, no /Z7
// RUN: %clang_cl -target x86_64-windows -gcodeview-alias-records -### -- %s 2>&1 | FileCheck -check-prefix=NO_ARECORDS %s

// GCC-style driver
// RUN: %clang -target x86_64-windows -g -gcodeview -gcodeview-alias-records -### -- %s 2>&1 | FileCheck -check-prefix=ARECORDS %s
// RUN: %clang -target x86_64-windows -g -gcodeview -gcodeview-alias-records -gno-codeview-alias-records -### -- %s 2>&1 | FileCheck -check-prefix=NO_ARECORDS %s
