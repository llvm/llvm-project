// REQUIRES: host-supports-jit
//
// '#pragma clang repl optimize' runs the driver again on the arguments of the
// session. Check that the driver prints its output once, and that the pragma
// works under -fdriver-only and with more than one job.
//
// RUN: cat %s | clang-repl -Xcc -v 2>&1 | FileCheck %s
// RUN: cat %s | clang-repl -Xcc -### 2>&1 | FileCheck %s
// RUN: cat %s | clang-repl -Xcc -fdriver-only 2>&1 | \
// RUN:   FileCheck %s --check-prefix=NO-ERROR --allow-empty
// RUN: cat %s | clang-repl -Xcc -save-temps 2>&1 | \
// RUN:   FileCheck %s --check-prefix=NO-ERROR --allow-empty

#pragma clang repl optimize(O2)

// CHECK:     Thread model:
// CHECK-NOT: Thread model:

// NO-ERROR-NOT: error:
