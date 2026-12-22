// Check that the CSKY float ABI is passed to cc1 with -mfloat-abi.

// RUN: %clang --target=csky-unknown-linux -### -c %s 2>&1 \
// RUN:   | FileCheck --check-prefix=SOFT %s
// RUN: %clang --target=csky-unknown-linux -msoft-float -### -c %s 2>&1 \
// RUN:   | FileCheck --check-prefix=SOFT %s
// RUN: %clang --target=csky-unknown-linux -mfloat-abi=soft -### -c %s 2>&1 \
// RUN:   | FileCheck --check-prefix=SOFT %s
// SOFT-NOT: "-target-feature" "+hard-float"
// SOFT: "-mfloat-abi" "soft"

// RUN: %clang --target=csky-unknown-linux -mfloat-abi=softfp -### -c %s 2>&1 \
// RUN:   | FileCheck --check-prefix=SOFTFP %s
// SOFTFP: "-target-feature" "+hard-float"
// SOFTFP: "-mfloat-abi" "soft"

// RUN: %clang --target=csky-unknown-linux -mfloat-abi=hard -### -c %s 2>&1 \
// RUN:   | FileCheck --check-prefix=HARD --implicit-check-not=hard-float-abi %s
// RUN: %clang --target=csky-unknown-linux -mhard-float -### -c %s 2>&1 \
// RUN:   | FileCheck --check-prefix=HARD --implicit-check-not=hard-float-abi %s
// HARD: "-target-feature" "+hard-float"
// HARD: "-mfloat-abi" "hard"
