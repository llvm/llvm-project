// RUN: %clang --target=hexagon -### -maudio %s 2>&1 \
// RUN:    | FileCheck %s -check-prefix CHECK-AUDIO

// RUN: %clang --target=hexagon -### -mno-audio %s 2>&1 \
// RUN:    | FileCheck %s -check-prefix CHECK-NO-AUDIO

// CHECK-AUDIO: "-target-feature" "+audio"

// CHECK-NO-AUDIO: "-target-feature" "-audio"
