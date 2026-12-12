// RUN: %clang_cc1 -E -dM -triple avr-unknown-unknown -target-cpu atxmega64a1 /dev/null \
// RUN:   | FileCheck -match-full-lines --implicit-check-not=__AVR_3_BYTE_PC__ \
// RUN:     --implicit-check-not=__AVR_HAVE_EIJMP_EICALL__ %s

// CHECK: #define __AVR_2_BYTE_PC__ 1
// CHECK: #define __AVR_ARCH__ 105
// CHECK: #define __AVR_ATxmega64A1__ 1
