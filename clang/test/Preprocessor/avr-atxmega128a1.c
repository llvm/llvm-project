// RUN: %clang_cc1 -E -dM -triple avr-unknown-unknown -target-cpu atxmega128a1 /dev/null \
// RUN:   | FileCheck -match-full-lines --implicit-check-not=__AVR_2_BYTE_PC__ %s

// CHECK: #define __AVR_3_BYTE_PC__ 1
// CHECK: #define __AVR_ARCH__ 107
// CHECK: #define __AVR_ATxmega128A1__ 1
// CHECK: #define __AVR_HAVE_EIJMP_EICALL__ 1
