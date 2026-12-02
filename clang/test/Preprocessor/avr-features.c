// Check that each of the macros describing the device follows its feature.

// RUN: %clang_cc1 -E -dM -triple avr-unknown-unknown -target-cpu atmega2560 /dev/null \
// RUN:   | FileCheck -match-full-lines --check-prefix=ALL %s \
// RUN:       --implicit-check-not=__AVR_2_BYTE_PC__
// ALL: #define __AVR_3_BYTE_PC__ 1
// ALL: #define __AVR_HAVE_EIJMP_EICALL__ 1
// ALL: #define __AVR_HAVE_ELPMX__ 1
// ALL: #define __AVR_HAVE_ELPM__ 1
// ALL: #define __AVR_HAVE_JMP_CALL__ 1
// ALL: #define __AVR_HAVE_LPMX__ 1
// ALL: #define __AVR_HAVE_MOVW__ 1
// ALL: #define __AVR_HAVE_MUL__ 1

// RUN: %clang_cc1 -E -dM -triple avr-unknown-unknown -target-cpu attiny11 /dev/null \
// RUN:   | FileCheck -match-full-lines --check-prefix=NONE %s \
// RUN:       --implicit-check-not=__AVR_HAVE_ --implicit-check-not=__AVR_3_BYTE_PC__
// NONE: #define __AVR_2_BYTE_PC__ 1

// RUN: %clang_cc1 -E -dM -triple avr-unknown-unknown -target-cpu at43usb320 /dev/null \
// RUN:   | FileCheck -match-full-lines --check-prefix=AVR31 %s \
// RUN:       --implicit-check-not=__AVR_HAVE_ELPMX__
// AVR31: #define __AVR_ARCH__ 31
// AVR31: #define __AVR_HAVE_ELPM__ 1

// RUN: %clang_cc1 -E -dM -triple avr-unknown-unknown -target-cpu attiny26 /dev/null \
// RUN:   | FileCheck -match-full-lines --check-prefix=TINY26 %s \
// RUN:       --implicit-check-not=__AVR_HAVE_MOVW__
// TINY26: #define __AVR_ARCH__ 2
// TINY26: #define __AVR_HAVE_LPMX__ 1
