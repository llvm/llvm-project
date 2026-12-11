// REQUIRES: systemz-registered-target

// ascii is the default and is accepted.
// RUN: %clang -### --target=s390x-ibm-zos -fzos-le-char-mode=ascii -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=ASCII %s
// ASCII: "-fzos-le-char-mode=ascii"

// RUN: %clang --target=s390x-ibm-zos -fzos-le-char-mode=ascii -fsyntax-only %s

// _ENHANCED_ASCII_EXT is defined for ascii mode, both explicit and default,
// unless the user already defines it.
// RUN: %clang -### --target=s390x-ibm-zos -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=ENHANCED %s
// RUN: %clang -### --target=s390x-ibm-zos -fzos-le-char-mode=ascii -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=ENHANCED %s
// ENHANCED: "-D_ENHANCED_ASCII_EXT=0x410A0000"
// RUN: %clang -### --target=s390x-ibm-zos -D_ENHANCED_ASCII_EXT=0 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=USERDEF %s
// USERDEF: "-D" "_ENHANCED_ASCII_EXT=0"
// USERDEF-NOT: "-D" "_ENHANCED_ASCII_EXT=0x410A0000"

// ebcdic is not supported.
// RUN: not %clang --target=s390x-ibm-zos -fzos-le-char-mode=ebcdic \
// RUN:   -fsyntax-only %s 2>&1 | FileCheck -check-prefix=EBCDIC %s
// EBCDIC: error: unsupported argument 'ebcdic' to option '-fzos-le-char-mode='

// Invalid values are rejected.
// RUN: not %clang --target=s390x-ibm-zos -fzos-le-char-mode=foo \
// RUN:   -fsyntax-only %s 2>&1 | FileCheck -check-prefix=INVALID %s
// INVALID: error: invalid value 'foo' in '-fzos-le-char-mode='

// Not supported on other targets.
// RUN: not %clang --target=s390x-unknown-linux-gnu -fzos-le-char-mode=ascii \
// RUN:   -fsyntax-only %s 2>&1 | FileCheck -check-prefix=TARGET %s
// TARGET: error: unsupported option '-fzos-le-char-mode=ascii' for target 's390x'
