// RUN: %clang -### --target=x86_64-unknown-linux-gnu -c %s -fodr-type-check 2>&1 | FileCheck %s --check-prefix=ELF
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -c %s 2>&1 | FileCheck %s --check-prefix=DEFAULT
// RUN: %clang -### --target=x86_64-apple-darwin -c %s -fodr-type-check 2>&1 | FileCheck %s --check-prefix=MACHO
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -c %s -fodr-check 2>&1 | FileCheck %s --check-prefix=FULL
// RUN: %clang -### --target=x86_64-apple-darwin -c %s -fodr-check 2>&1 | FileCheck %s --check-prefix=MACHO-FULL
// RUN: %clang_cl -### --target=x86_64-unknown-linux-gnu -c -fodr-type-check -- %s 2>&1 | FileCheck %s --check-prefix=ELF --implicit-check-not="unknown argument"
// RUN: %clang_cl -### --target=x86_64-unknown-linux-gnu -c -fodr-check -- %s 2>&1 | FileCheck %s --check-prefix=FULL --implicit-check-not="unknown argument"

// ELF: "-cc1"
// ELF-SAME: "-fodr-type-check"
// DEFAULT: "-cc1"
// DEFAULT-NOT: "-fodr-type-check"
// MACHO: "-cc1"
// MACHO-NOT: "-fodr-type-check"
// FULL: "-cc1"
// FULL-SAME: "-fodr-check"
// MACHO-FULL-NOT: "-fodr-check"

struct Message {
  int length;
};
