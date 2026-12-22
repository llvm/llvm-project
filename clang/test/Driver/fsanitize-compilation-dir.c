// Each flag on its own sets the cc1 option.
// RUN: %clang -### -c -fsanitize-compilation-dir=. %s 2>&1 | FileCheck -check-prefix=CHECK-DOT %s
// RUN: %clang -### -c -ffile-compilation-dir=. %s 2>&1 | FileCheck -check-prefix=CHECK-DOT %s
// RUN: %clang -### -c --target=x86_64-linux-gnu -fsanitize=address -ffile-compilation-dir=. %s 2>&1 | FileCheck -check-prefix=CHECK-DOT %s
// RUN: %clang_cl -### /c -fsanitize-compilation-dir=. -- %s 2>&1 | FileCheck -check-prefix=CHECK-DOT %s
// CHECK-DOT: "-fsanitize-compilation-dir=."

// The value is forwarded unchanged.
// RUN: %clang -### -c -ffile-compilation-dir=/foo/bar/.. %s 2>&1 | FileCheck -check-prefix=CHECK-DOTS %s
// CHECK-DOTS: "-fsanitize-compilation-dir=/foo/bar/.."

// The last of -ffile-compilation-dir= and -fsanitize-compilation-dir= wins.
// RUN: %clang -### -c -ffile-compilation-dir=/a -fsanitize-compilation-dir=/b %s 2>&1 | FileCheck -check-prefix=CHECK-B %s
// RUN: %clang -### -c -fsanitize-compilation-dir=/b -ffile-compilation-dir=/a %s 2>&1 | FileCheck -check-prefix=CHECK-A %s
// CHECK-B: "-fsanitize-compilation-dir=/b"
// CHECK-A: "-fsanitize-compilation-dir=/a"

// Without either flag, the working directory is used.
// RUN: %clang -### -c %s -working-directory %S 2>&1 | FileCheck -check-prefix=CHECK-CWD %s
// CHECK-CWD: "-fsanitize-compilation-dir={{.*}}Driver"

// A value passed with -Xclang comes later, so it overrides the default.
// RUN: %clang -### -c -Xclang -fsanitize-compilation-dir=/x %s 2>&1 | FileCheck -check-prefix=CHECK-XCLANG %s
// RUN: %clang -### -c -Xclang -fsanitize-compilation-dir= %s 2>&1 | FileCheck -check-prefix=CHECK-XCLANG-NOVALUE %s
// CHECK-XCLANG: "-fsanitize-compilation-dir={{.*}}" {{.*}}"-fsanitize-compilation-dir=/x"
// CHECK-XCLANG-NOVALUE: "-fsanitize-compilation-dir={{.*}}" {{.*}}"-fsanitize-compilation-dir="
