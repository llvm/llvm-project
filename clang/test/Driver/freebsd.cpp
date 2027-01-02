// RUN: %clangxx %s -### --target=amd64-unknown-freebsd -stdlib=platform 2>&1 \
// RUN:   | FileCheck --check-prefix=CHECK-DEFAULT %s
// RUN: %clangxx %s -### --target=amd64-unknown-freebsd10.0 -stdlib=platform 2>&1 \
// RUN:   | FileCheck --check-prefix=CHECK-DEFAULT %s
// RUN: %clangxx %s -### --target=amd64-unknown-freebsd -stdlib=libc++ 2>&1 \
// RUN:   | FileCheck --check-prefix=CHECK-DEFAULT %s
// RUN: %clangxx %s -### --target=amd64-unknown-freebsd -stdlib=libstdc++ 2>&1 \
// RUN:   | FileCheck --check-prefix=CHECK-STDLIBCXX %s
// CHECK-DEFAULT: "-lc++" "-lm"
// CHECK-STDLIBCXX: "-lstdc++" "-lm"

// RUN: %clangxx %s -### -pg --target=amd64-unknown-freebsd -stdlib=platform 2>&1 \
// RUN:   | FileCheck --check-prefix=CHECK-PG-DEFAULT %s
// RUN: %clangxx %s -### -pg --target=amd64-unknown-freebsd14.0 -stdlib=platform 2>&1 \
// RUN:   | FileCheck --check-prefix=CHECK-PG-FOURTEEN %s
// RUN: %clangxx %s -### -pg --target=amd64-unknown-freebsd10.0 -stdlib=platform 2>&1 \
// RUN:   | FileCheck --check-prefix=CHECK-PG-TEN %s
// CHECK-PG-DEFAULT: "-lc++" "-lm"
// CHECK-PG-FOURTEEN: "-lc++" "-lm"
// CHECK-PG-TEN: "-lc++_p" "-lm_p"

// Test that FreeBSD prefers install tree libc++ headers over system ones.
// RUN: %clang -### %s --target=amd64-unknown-freebsd -r 2>&1 \
// RUN:     -ccc-install-dir %S/Inputs/install_tree_with_libcxx/bin \
// RUN:     --sysroot=%S/Inputs/basic_freebsd_libcxx_tree \
// RUN:   | FileCheck %s --check-prefix=DRIVER-INSTALL-INCLUDES
// DRIVER-INSTALL-INCLUDES:      "-internal-isystem" "{{.*}}bin[[SEP:/|\\\\]]..[[SEP]]include[[SEP]]c++[[SEP]]v1"
// DRIVER-INSTALL-INCLUDES-NOT:  "-internal-isystem" "{{.*}}[[SEP]]/usr[[SEP]]include[[SEP]]c++[[SEP]]v1"

// Test that install tree libc++ headers without a __config_site for the target
// are only used when the system has no libc++ headers.
// RUN: rm -rf %t && mkdir -p %t/bin %t/include/c++/v1 %t/sysroot
// RUN: mkdir -p %t/include/x86_64-unknown-freebsd/c++/v1
// RUN: touch %t/include/x86_64-unknown-freebsd/c++/v1/__config_site
// RUN: %clang -### %s --target=x86_64-unknown-freebsd -r 2>&1 \
// RUN:     -ccc-install-dir %t/bin \
// RUN:     --sysroot=%S/Inputs/basic_freebsd_libcxx_tree \
// RUN:   | FileCheck %s --check-prefix=PER-TARGET-64
// RUN: %clang -### %s --target=x86_64-unknown-freebsd -m32 -r 2>&1 \
// RUN:     -ccc-install-dir %t/bin \
// RUN:     --sysroot=%S/Inputs/basic_freebsd_libcxx_tree \
// RUN:   | FileCheck %s --check-prefix=PER-TARGET-32
// RUN: %clang -### %s --target=x86_64-unknown-freebsd -m32 -r 2>&1 \
// RUN:     -ccc-install-dir %t/bin --sysroot=%t/sysroot \
// RUN:   | FileCheck %s --check-prefix=PER-TARGET-32-NO-SYSTEM
// PER-TARGET-64:      "-internal-isystem" "{{.*}}bin[[SEP:/|\\\\]]..[[SEP]]include[[SEP]]x86_64-unknown-freebsd[[SEP]]c++[[SEP]]v1"
// PER-TARGET-64-SAME: "-internal-isystem" "{{.*}}bin[[SEP]]..[[SEP]]include[[SEP]]c++[[SEP]]v1"
// PER-TARGET-64-NOT:  "-internal-isystem" "{{.*}}usr[[SEP]]include[[SEP]]c++[[SEP]]v1"
// PER-TARGET-32-NOT:  "-internal-isystem" "{{.*}}bin{{/|\\\\}}..{{/|\\\\}}include{{/|\\\\}}c++{{/|\\\\}}v1"
// PER-TARGET-32:      "-internal-isystem" "{{.*}}basic_freebsd_libcxx_tree{{/|\\\\}}usr{{/|\\\\}}include{{/|\\\\}}c++{{/|\\\\}}v1"
// PER-TARGET-32-NOT:  "-internal-isystem" "{{.*}}bin{{/|\\\\}}..{{/|\\\\}}include{{/|\\\\}}c++{{/|\\\\}}v1"
// PER-TARGET-32-NO-SYSTEM: "-internal-isystem" "{{.*}}bin[[SEP:/|\\\\]]..[[SEP]]include[[SEP]]c++[[SEP]]v1"

// Test include paths with a sysroot.
// RUN: %clangxx %s -### -fsyntax-only 2>&1 \
// RUN:     --target=amd64-unknown-freebsd \
// RUN:     -ccc-install-dir %S/Inputs/install_tree_without_libcxx/bin \
// RUN:     --sysroot=%S/Inputs/basic_freebsd_libcxx_tree \
// RUN:     -resource-dir=%S/Inputs/resource_dir \
// RUN:   | FileCheck --check-prefix=CHECK-LIBCXX-SYSROOT %s
// CHECK-LIBCXX-SYSROOT: "-cc1"
// CHECK-LIBCXX-SYSROOT-SAME: "-isysroot" "[[SYSROOT:[^"]+]]"
// CHECK-LIBCXX-SYSROOT-SAME: "-internal-isystem" "[[SYSROOT]][[SEP:/|\\\\]]usr[[SEP]]include[[SEP]]c++[[SEP]]v1"

// Test include paths when the sysroot path ends with `/`.
// RUN: %clangxx %s -### -fsyntax-only 2>&1 \
// RUN:     --target=amd64-unknown-freebsd \
// RUN:     -ccc-install-dir %S/Inputs/install_tree_without_libcxx/bin \
// RUN:     --sysroot=%S/Inputs/basic_freebsd_libcxx_tree/ \
// RUN:     -resource-dir=%S/Inputs/resource_dir \
// RUN:   | FileCheck --check-prefix=CHECK-LIBCXX-SYSROOT-SLASH %s
// CHECK-LIBCXX-SYSROOT-SLASH: "-cc1"
// CHECK-LIBCXX-SYSROOT-SLASH-SAME: "-isysroot" "[[SYSROOT:[^"]+/]]"
// CHECK-LIBCXX-SYSROOT-SLASH-SAME: "-internal-isystem" "[[SYSROOT]]usr[[SEP:/|\\\\]]include[[SEP]]c++[[SEP]]v1"
