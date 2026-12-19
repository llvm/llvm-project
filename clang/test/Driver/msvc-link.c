// RUN: %clang --target=i686-pc-windows-msvc -fuse-ld=link -L/var/empty -L/usr/lib -### %s 2>&1 | FileCheck --check-prefix=BASIC %s
// BASIC:      link.exe"
// BASIC-SAME: "-out:a.exe"
// BASIC-SAME: "-defaultlib:libcmt" "-defaultlib:oldnames"
// BASIC-SAME: "-libpath:/var/empty" "-libpath:/usr/lib"
// BASIC-SAME: "-nologo"
// BASIC-NOT:  "-Brepro"
// BASIC-NOT:  "-dll"
// BASIC-NOT:  subsystem:console"

// RUN: %clang --target=i686-pc-windows-msvc -shared -o a.dll -fuse-ld=link -### %s 2>&1 | FileCheck --check-prefix=DLL %s
// DLL:      link.exe"
// DLL-SAME: "-out:a.dll"
// DLL-SAME: "-defaultlib:libcmt" "-defaultlib:oldnames"
// DLL-SAME: "-nologo" "-dll"

// RUN: %clang --target=i686-pc-windows-msvc -fms-runtime-lib=dll -fuse-ld=link -### %s 2>&1 | FileCheck --check-prefix=RUNTIME-DLL %s
// RUNTIME-DLL:      link.exe"
// RUNTIME-DLL-SAME: "-defaultlib:msvcrt" "-defaultlib:oldnames"

// RUN: %clang --target=i686-pc-windows-msvc -fms-runtime-lib=dll_dbg -fuse-ld=link -### %s 2>&1 | FileCheck --check-prefix=RUNTIME-DLL-DBG %s
// RUNTIME-DLL-DBG:      link.exe"
// RUNTIME-DLL-DBG-SAME: "-defaultlib:msvcrtd" "-defaultlib:oldnames"

// RUN: %clang --target=i686-pc-windows-msvc -fms-runtime-lib=static_dbg -fuse-ld=link -### %s 2>&1 | FileCheck --check-prefix=RUNTIME-STATIC-DBG %s
// RUNTIME-STATIC-DBG:      link.exe"
// RUNTIME-STATIC-DBG-SAME: "-defaultlib:libcmtd" "-defaultlib:oldnames"

// RUN: %clang --target=i686-pc-windows-msvc -nodefaultlibs -fuse-ld=link -### %s 2>&1 | FileCheck --check-prefix=NODEFAULTLIBS %s
// RUN: %clang --target=i686-pc-windows-msvc -fms-omit-default-lib -fuse-ld=link -### %s 2>&1 | FileCheck --check-prefix=NODEFAULTLIBS %s
// NODEFAULTLIBS:     link.exe"
// NODEFAULTLIBS-NOT: "-defaultlib:


// RUN: %clang_cl /Brepro -fuse-ld=link -### -- %s 2>&1 | FileCheck --check-prefix=REPRO %s
// REPRO:      link.exe"
// REPRO-SAME: "-out:msvc-link.exe"
// REPRO-SAME: "-nologo"
// REPRO-SAME: "-Brepro"

// RUN: %clang_cl /Brepro- -fuse-ld=link -### -- %s 2>&1 | FileCheck --check-prefix=NOREPRO %s
// NOREPRO:      link.exe"
// NOREPRO-SAME: "-out:msvc-link.exe"
// NOREPRO-SAME: "-nologo"
// NOREPRO-NOT: "-Brepro"

// RUN: echo "{'version': 0, 'roots': []}" > %t.yaml
// RUN: %clang_cl -fuse-ld=lld --vfsoverlay %t.yaml -### -- %s 2>&1 | FileCheck --check-prefix=VFSOVERLAY %s
// VFSOVERLAY: -cc1"
// VFSOVERLAY: "--vfsoverlay"
// VFSOVERLAY: lld-link
// VFSOVERLAY: "/vfsoverlay:{{.*}}" "{{.*}}.obj"

// RUN: %clang --target=arm64ec-pc-windows-msvc -fuse-ld=link -### %s 2>&1 | FileCheck --check-prefix=ARM64EC %s
// RUN: %clang_cl --target=arm64ec-pc-windows-msvc -fuse-ld=link -### -- %s 2>&1 | FileCheck --check-prefix=ARM64EC %s
// RUN: %clang_cl -arm64EC -fuse-ld=link -### -- %s 2>&1 | FileCheck --check-prefix=ARM64EC %s
// ARM64EC: "-machine:arm64ec"

// RUN: %clang --target=arm64ec-pc-windows-msvc -fuse-ld=link -marm64x -### %s 2>&1 | \
// RUN:        FileCheck --check-prefix=ARM64X %s
// RUN: %clang --target=aarch64-pc-windows-msvc -fuse-ld=link -marm64x -### %s 2>&1 | \
// RUN:        FileCheck --check-prefix=ARM64X %s
// RUN: %clang_cl -marm64x -fuse-ld=link -### -- %s 2>&1 | FileCheck --check-prefix=ARM64X %s
// RUN: %clang_cl -arm64EC -marm64x -fuse-ld=link -### -- %s 2>&1 | FileCheck --check-prefix=ARM64X %s
// ARM64X: "-machine:arm64x"

// RUN: %clang -fuse-ld= --target=arm64ec-pc-windows-msvc -marm64x -### %s 2>&1 | FileCheck --check-prefix=ARM64X-LLD %s
// RUN: %clang -fuse-ld= --target=aarch64-pc-windows-msvc -marm64x -### %s 2>&1 | FileCheck --check-prefix=ARM64X-LLD %s
// RUN: %clang_cl -fuse-ld= -marm64x -### -- %s 2>&1 | FileCheck --check-prefix=ARM64X-LLD %s
// RUN: %clang_cl -fuse-ld= -arm64EC -marm64x -### -- %s 2>&1 | FileCheck --check-prefix=ARM64X-LLD %s
// ARM64X-LLD: lld-link
// ARM64X-LLD-SAME: "-machine:arm64x"

// RUN: not %clang --target=x86_64-linux-gnu -marm64x -### %s 2>&1 | FileCheck --check-prefix=HYBRID-ERR %s
// HYBRID-ERR: error: unsupported option '-marm64x' for target 'x86_64-linux-gnu'

// RUN: %clang -S -marm64x  --target=arm64ec-pc-windows-msvc -fuse-ld=link -### %s 2>&1 | \
// RUN:        FileCheck --check-prefix=HYBRID-WARN %s
// HYBRID-WARN: warning: argument unused during compilation: '-marm64x' [-Wunused-command-line-argument]

// RUN: %clang --target=i686-pc-windows-msvc -g -fuse-ld= -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LINK %s
// RUN: %clang --target=i686-pc-windows-msvc -g -fuse-ld=link -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LINK %s
// DEBUG-LINK: "{{([^"]*[/\\])?}}link.exe"
// DEBUG-LINK-SAME: "-debug"

// RUN: %clang --target=i686-pc-windows-msvc -g -fuse-ld=lld -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LLD %s
// RUN: %clang --target=i686-pc-windows-msvc -g -fuse-ld=lld-link -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LLD %s
// RUN: %clang --target=i686-pc-windows-msvc -gdwarf -fuse-ld= -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LLD %s
// RUN: %clang --target=i686-pc-windows-msvc -gdwarf-2 -fuse-ld= -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LLD %s
// RUN: %clang --target=i686-pc-windows-msvc -gdwarf-3 -fuse-ld= -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LLD %s
// RUN: %clang --target=i686-pc-windows-msvc -gdwarf-4 -fuse-ld= -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LLD %s
// RUN: %clang --target=i686-pc-windows-msvc -gdwarf-5 -fuse-ld= -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LLD %s
// RUN: %clang --target=i686-pc-windows-msvc -gdwarf-6 -fuse-ld= -### %s 2>&1 | FileCheck --check-prefix=DEBUG-LLD %s
// DEBUG-LLD: "{{([^"]*[/\\])?}}lld-link{{(\.exe)?}}"
// DEBUG-LLD-SAME: "-debug"
