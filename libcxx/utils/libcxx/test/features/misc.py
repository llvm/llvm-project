# ===----------------------------------------------------------------------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# ===----------------------------------------------------------------------===##

from libcxx.test.dsl import (
    compilerMacros,
    sourceBuilds,
    hasCompileFlag,
    programSucceeds,
    runScriptExitCode,
    testMacros,
)
from libcxx.test.dsl import Feature, AddCompileFlag, AddLinkFlag
import platform
import sys

def _mingwSupportsModules(cfg):
    # Only mingw headers are known to work with libc++ built as a module,
    # at the moment.
    if not "__MINGW32__" in compilerMacros(cfg):
        return False
    # For mingw headers, check for a version known to support being built
    # as a module.
    return sourceBuilds(
        cfg,
        """
        #include <_mingw_mac.h>
        #if __MINGW64_VERSION_MAJOR < 12
        #error Headers known to be incompatible
        #elif __MINGW64_VERSION_MAJOR == 12
        // The headers were fixed to work with libc++ modules during
        // __MINGW64_VERSION_MAJOR == 12. The headers became compatible
        // with libc++ built as a module in
        // 1652e9241b5d8a5a779c6582b1c3c4f4a7cc66e5 (Apr 2024), but the
        // following commit 8c13b28ace68f2c0094d45121d59a4b951b533ed
        // removed the now unused __mingw_static_ovr define. Use this
        // as indicator for whether we've got new enough headers.
        #ifdef __mingw_static_ovr
        #error Headers too old
        #endif
        #else
        // __MINGW64_VERSION_MAJOR > 12 should be ok.
        #endif
        int main(int, char**) { return 0; }
        """,
    )


def _needsLibatomic(cfg):
    # Check if linking -latomic is both necessary (atomic operations fail to
    # link without it) and functional (linking with -latomic succeeds).
    source = """
        #include <atomic>
        #include <cstdint>
        struct Large { char storage[1024 / 8]; };
        std::atomic<Large> x;
        std::atomic<std::uint64_t> y;
        int main(int, char**) {
          (void)x.load();
          (void)x.is_lock_free();
          (void)y.load();
          (void)y.is_lock_free();
          return 0;
        }
    """
    return not sourceBuilds(cfg, source) and sourceBuilds(cfg, source, ["-latomic"])


def _hasNoFifos(cfg):
    if "_WIN32" in compilerMacros(cfg) or "TEST_HAS_NO_FILESYSTEM" in testMacros(cfg):
        return True
    if "__ANDROID__" not in compilerMacros(cfg):
        return False
    program = """
        #include <stdio.h>
        #include <stdlib.h>
        #include <string.h>
        #include <sys/stat.h>
        #include <unistd.h>
        int main(int, char** argv) {
          size_t n = strlen(argv[0]) + 6;
          char* p = (char*)malloc(n);
          if (!p)
            return 1;
          snprintf(p, n, "%s.fifo", argv[0]);
          unlink(p);
          int res = mkfifo(p, 0666);
          unlink(p);
          free(p);
          return res == 0 ? 0 : 1;
        }
    """
    return not sourceBuilds(cfg, program) or not programSucceeds(cfg, program)


def _hasNoHardlinks(cfg):
    if "TEST_HAS_NO_FILESYSTEM" in testMacros(cfg):
        return True
    if "__ANDROID__" not in compilerMacros(cfg):
        return False
    program = """
        #include <fcntl.h>
        #include <stdio.h>
        #include <stdlib.h>
        #include <string.h>
        #include <unistd.h>
        int main(int, char** argv) {
          size_t n = strlen(argv[0]) + 8;
          char* src = (char*)malloc(n);
          char* dst = (char*)malloc(n);
          if (!src || !dst) {
            free(src);
            free(dst);
            return 1;
          }
          snprintf(src, n, "%s.hlsrc", argv[0]);
          snprintf(dst, n, "%s.hldst", argv[0]);
          unlink(src);
          unlink(dst);
          int fd = open(src, O_CREAT | O_WRONLY, 0666);
          if (fd < 0) {
            free(src);
            free(dst);
            return 1;
          }
          close(fd);
          int res = link(src, dst);
          unlink(src);
          unlink(dst);
          free(src);
          free(dst);
          return res == 0 ? 0 : 1;
        }
    """
    return not sourceBuilds(cfg, program) or not programSucceeds(cfg, program)


def _hasNoSockets(cfg):
    if "TEST_HAS_NO_FILESYSTEM" in testMacros(cfg):
        return True
    if any(m in compilerMacros(cfg) for m in ("_WIN32", "__APPLE__", "__FreeBSD__")):
        return True
    if "__ANDROID__" not in compilerMacros(cfg):
        return False
    program = """
        #include <stdio.h>
        #include <stdlib.h>
        #include <string.h>
        #include <sys/socket.h>
        #include <sys/un.h>
        #include <unistd.h>
        int main(int, char** argv) {
          const char* slash = strrchr(argv[0], '/');
          if (slash && slash != argv[0]) {
            size_t len = (size_t)(slash - argv[0]);
            char* dir = (char*)malloc(len + 1);
            if (!dir)
              return 1;
            memcpy(dir, argv[0], len);
            dir[len] = '\\0';
            int rc = chdir(dir);
            free(dir);
            if (rc != 0)
              return 1;
          }
          struct sockaddr_un addr;
          memset(&addr, 0, sizeof(addr));
          addr.sun_family = AF_UNIX;
          strcpy(addr.sun_path, "test.sock");
          unlink(addr.sun_path);
          int fd = socket(AF_UNIX, SOCK_STREAM, 0);
          if (fd < 0)
            return 1;
          int res = bind(fd, (const struct sockaddr*)&addr, sizeof(addr));
          close(fd);
          unlink(addr.sun_path);
          return res == 0 ? 0 : 1;
        }
    """
    return not sourceBuilds(cfg, program) or not programSucceeds(cfg, program)


features = [
    Feature(
        name="diagnose-if-support",
        when=lambda cfg: hasCompileFlag(cfg, "-Wuser-defined-warnings"),
        actions=[AddCompileFlag("-Wuser-defined-warnings")],
    ),
    Feature(
        name="character-conversion-warnings",
        when=lambda cfg: hasCompileFlag(cfg, "-Wcharacter-conversion"),
    ),
    # Tests to validate whether the compiler has a way to set the maximum number
    # of steps during constant evaluation. Since the flag differs per compiler
    # store the "valid" flag as a feature. This allows passing the proper compile
    # flag to the compiler:
    # // ADDITIONAL_COMPILE_FLAGS(has-fconstexpr-steps): -fconstexpr-steps=12345678
    # // ADDITIONAL_COMPILE_FLAGS(has-fconstexpr-ops-limit): -fconstexpr-ops-limit=12345678
    Feature(
        name="has-fconstexpr-steps",
        when=lambda cfg: hasCompileFlag(cfg, "-fconstexpr-steps=1"),
    ),
    Feature(
        name="has-fconstexpr-ops-limit",
        when=lambda cfg: hasCompileFlag(cfg, "-fconstexpr-ops-limit=1"),
    ),
    Feature(name="has-fblocks", when=lambda cfg: hasCompileFlag(cfg, "-fblocks")),
    Feature(
        name="fdelayed-template-parsing",
        when=lambda cfg: hasCompileFlag(cfg, "-fdelayed-template-parsing"),
    ),
    Feature(
        name="has-fobjc-arc",
        when=lambda cfg: hasCompileFlag(cfg, "-xobjective-c++ -fobjc-arc")
        and sys.platform.lower().strip() == "darwin",
    ),  # TODO: this doesn't handle cross-compiling to Apple platforms.
    Feature(
        name="objective-c++",
        when=lambda cfg: hasCompileFlag(cfg, "-xobjective-c++ -fobjc-arc"),
    ),
    Feature(
        name="verify-support",
        when=lambda cfg: hasCompileFlag(cfg, "-Xclang -verify-ignore-unexpected"),
    ),
    # Some toolchains require linking -latomic explicitly when std::atomic emits
    # runtime libcalls, because the compiler driver does not link it automatically.
    Feature(
        name="needs-libatomic",
        when=_needsLibatomic,
        actions=[AddLinkFlag("-latomic")],
    ),
    *(
        Feature(
            name=f"has-{n}-bit-atomics",
            when=lambda cfg, n=n: sourceBuilds(
                cfg,
                f"""
                #include <atomic>
                struct Large {{ char storage[{n}/8]; }};
                std::atomic<Large> x;
                int main(int, char**) {{ (void)x.load(); (void)x.is_lock_free(); return 0; }}
                """,
            ),
        )
        for n in [64, 128, 1024]
    ),
    # Tests that require 64-bit architecture
    Feature(
        name="32-bit-pointer",
        when=lambda cfg: sourceBuilds(
            cfg,
            """
            int main(int, char**) {
              static_assert(sizeof(void *) == 4);
            }
          """,
        ),
    ),
    # Check for a Windows UCRT bug (fixed in UCRT/Windows 10.0.20348.0):
    # https://developercommunity.visualstudio.com/t/utf-8-locales-break-ctype-functions-for-wchar-type/1653678
    Feature(
        name="win32-broken-utf8-wchar-ctype",
        when=lambda cfg: "_WIN32" in compilerMacros(cfg)
        and programSucceeds(
            cfg,
            """
            #if __has_include(<locale.h>)
            # include <locale.h>
            #endif
            #include <stdlib.h>
            #include <wctype.h>

            #include "test_macros.h"

            int main(int, char**) {
            #ifndef TEST_HAS_NO_LOCALIZATION
              setlocale(LC_ALL, "en_US.UTF-8");
              return towlower(L'\\xDA') == L'\\xFA' ? EXIT_FAILURE : EXIT_SUCCESS;
            #else
              return EXIT_FAILURE; // no localization: assume bug not present
            #endif
            }
          """,
        ),
    ),
    # Check for a Windows UCRT bug (fixed in UCRT/Windows 10.0.19041.0).
    # https://developercommunity.visualstudio.com/t/printf-formatting-with-g-outputs-too/1660837
    Feature(
        name="win32-broken-printf-g-precision",
        when=lambda cfg: "_WIN32" in compilerMacros(cfg)
        and not programSucceeds(
            cfg,
            """
            #include <stdio.h>
            #include <string.h>
            int main(int, char**) {
              char buf[100];
              snprintf(buf, sizeof(buf), "%#.*g", 0, 0.0);
              return strcmp(buf, "0.");
            }
          """,
        ),
    ),
    # Check for a Windows UCRT bug (not fixed upstream yet).
    # With UCRT, printf("%a", 0.0) produces "0x0.0000000000000p+0",
    # while other C runtimes produce just "0x0p+0".
    # https://developercommunity.visualstudio.com/t/Printf-formatting-of-float-as-hex-prints/1660844
    Feature(
        name="win32-broken-printf-a-precision",
        when=lambda cfg: "_WIN32" in compilerMacros(cfg)
        and not programSucceeds(
            cfg,
            """
            #include <stdio.h>
            #include <string.h>
            int main(int, char**) {
              char buf[100];
              snprintf(buf, sizeof(buf), "%a", 0.0);
              return strcmp(buf, "0x0p+0");
            }
          """,
        ),
    ),
    Feature(
        name="has-unix-headers",
        when=lambda cfg: sourceBuilds(
            cfg,
            """
            #include <unistd.h>
            #include <sys/wait.h>
            int main(int, char**) {
              int fd[2];
              return pipe(fd);
            }
          """,
        ),
    ),
    # Check for Glibc < 2.36, where there was no support for char8_t functions.
    Feature(
        name="glibc-no-char8_t-support",
        when=lambda cfg: "__GLIBC__" in compilerMacros(cfg)
        and sourceBuilds(
            cfg,
            """
            #include <features.h>
            int main() {
              static_assert(__GLIBC_PREREQ(2, 36) == 0);
            }
            """,
        ),
    ),
    # Whether Bash can run on the executor.
    # This is not always the case, for example when running on embedded systems.
    #
    # For the corner case of bash existing, but it being missing in the path
    # set in %{exec} as "--env PATH=one-single-dir", the executor does find
    # and executes bash, but bash then can't find any other common shell
    # utilities. Test executing "bash -c 'bash --version'" to see if bash
    # manages to find binaries to execute.
    Feature(
        name="executor-has-no-bash",
        when=lambda cfg: runScriptExitCode(cfg, ["%{exec} bash -c 'bash --version'"]) != 0,
    ),
    # Whether module support for the platform is available.
    Feature(
        name="has-no-cxx-module-support",
        # The libc of these platforms have functions with internal linkage.
        # This is not allowed per C11 7.1.2 Standard headers/6
        #  Any declaration of a library function shall have external linkage.
        when=lambda cfg: "__ANDROID__" in compilerMacros(cfg)
        or ("_WIN32" in compilerMacros(cfg) and not _mingwSupportsModules(cfg))
        or platform.system().lower().startswith("aix")
        # Avoid building on platforms that don't support modules properly.
        or not hasCompileFlag(cfg, "-Wno-reserved-module-identifier")
        # older versions don't support extern "C++", newer versions don't support main in named module.
        or not (
            sourceBuilds(
                cfg,
                """
            export module test;
            extern "C++" int main(int, char**) { return 0; }
          """,
            )
            or sourceBuilds(
                cfg,
                """
            export module test;
            int main(int, char**) { return 0; }
          """,
            )
        ),
    ),
    # The time zone validation tests compare the output of zdump against the
    # output generated by <chrono>'s time zone support.
    Feature(
        name="has-no-zdump",
        when=lambda cfg: runScriptExitCode(cfg, ["zdump --version"]) != 0,
    ),
    Feature(
        name="can-create-symlinks",
        when=lambda cfg: "_WIN32" not in compilerMacros(cfg)
        or programSucceeds(
            cfg,
            # Creation of symlinks require elevated privileges on Windows unless
            # Windows developer mode is enabled.
            """
            #include <stdio.h>
            #include <windows.h>
            int main(int, char**) {
              CHAR tempDirPath[MAX_PATH];
              DWORD tempPathRet = GetTempPathA(MAX_PATH, tempDirPath);
              if (tempPathRet == 0 || tempPathRet > MAX_PATH) {
                return 1;
              }

              CHAR tempFilePath[MAX_PATH];
              UINT uRetVal = GetTempFileNameA(
                tempDirPath,
                "cxx", // Prefix
                0, // Unique=0 also implies file creation.
                tempFilePath);
              if (uRetVal == 0) {
                return 1;
              }

              CHAR symlinkFilePath[MAX_PATH];
              int ret = sprintf_s(symlinkFilePath, MAX_PATH, "%s_symlink", tempFilePath);
              if (ret == -1) {
                DeleteFileA(tempFilePath);
                return 1;
              }

              // Requires either administrator, or developer mode enabled.
              BOOL bCreatedSymlink = CreateSymbolicLinkA(symlinkFilePath,
                tempFilePath,
                SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE);
              if (!bCreatedSymlink) {
                DeleteFileA(tempFilePath);
                return 1;
              }

              DeleteFileA(tempFilePath);
              DeleteFileA(symlinkFilePath);
              return 0;
            }
            """,
        ),
    ),
    # Whether `FileCheck` and `split-file` executables are available.
    Feature(
        name="has-filecheck",
        when=lambda cfg: runScriptExitCode(cfg, ["FileCheck --version"]) == 0,
    ),
    Feature(
        name="has-no-fifos",
        when=_hasNoFifos,
        actions=[AddCompileFlag("-DTEST_HAS_NO_FIFOS")],
    ),
    Feature(
        name="has-no-hardlinks",
        when=_hasNoHardlinks,
        actions=[AddCompileFlag("-DTEST_HAS_NO_HARDLINKS")],
    ),
    Feature(
        name="has-no-sockets",
        when=_hasNoSockets,
        actions=[AddCompileFlag("-DTEST_HAS_NO_SOCKETS")],
    ),
    Feature(
        name="has-splitfile",
        when=lambda cfg: runScriptExitCode(cfg, ["split-file --version"]) == 0,
    ),
    Feature(
        name="can-build-shared-libraries",
        when=lambda cfg: sourceBuilds(
            cfg,
            """
            void* f() { return new int; }
            """,
            ["-fPIC", "-shared"],
        ),
    ),
]
