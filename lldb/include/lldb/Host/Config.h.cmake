//===-- Config.h -----------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_HOST_CONFIG_H
#define LLDB_HOST_CONFIG_H

#cmakedefine LLDB_CONFIGURATION_DEBUG

#cmakedefine01 LLDB_EDITLINE_USE_WCHAR

#cmakedefine01 LLDB_HAVE_EL_RFUNC_T

#cmakedefine01 HAVE_SYS_EVENT_H

#cmakedefine01 HAVE_PPOLL

#cmakedefine01 HAVE_PTSNAME_R

#cmakedefine01 HAVE_GETEXECPATH

#cmakedefine01 HAVE_PROCESS_VM_READV

#cmakedefine01 HAVE_NR_PROCESS_VM_READV

#cmakedefine01 HAVE_LIBCOMPRESSION

#cmakedefine01 LLDB_ENABLE_POSIX

#cmakedefine01 LLDB_ENABLE_TERMIOS

#cmakedefine01 LLVM_ENABLE_CURL

#cmakedefine01 LLDB_ENABLE_CURSES

#cmakedefine01 CURSES_HAVE_NCURSES_CURSES_H

#cmakedefine01 LLDB_ENABLE_LIBEDIT

#cmakedefine01 LLDB_ENABLE_LIBXML2

#cmakedefine01 LLDB_ENABLE_LUA

#cmakedefine01 LLDB_ENABLE_PYTHON

#cmakedefine01 LLDB_ENABLE_PYTHON_LIMITED_API

#cmakedefine01 LLDB_EMBED_PYTHON_HOME

#cmakedefine01 LLDB_ENABLE_DYNAMIC_SCRIPTINTERPRETERS

#cmakedefine01 LLDB_ENABLE_TREESITTER

#cmakedefine01 LLDB_ENABLE_MTE

#cmakedefine LLDB_PYTHON_HOME R"(${LLDB_PYTHON_HOME})"

#cmakedefine LLDB_PYTHON_RELATIVE_LIBDIR R"(${LLDB_PYTHON_RELATIVE_LIBDIR})"

#cmakedefine LLDB_PYTHON_EXE_RELATIVE_PATH R"(${LLDB_PYTHON_EXE_RELATIVE_PATH})"

#cmakedefine LLDB_PYTHON_RUNTIME_LIBRARY_BUILD_PATH R"(${LLDB_PYTHON_RUNTIME_LIBRARY_BUILD_PATH})"

#cmakedefine LLDB_PYTHON_RUNTIME_LIBRARY_FILENAME R"(${LLDB_PYTHON_RUNTIME_LIBRARY_FILENAME})"

#cmakedefine LLDB_PYTHON_DLL_RELATIVE_PATH R"(${LLDB_PYTHON_DLL_RELATIVE_PATH})"

#define LLDB_INSTALL_LIBDIR_BASENAME "${LLDB_INSTALL_LIBDIR_BASENAME}"

#cmakedefine LLDB_GLOBAL_INIT_DIRECTORY R"(${LLDB_GLOBAL_INIT_DIRECTORY})"

#cmakedefine LLDB_DWO_DIAGNOSTIC_SUFFIX "${LLDB_DWO_DIAGNOSTIC_SUFFIX}"

#define LLDB_BUG_REPORT_URL "${LLDB_BUG_REPORT_URL}"

#endif // #ifndef LLDB_HOST_CONFIG_H
