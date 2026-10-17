"""
Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
See https://llvm.org/LICENSE.txt for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

Provides the configuration class, which holds all information related to
how this invocation of the test suite should be run.
"""

# System modules
import os


# Third-party modules
from typing import Optional
import unittest

# LLDB Modules
import lldbsuite


# The test suite.
suite = unittest.TestSuite()

# The list of categories we said we care about
categories_list = None
# set to true if we are going to use categories for cherry-picking test cases
use_categories = False
# Categories we want to skip
skip_categories = []
# Categories we expect to fail
xfail_categories = []
# use this to track per-category failures
failures_per_category = {}

# The path to LLDB.framework is optional.
lldb_framework_path = None

# Test suite repeat count.  Can be overwritten with '-# count'.
count = 1

# The 'arch' is derived from the triple. The 'compiler' can be specified via
# command line.
arch = None
compiler = None
fortran_compiler = None
dsymutil = None
sdkroot = None
make_path = None

# Allow specifying a triple for cross compilation.
triple = None

# Clang resource directory for cross compilation.
resource_dir = None

# The overriden dwarf verison.
# Don't use this to test the current compiler's
# DWARF version, as this won't be set if the
# version isn't overridden.
# Use lldbplatformutils.getDwarfVersion() instead.
dwarf_version = 0

# Any overridden settings.
settings = []

# Path to the FileCheck testing tool. Not optional.
filecheck = None

# Path to the nm tool.
nm: Optional[str] = None

# Path to the objcopy tool
objcopy: Optional[str] = None

# Path to the yaml2obj tool. Not optional.
yaml2obj = None

# Path to the yaml2macho-core tool. Not optional.
yaml2macho_core = None

# The arch might dictate some specific CFLAGS to be passed to the toolchain to build
# the inferior programs.  The global variable cflags_extras provides a hook to do
# just that.
cflags_extras = ""

# The filters (testclass.testmethod) used to admit tests into our test suite.
filters = []

# The regular expression pattern to match against eligible filenames as
# our test cases.
regexp = None

# Sets of tests which are excluded at runtime
skip_tests = None
xfail_tests = None

# Set this flag if there is any session info dumped during the test run.
sdir_has_content = False
# svn_info stores the output from 'svn info lldb.base.dir'.
svn_info = ""

# Default verbosity is 0.
verbose = 0

# By default, search from the script directory.
# We can't use sys.path[0] to determine the script directory
# because it doesn't work under a debugger
testdirs = [lldbsuite.lldb_test_root]

# The root of the test case tree (where the actual tests reside, not the test
# infrastructure).
test_src_root = lldbsuite.lldb_test_root

# Separator string.
separator = "-" * 70

failed = False

# LLDB Remote platform setting
lldb_platform_name = None
lldb_platform_url = None
lldb_platform_working_dir = None
lldb_platform_available_ports = None

# Apple SDK
apple_sdk = None

# The base directory in which the tests are being built.
test_build_dir = None

# The clang module cache directory used by lldb.
lldb_module_cache_dir = None
# The clang module cache directory used by clang.
clang_module_cache_dir = None

# Test results handling globals
test_result = None

# The names of all tests. Used to assert we don't have two tests with the
# same base name.
all_tests = set()

# Path to LLVM tools to be used by tests.
llvm_tools_dir = None

# LLDB library directory.
lldb_libs_dir = None
lldb_obj_root = None

libcxx_include_dir = None
libcxx_include_target_dir = None
libcxx_library_dir = None

# GNUstep libobjc2 installation directory used to build Objective-C tests on
# non-Apple platforms.
objc_gnustep_dir = None

# GNUstep gnustep-base (Foundation) installation directory, for the tests
# that need Foundation classes on top of the runtime.
objc_gnustep_base_dir = None

# A plugin whose tests will be enabled, like intel-pt.
enabled_plugins = []

# Whether MTE (Memory Tagging Extension) is enabled.
mte_enabled = False

# Whether debugserver is built with arm64e support.
arm64e_debugserver = False

# Whether to print the lldb version banner during test setup.
print_lldb_version = False

# Path to the directory containing the 'lldb' Python module (i.e. the directory
# that contains 'lldb/__init__.py'). When set, dotest skips the `lldb -P`
# subprocess used to discover this path.
lldb_python_dir = None

# the build type of lldb
# Typical values include Debug, Release, RelWithDebInfo and MinSizeRel
cmake_build_type = None

# The timeout (in seconds) lit is using to run this test, if any. 0 means no
# timeout was configured.
timeout = 0


def shouldSkipBecauseOfCategories(test_categories):
    if use_categories:
        if (
            len(test_categories) == 0
            or len(categories_list & set(test_categories)) == 0
        ):
            return True

    for category in skip_categories:
        if category in test_categories:
            return True

    return False


def get_filecheck_path():
    """
    Get the path to the FileCheck testing tool.
    """
    if filecheck and os.path.lexists(filecheck):
        return filecheck


def get_nm_path():
    """
    Get the path to the nm tool.
    """
    if nm and os.path.lexists(nm):
        return nm


def get_objcopy_path() -> Optional[str]:
    """
    Get the path to the objcopy tool.
    """
    if objcopy and os.path.lexists(objcopy):
        return objcopy


def get_yaml2obj_path():
    """
    Get the path to the yaml2obj tool.
    """
    if yaml2obj and os.path.lexists(yaml2obj):
        return yaml2obj


def get_yaml2macho_core_path():
    """
    Get the path to the yaml2macho-core tool.
    """
    if yaml2macho_core and os.path.lexists(yaml2macho_core):
        return yaml2macho_core
