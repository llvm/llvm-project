# -*- Python -*-

import lit.formats

config.name = "Runtimes-Support-Unit"
config.suffixes = []
config.test_exec_root = config.runtimes_support_unittests_dir
config.test_source_root = config.test_exec_root
config.test_format = lit.formats.GoogleTest(config.llvm_build_mode, "Tests")
