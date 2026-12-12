# -*- Python -*-

import lit.formats

config.name = "OpenMP-Device-Unit"
config.suffixes = []
config.test_exec_root = config.openmp_device_unittests_dir
config.test_source_root = config.test_exec_root
config.test_format = lit.formats.GoogleTest(config.llvm_build_mode, "Tests")
