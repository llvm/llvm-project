# -*- Python -*-

import os
import subprocess

import lit.formats
import lit.util

from lit.llvm import llvm_config

# Configuration file for the 'lit' test runner of the mlir.dsl Python DSL.

# name: The name of this test suite.
config.name = "MLIR-DSL"

config.test_format = lit.formats.ShTest()

# suffixes: A list of file extensions to treat as test files.
config.suffixes = [".py"]

# excludes: A list of directories and files to exclude from the testsuite.
config.excludes = ["Inputs", "CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py.in"]

# test_source_root: The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

# test_exec_root: The root path where tests should be run.
config.test_exec_root = config.mlir_dsl_obj_root

# The package is part of the Python bindings; nothing to test without them.
if not config.enable_bindings_python:
    config.unsupported = True

config.substitutions.append(("%PATH%", config.environment["PATH"]))

# Under ASan the interpreter preloads the runtime, as in mlir/test/lit.cfg.py.
# Only Linux is handled here.
python_executable = config.python_executable
if "asan" in config.available_features:
    if "Linux" in config.host_os:
        asan_rtlib = subprocess.check_output(
            [
                config.host_cxx.strip(),
                f"-print-file-name=libclang_rt.asan-{config.host_arch}.so",
            ]
        )
        python_executable = (
            f"env LD_PRELOAD={asan_rtlib.decode('utf-8').strip()} {python_executable}"
        )
    else:
        config.unsupported = True
config.substitutions.append(("%PYTHON", python_executable))

llvm_config.with_system_environment(["HOME", "INCLUDE", "LIB", "TMP", "TEMP"])
llvm_config.use_default_substitutions()

# FileCheck.
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

# The `mlir` Python package of this build.
llvm_config.with_environment(
    "PYTHONPATH",
    [os.path.join(config.mlir_obj_root, "python_packages", "mlir_core")],
    append_path=True,
)

# As in mlir/test/python: do not report what the interpreter leaves allocated
# at exit.
config.environment["ASAN_OPTIONS"] = "detect_leaks=0"


def have_host_jit_feature_support(feature_name):
    """Whether the host can run the ExecutionEngine (asked of mlir-runner)."""
    mlir_runner_exe = lit.util.which("mlir-runner", config.llvm_tools_dir)
    if not mlir_runner_exe:
        return False
    try:
        mlir_runner_cmd = subprocess.Popen(
            [mlir_runner_exe, "--host-supports-" + feature_name],
            stdout=subprocess.PIPE,
        )
    except OSError:
        print("could not exec mlir-runner")
        return False
    mlir_runner_out = mlir_runner_cmd.stdout.read().decode("ascii")
    mlir_runner_cmd.wait()
    return "true" in mlir_runner_out


if config.enable_execution_engine and have_host_jit_feature_support("jit"):
    config.available_features.add("host-supports-jit")
