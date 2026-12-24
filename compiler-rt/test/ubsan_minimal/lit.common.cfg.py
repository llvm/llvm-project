# -*- Python -*-

import os


def get_required_attr(config, attr_name):
    attr_value = getattr(config, attr_name, None)
    if attr_value is None:
        lit_config.fatal(
            "No attribute %r in test configuration! You may need to run "
            "tests from your build directory or add this attribute "
            "to lit.site.cfg.py " % attr_name
        )
    return attr_value


# Setup source root.
config.test_source_root = os.path.dirname(__file__)
config.name = "UBSan-Minimal" + config.name_suffix


def build_invocation(compile_flags):
    return " " + " ".join([config.clang] + compile_flags) + " "


target_cflags = [get_required_attr(config, "target_cflags")]
clang_ubsan_cflags = ["-fsanitize-minimal-runtime"] + target_cflags
clang_ubsan_cxxflags = config.cxx_mode_flags + clang_ubsan_cflags

# Check that the host supports UndefinedBehaviorSanitizerMinimal tests
if config.target_os not in [
    "Linux",
    "FreeBSD",
    "NetBSD",
    "Darwin",
    "OpenBSD",
    "SunOS",
]:  # TODO: Windows
    config.unsupported = True

if "spirv" in config.target_arch and not config.unsupported:
    # Link the ubsan_minimal runtime as builtin bitcode; the driver does not
    # link compiler-rt sanitizer runtimes for spirv yet.
    ubsan_minimal_bitcode_library = os.path.join(
        config.compiler_rt_libdir,
        "libclang_rt.ubsan_minimal%s.bc" % config.target_suffix,
    )
    if not os.path.exists(ubsan_minimal_bitcode_library):
        lit_config.fatal(
            "ubsan_minimal bitcode library not found: %s"
            % ubsan_minimal_bitcode_library
        )
    link_bitcode_flags = [
        "-Xclang",
        "-mlink-builtin-bitcode",
        "-Xclang",
        ubsan_minimal_bitcode_library,
    ]
    clang_ubsan_cflags += link_bitcode_flags
    clang_ubsan_cxxflags += link_bitcode_flags

# Define %clang_min_runtime and %clangxx_min_runtime substitutions to use in test RUN lines.
config.substitutions.append(
    ("%clang_min_runtime ", build_invocation(clang_ubsan_cflags))
)
config.substitutions.append(
    ("%clangxx_min_runtime ", build_invocation(clang_ubsan_cxxflags))
)

# Default test suffixes.
config.suffixes = [".c", ".cpp"]

if config.test_cfi:
    config.available_features.add("cfi")

# Don't target x86_64h if the test machine can't execute x86_64h binaries.
if "-arch x86_64h" in target_cflags and "x86_64h" not in config.available_features:
    config.unsupported = True
