config.name = "REASAN" + config.name_suffix
config.test_source_root = os.path.dirname(__file__)
config.suffixes = [".c"]
config.excludes = ["Inputs"]

default_reasan_opts = "verbosity=1"
config.environment["REASAN_OPTIONS"] = default_reasan_opts
config.substitutions.append(
    ("%env_reasan_opts=", "env REASAN_OPTIONS=" + default_reasan_opts + ":")
)


def build_invocation(compile_flags):
    return " " + " ".join([config.clang] + compile_flags) + " "


target_cflags = [config.target_cflags]
config.substitutions.append(("%clang ", build_invocation(target_cflags)))
config.substitutions.append(
    ("%clang_reasan ", build_invocation(target_cflags + ["-fsanitize=readdress"]))
)

if config.target_os != "Linux" or config.target_arch not in ["x86_64", "aarch64"]:
    config.unsupported = True

if "reasan" in config.gpu_runtimes:
    if "hip" in config.available_features:
        config.available_features.add("reasan-hip")
    if "openmp-offload" in config.available_features:
        config.available_features.add("reasan-openmp-offload")


def add_reasan_substitution(name, base):
    for pattern, replacement in config.substitutions:
        if pattern == base:
            config.substitutions.append(
                (name, replacement.rstrip() + " -fsanitize=readdress ")
            )
            return
    lit_config.fatal("Missing substitution %r" % base)


if "reasan-hip" in config.available_features:
    add_reasan_substitution("%clang_hip_reasan ", "%clang_hip ")
if "reasan-openmp-offload" in config.available_features:
    add_reasan_substitution("%clang_omp_offload_reasan ", "%clang_omp_offload ")

if config.reasan_global_support:
    config.available_features.add("reasan-globals")
