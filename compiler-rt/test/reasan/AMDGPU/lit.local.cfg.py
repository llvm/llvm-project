# Discover only tests for GPU frontends that are usable on this system.
config.suffixes = []
if "reasan-hip" in config.available_features:
    config.suffixes.append(".hip")
if "reasan-openmp-offload" in config.available_features:
    config.suffixes += [".c", ".cpp"]
if not config.suffixes:
    config.unsupported = True
else:
    config.parallelism_group = "gpu"
