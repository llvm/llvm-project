if config.target_os not in ["Darwin", "FreeBSD", "Linux", "NetBSD"]:
    config.unsupported = True
# Work around "Cannot represent a difference across sections"
if config.target_arch == "powerpc64":
    config.unsupported = True
# PA-RISC function pointers are function descriptors, and the check reads the
# signature in front of the descriptor instead of the code.
if config.target_arch == "hppa":
    config.unsupported = True
# Work around "library ... not found: needed by main executable" in qemu.
if config.android and config.target_arch not in ["x86", "x86_64"]:
    config.unsupported = True
