# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""LLVM libc starlark rules for building individual functions."""

load("@bazel_skylib//lib:paths.bzl", "paths")
load("@bazel_skylib//lib:selects.bzl", "selects")
load("@rules_cc//cc:defs.bzl", "cc_library")
load(":libc_configure_options.bzl", "LIBC_CONFIGURE_OPTIONS")
load(":libc_namespace.bzl", "LIBC_NAMESPACE")
load(":platforms.bzl", "PLATFORM_CPU_X86_64")

def libc_common_copts():
    root_label = Label(":libc")
    libc_include_path = paths.join(root_label.workspace_root, root_label.package)
    return [
        "-I" + libc_include_path,
        "-I" + paths.join(libc_include_path, "include"),
        "-DLIBC_NAMESPACE=" + LIBC_NAMESPACE,
    ] + select({
        Label(":full_build"): [
            "-DLIBC_FULL_BUILD",
            "-ffreestanding",
            "-fno-asynchronous-unwind-tables",
            "-fno-exceptions",
            "-fno-rtti",
            "-fno-unwind-tables",
            "-nostdinc++",
            "-nostdlib",
            "-nostdlib++",
            # This is a clang-only option. To support gcc, we should use
            # -nostdinc and pass in compiler builtin headers separately.
            "-nostdlibinc",
        ],
        "//conditions:default": [],
    })

def libc_common_deps():
    return select({
        Label(":full_build"): [
            # This is too broad. Really, we should have every public header
            # accessible as a distinct cc_library target. However, the glob
            # here is convenient for keeping Bazel rules in sync with CMake.
            "//libc/include:public_headers",
            "//libc/include:public_headers_deps",
        ],
        "//conditions:default": [],
    }) + select({
        Label(":full_build_linux"): [
            "@linux_uapi//:linux_uapi_headers",
        ],
        "//conditions:default": [],
    })

def libc_release_copts():
    copts = [
        "-DLIBC_COPT_PUBLIC_PACKAGING",
        # This is used to explicitly give public symbols "default" visibility.
        # See src/__support/common.h for more information.
        "-DLLVM_LIBC_FUNCTION_ATTR='[[gnu::visibility(\"default\")]]'",
        # All other libc sources need to be compiled with "hidden" visibility.
        "-fvisibility=hidden",
        "-O3",
        "-fno-builtin",
        "-fno-lax-vector-conversions",
        "-ftrivial-auto-var-init=pattern",
        "-fno-omit-frame-pointer",
        "-fstack-protector-strong",
    ]

    platform_copts = selects.with_or({
        PLATFORM_CPU_X86_64: ["-mno-omit-leaf-frame-pointer"],
        "//conditions:default": [],
    })
    return copts + platform_copts

# LLVM libc's Darwin backend is arm64-only (src/__support/OSUtil/darwin/
# syscall.h #errors "Unsupported architecture" otherwise), so on an Intel Mac
# every target that reaches __support_osutil_io fails to compile. Mark them
# incompatible there so `bazel build //...` skips them instead of failing.
LIBC_INCOMPATIBLE_WITH_MACOS_X86_64 = select({
    Label(":macos_x86_64"): ["@platforms//:incompatible"],
    "//conditions:default": [],
})

def _libc_library(
        name,
        deps = [],
        copts = [],
        target_compatible_with = [],
        full_build_only = False,
        **kwargs):
    """Internal macro to serve as a base for all other libc library rules.

    Args:
      name: Target name.
      deps: cc_library deps.
      copts: copts for cc_library, only allowed if full_build_only is True.
      target_compatible_with: target_compatible_with for the cc_library rule.
      full_build_only: Whether this target is only used in full-build mode.
      **kwargs: All other attributes relevant for the cc_library rule.
    """

    for attr in ["local_defines"]:
        if attr in kwargs:
            fail("disallowed attribute: '{}' in rule: '{}'".format(attr, name))

    # Allow copts if the target is only for full-builds. Startup or threading
    # code necessitate copts, but LLVM-libc's build rules should prefer to
    # avoid copts when possible as per-file-copts are not compatible with
    # libc_release_library's method of aggregating sources into one cc_library.
    if copts and not full_build_only:
        fail("copts disallowed in overlay-compatible rule: '{}'".format(name))

    if full_build_only:
        target_compatible_with = target_compatible_with + select({
            Label(":full_build"): [],
            "//conditions:default": ["@platforms//:incompatible"],
        })

    # The Darwin backend only supports arm64; see the macos_x86_64 setting.
    target_compatible_with = target_compatible_with + LIBC_INCOMPATIBLE_WITH_MACOS_X86_64

    cc_library(
        name = name,
        copts = libc_common_copts() + copts,
        local_defines = LIBC_CONFIGURE_OPTIONS,
        deps = deps + libc_common_deps(),
        linkstatic = True,
        target_compatible_with = target_compatible_with,
        **kwargs
    )

# A convenience function which should be used to list all libc support libraries.
# Any library which does not define a public function should be listed with
# libc_support_library.
def libc_support_library(name, **kwargs):
    _libc_library(name = name, **kwargs)

def libc_startup_library(name, **kwargs):
    """Add target for a libc startup library.

    Args:
      name: Target name.
      **kwargs: Other attributes relevant for a cc_library.
    """

    _libc_library(
        name = name,
        full_build_only = True,
        copts = [
            "-ffreestanding",
            "-fno-builtin",
            "-fno-omit-frame-pointer",
            "-fno-stack-protector",
        ],
        **kwargs
    )

def libc_function(name, **kwargs):
    """Add target for a libc function.

    This macro creates an internal cc_library that can be used to test this
    function.

    Args:
      name: Target name. Typically the name of the function this target is for.
      **kwargs: Other attributes relevant for a cc_library. For example, deps.
    """

    # Builds "internal" library with a function, exposed as a C++ function in
    # the "LIBC_NAMESPACE" namespace. This allows us to test the function in the
    # presence of another libc.
    _libc_library(name = name, **kwargs)

LibcLibraryInfo = provider(
    "All source files and textual headers for building a particular library.",
    fields = ["srcs", "textual_hdrs"],
)

def _get_libc_info_aspect_impl(
        target,  # @unused
        ctx):
    maybe_srcs = getattr(ctx.rule.attr, "srcs", [])
    maybe_hdrs = getattr(ctx.rule.attr, "hdrs", [])
    maybe_textual_hdrs = getattr(ctx.rule.attr, "textual_hdrs", [])
    maybe_deps = getattr(ctx.rule.attr, "deps", [])
    return LibcLibraryInfo(
        srcs = depset(
            transitive = [
                dep[LibcLibraryInfo].srcs
                for dep in maybe_deps
                if LibcLibraryInfo in dep
            ] + [
                src.files
                for src in maybe_srcs + maybe_hdrs
            ],
        ),
        textual_hdrs = depset(
            transitive = [
                dep[LibcLibraryInfo].textual_hdrs
                for dep in maybe_deps
                if LibcLibraryInfo in dep
            ] + [
                hdr.files
                for hdr in maybe_textual_hdrs
            ],
        ),
    )

_get_libc_info_aspect = aspect(
    implementation = _get_libc_info_aspect_impl,
    attr_aspects = ["deps"],
)

def _libc_srcs_filegroup_impl(ctx):
    srcs = depset(transitive = [
        fn[LibcLibraryInfo].srcs
        for fn in ctx.attr.libs
    ])
    if ctx.attr.enforce_headers_only:
        paths = [f.short_path for f in srcs.to_list() if f.extension != "h"]
        if paths:
            fail("Unexpected non-header files: {}".format(paths))
    return DefaultInfo(files = srcs)

_libc_srcs_filegroup = rule(
    doc = "Returns all sources for building the specified libraries.",
    implementation = _libc_srcs_filegroup_impl,
    attrs = {
        "libs": attr.label_list(
            mandatory = True,
            aspects = [_get_libc_info_aspect],
        ),
        "enforce_headers_only": attr.bool(default = False),
    },
)

def _libc_textual_hdrs_filegroup_impl(ctx):
    return DefaultInfo(
        files = depset(transitive = [
            fn[LibcLibraryInfo].textual_hdrs
            for fn in ctx.attr.libs
        ]),
    )

_libc_textual_hdrs_filegroup = rule(
    doc = "Returns all textual headers for compiling the specified libraries.",
    implementation = _libc_textual_hdrs_filegroup_impl,
    attrs = {
        "libs": attr.label_list(
            mandatory = True,
            aspects = [_get_libc_info_aspect],
        ),
    },
)

def libc_release_library(
        name,
        libc_functions,
        weak_symbols = [],
        srcs = [],
        **kwargs):
    """Create the release version of a libc library.

    Args:
        name: Name of the cc_library target.
        libc_functions: List of functions to include in the library. They should be
            created by libc_function macro.
        weak_symbols: List of function names that should be marked as weak symbols.
        srcs: Additional sources for the cc_library.
        **kwargs: Other arguments relevant to cc_library.
    """

    _libc_srcs_filegroup(
        name = name + "_srcs",
        libs = libc_functions,
    )

    _libc_textual_hdrs_filegroup(
        name = name + "_textual_hdrs",
        libs = libc_functions,
    )
    cc_library(
        name = name + "_textual_hdr_library",
        textual_hdrs = [":" + name + "_textual_hdrs"],
    )

    weak_attributes = [
        "LLVM_LIBC_FUNCTION_ATTR_" + name + "='LLVM_LIBC_EMPTY, [[gnu::weak]]'"
        for name in weak_symbols
    ]
    cc_library(
        name = name,
        srcs = [":" + name + "_srcs"] + srcs,
        copts = libc_common_copts() + libc_release_copts(),
        local_defines = weak_attributes + LIBC_CONFIGURE_OPTIONS,
        deps = [
            ":" + name + "_textual_hdr_library",
        ] + libc_common_deps(),
        **kwargs
    )

def libc_header_library(name, hdrs, deps = [], **kwargs):
    """Creates a header-only library to share libc functionality.

    Args:
      name: Name of the cc_library target.
      hdrs: List of headers to be shared.
      deps: The list of libc_support_library dependencies if any.
      **kwargs: All other attributes relevant for the cc_library rule.
    """

    _libc_srcs_filegroup(
        name = name + "_hdr_deps",
        libs = deps,
        enforce_headers_only = True,
    )

    _libc_textual_hdrs_filegroup(
        name = name + "_textual_hdrs",
        libs = deps,
    )
    cc_library(
        name = name + "_textual_hdr_library",
        textual_hdrs = [":" + name + "_textual_hdrs"],
    )
    cc_library(
        name = name,
        hdrs = hdrs,
        # We put _hdr_deps in srcs, as they are not a part of this cc_library
        # interface, but instead are used to implement shared headers.
        srcs = [":" + name + "_hdr_deps"],
        deps = [":" + name + "_textual_hdr_library"] + libc_common_deps(),
        # copts don't really matter, since it's a header-only library, but we
        # need proper -I flags for header validation, which are specified in
        # libc_common_copts().
        copts = libc_common_copts(),
        **kwargs
    )

    # Also generate a filegroup that contains _all_ of the headers for use in
    # systems like Carbon's where runtime sources are shipped outside of Bazel.
    _libc_srcs_filegroup(
        name = name + "_hdrs",
        libs = [":" + name],
        enforce_headers_only = True,
    )

LibcHdrgenSpecInfo = provider(
    "Information required to build a libc header with hdrgen.",
    fields = [
        # The install path of the generated header, e.g. "sys/mman.h".
        "install_path",
        # The yaml File object to pass to hdrgen.
        "yaml_template",
        # An optional .h.def File object to pass to hdrgen.
        "def_template",
        # Whether this is a proxy header.
        "proxy",
        # Additional sources required by hdrgen, as a depset of File objects.
        "other_srcs",
    ],
)

def _libc_hdrgen_spec_impl(ctx):
    other_srcs = depset(
        transitive = [target.files for target in ctx.attr.other_srcs],
    )
    return [
        LibcHdrgenSpecInfo(
            install_path = ctx.attr.install_path,
            yaml_template = ctx.file.yaml_template,
            def_template = ctx.file.def_template,
            other_srcs = other_srcs,
            proxy = ctx.attr.proxy,
        ),
    ]

libc_hdrgen_spec = rule(
    doc = "Describes a libc header to be generated by hdrgen.",
    implementation = _libc_hdrgen_spec_impl,
    attrs = {
        "install_path": attr.string(
            doc = "The install path of the generated header (e.g. sys/mman.h).",
            mandatory = True,
        ),
        "yaml_template": attr.label(
            doc = "The .yaml file to pass to hdrgen.",
            mandatory = True,
            allow_single_file = [".yaml"],
        ),
        "def_template": attr.label(
            doc = "An optional .h.def file to pass to hdrgen.",
            allow_single_file = [".def"],
        ),
        "other_srcs": attr.label_list(
            doc = "Additional sources required by hdrgen.",
            allow_files = True,
        ),
        "proxy": attr.bool(
            doc = "Whether this is a proxy header.",
            default = False,
        ),
    },
    provides = [LibcHdrgenSpecInfo],
)

def _libc_generated_headers_impl(ctx):
    if not ctx.attr.output_dir:
        fail("output_dir must be provided")

    # The entrypoint list can be long, so pass it to every hdrgen invocation
    # via a single file. hdrgen supports `@file` argument expansion.
    entrypoints_rsp = ctx.actions.declare_file(ctx.label.name + ".entrypoints.rsp")
    ctx.actions.write(
        output = entrypoints_rsp,
        content = "".join([
            "--entry-point={}\n".format(e)
            for e in ctx.attr.entrypoints
        ]),
    )

    outs = []
    for hdr_spec in ctx.attr.specs:
        info = hdr_spec[LibcHdrgenSpecInfo]
        out = ctx.actions.declare_file(
            paths.join(ctx.attr.output_dir, info.install_path),
        )
        outs.append(out)

        input_files = [
            info.yaml_template,
            entrypoints_rsp,
        ]
        if info.def_template:
            input_files.append(info.def_template)
        inputs = depset(input_files, transitive = [info.other_srcs])

        args = ctx.actions.args()
        args.add(info.yaml_template)
        args.add("-o", out)
        if info.proxy:
            args.add("--proxy")
        args.add(entrypoints_rsp, format = "@%s")

        ctx.actions.run(
            executable = ctx.executable._hdrgen,
            arguments = [args],
            inputs = inputs,
            outputs = [out],
            mnemonic = "LibcHdrGen",
            progress_message = "Generating libc header %{output}",
        )

    return [DefaultInfo(
        files = depset(outs),
        # Provide runfiles so that tests can inspect the output files.
        runfiles = ctx.runfiles(files = outs),
    )]

libc_generated_headers = rule(
    doc = """Generates libc headers from libc_hdrgen_spec targets.""",
    implementation = _libc_generated_headers_impl,
    attrs = {
        "specs": attr.label_list(
            doc = "The libc_hdrgen_spec targets of the headers to generate.",
            mandatory = True,
            providers = [LibcHdrgenSpecInfo],
        ),
        "entrypoints": attr.string_list(
            doc = """Entrypoints that the headers should provide.

            See hdrgen's --entrypoints= argument. If left unset,
            the generated headers will contain all entrypoints.
            """,
        ),
        "output_dir": attr.string(
            doc = """Package-relative directory to write the headers into.

            Each header is staged to <output_dir>/<install_path>
            according to the install_path in the libc_hdrgen_spec.
            """,
            mandatory = True,
        ),
        "_hdrgen": attr.label(
            default = "//libc:hdrgen",
            executable = True,
            cfg = "exec",
        ),
    },
)

def libc_header_info(
        name,
        has_def_template = False,
        proxy = False,
        other_srcs = []):
    return struct(
        target_name = "{}_h".format(name.replace("/", "_")),
        spec_name = "{}_hdrgen_spec".format(name.replace("/", "_")),
        install_path = "{}.h".format(name),
        yaml_template = "{}.yaml".format(name),
        def_template = "{}.h.def".format(name) if has_def_template else None,
        proxy = proxy,
        other_srcs = other_srcs,
    )

def libc_math_function(
        name,
        additional_deps = None):
    """Add a target for a math function.

    Args:
      name: The name of the function.
      additional_deps: Other deps like helper cc_library targets used by the
                       math function.
    """
    additional_deps = additional_deps or []

    #TODO(michaelrj): Fix the floating point dependencies
    OLD_FPUTIL_DEPS = [
        "//libc/src/__support:math_extras",
        "//libc/src/__support/FPUtil:basic_operations",
        "//libc/src/__support/FPUtil:division_and_remainder_operations",
        "//libc/src/__support/FPUtil:except_value_utils",
        "//libc/src/__support/FPUtil:fenv_impl",
        "//libc/src/__support/FPUtil:fp_bits",
        "//libc/src/__support/FPUtil:hypot",
        "//libc/src/__support/FPUtil:manipulation_functions",
        "//libc/src/__support/FPUtil:nearest_integer_operations",
        "//libc/src/__support/FPUtil:normal_float",
    ]
    libc_function(
        name = name,
        srcs = ["//libc/src/math:generic/{}.cpp".format(name)],
        hdrs = ["//libc/src/math:{}.h".format(name)],
        deps = [
            "//libc/src/__support:common",
            "//libc/src/__support/macros:config",
            "//libc/src/__support/macros/properties:types",
        ] + OLD_FPUTIL_DEPS + additional_deps,
    )
