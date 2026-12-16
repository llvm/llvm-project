# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Computes the list of projects that need to be tested from a diff.

Does some things, spits out a list of projects.
"""

from collections.abc import Set
import json
import pathlib
import platform
import sys

# This mapping lists out the dependencies for each project. These should be
# direct dependencies. The code will handle transitive dependencies. Some
# projects might have optional dependencies depending upon how they are built.
# The dependencies listed here should be the dependencies required for the
# configuration built/tested in the premerge CI.
PROJECT_DEPENDENCIES = {
    "llvm": set(),
    "clang": {"llvm"},
    "bolt": {"clang", "lld", "llvm"},
    "clang-tools-extra": {"clang", "llvm"},
    "compiler-rt": {"clang", "lld"},
    "cross-project-tests": {"clang", "lldb", "lld"},
    "libc": {"clang", "lld"},
    "openmp": {"clang", "lld"},
    "orc-rt": {"llvm"},
    "flang": {"llvm", "clang"},
    "flang-rt": {"flang"},
    "lldb": {"llvm", "clang"},
    "libclc": {"llvm", "clang"},
    "lld": {"llvm"},
    "mlir": {"clang", "llvm"},
    "polly": {"llvm"},
    "offload": {"clang", "lld", "flang"},
}

PROJECT_CHECK_TARGETS = {
    "clang-tools-extra": "check-clang-tools",
    "compiler-rt": "check-compiler-rt",
    "cross-project-tests": "check-cross-project",
    "libcxx": "check-cxx",
    "libcxxabi": "check-cxxabi",
    "libunwind": "check-unwind",
    "lldb": "check-lldb",
    "llvm": "check-llvm",
    "clang": "check-clang check-clang-python",
    "bolt": "check-bolt",
    "lld": "check-lld",
    "flang": "check-flang",
    "flang-rt": "check-flang-rt",
    "libc": "check-libc",
    "libclc": "check-libclc",
    "mlir": "check-mlir",
    "openmp": "openmp",  # Run only build in pre-merge
    "orc-rt": "check-orc-rt",
    "polly": "check-polly",
    "lit": "check-lit",
    "offload": "offload",  # Run only build in pre-merge
}

RUNTIMES = {
    "libcxx",
    "libcxxabi",
    "libunwind",
    "compiler-rt",
    "libc",
    "flang-rt",
    "libclc",
    "openmp",
    "offload",
    "orc-rt",
}

# This mapping describes the additional projects that should be tested when a
# specific project is touched. We enumerate them specifically rather than
# just invert the dependencies list to give more control over what exactly is
# tested.
DEPENDENTS_TO_TEST = {
    "libc-shared": {"llvm", "clang"},
    "llvm": {
        "bolt",
        "clang",
        "clang-tools-extra",
        "lld",
        "lldb",
        "mlir",
        "polly",
        "flang",
        "cross-project-tests",
    },
    "lld": {"bolt", "cross-project-tests"},
    "clang": {"clang-tools-extra", "cross-project-tests", "lldb"},
    "mlir": {"flang"},
    # Test everything if ci scripts are changed.
    ".ci": {
        project_name
        for project_name in PROJECT_CHECK_TARGETS
        if project_name not in RUNTIMES
    },
}

# This mapping describes runtimes that should be enabled for a specific project,
# but not necessarily run for testing. The only case of this currently is lldb
# which needs some runtimes enabled for tests.
DEPENDENT_RUNTIMES_TO_BUILD = {
    "flang": {"openmp"},
    "lldb": {"libcxx", "libcxxabi", "libunwind", "compiler-rt"},
}

# This mapping describes runtimes that should be tested when the key project is
# touched.
DEPENDENT_RUNTIMES_TO_TEST_NEEDS_RECONFIG = {
    "llvm": {"libcxx", "libcxxabi", "libunwind"},
    "clang": {"libcxx", "libcxxabi", "libunwind"},
    ".ci": {"libcxx", "libcxxabi", "libunwind"},
}
DEPENDENT_RUNTIMES_TO_TEST = {
    "clang": {"compiler-rt", "libc"},
    "clang-tools-extra": {"libc"},
    "libc": {"libc"},
    "libc-shared": {"libcxx", "libcxxabi", "libunwind"},
    "libclc": {"libclc"},
    "compiler-rt": {"compiler-rt"},
    "flang": {"flang-rt"},
    "flang-rt": {"flang-rt"},
    "openmp": {"openmp"},
    "orc-rt": {"orc-rt"},
    "offload": {"offload", "openmp"},
    ".ci": {
        runtime_name
        for runtime_name in PROJECT_CHECK_TARGETS
        if runtime_name in RUNTIMES
        and runtime_name not in DEPENDENT_RUNTIMES_TO_TEST_NEEDS_RECONFIG[".ci"]
    },
}

EXCLUDE_LINUX = {}

# Runtimes configured for cross-compilation using LLVM_RUNTIME_TARGETS.
# The same build may also use LLVM_ENABLE_RUNTIMES for other runtimes.
CROSS_COMPILATION_RUNTIMES = {
    "libclc",
}

EXCLUDE_WINDOWS = {
    "cross-project-tests",  # TODO(issues/132797): Tests are failing.
    "openmp",  # TODO(issues/132799): Does not detect perl installation.
    "libc",  # No Windows Support.
    "bolt",  # No Windows Support.
    "libcxx",
    "libcxxabi",
    "libunwind",
    "flang-rt",
    "offload",
}

# These are projects that we should test if the project itself is changed but
# where testing is not yet stable enough or is too expensive for it to be
# enabled on changes to dependencies.
EXCLUDE_DEPENDENTS_WINDOWS = {
    "flang",
    # TODO: Re-enable once Windows CI timings allow it (daemonized testing).
    "lldb",
}

EXCLUDE_MAC = {
    "bolt",
    "cross-project-tests",
    "flang",
    "flang-rt",
    "libc",
    "mlir",
    "openmp",
    "polly",
    "libcxx",
    "libcxxabi",
    "libunwind",
    "offload",
}

# These projects are still built on the self-hosted macOS runners, but their
# tests are temporarily skipped there.
EXCLUDE_CHECK_TARGETS_MAC = {
    "lldb",
    "libclc",
}

# Meta projects are projects that need explicit handling but do not reside
# in their own top level folder. To add a meta project, the start of the path
# for the metaproject should be mapped to the name of the project below.
# Multiple paths can map to the same metaproject.
META_PROJECTS = {
    ("*", "docs"): "docs",
    ("llvm", "utils", "gn"): "gn",
    (".github", "workflows", "premerge.yaml"): ".ci",
    ("third-party",): ".ci",
    ("llvm", "utils", "lit"): "lit",
    ("libc", "shared"): "libc-shared",
    ("libc", "src", "__support", "math"): "libc-shared",
}

# Projects that should run tests but cannot be explicitly built.
SKIP_BUILD_PROJECTS = ["lit", "libc-shared"]

# Projects that should not run any tests. These need to be metaprojects.
SKIP_PROJECTS = ["docs", "gn"]


def _add_dependencies(projects: Set[str], runtimes: Set[str]) -> Set[str]:
    projects_with_dependents = set(projects)
    current_projects_count = 0
    while current_projects_count != len(projects_with_dependents):
        current_projects_count = len(projects_with_dependents)
        for project in list(projects_with_dependents):
            if project in PROJECT_DEPENDENCIES:
                projects_with_dependents.update(PROJECT_DEPENDENCIES[project])
    for runtime in runtimes:
        if runtime in PROJECT_DEPENDENCIES:
            projects_with_dependents.update(PROJECT_DEPENDENCIES[runtime])
    return projects_with_dependents


def _exclude_projects(current_projects: Set[str], platform: str) -> Set[str]:
    if platform == "Linux":
        to_exclude = EXCLUDE_LINUX
    elif platform == "Windows":
        to_exclude = EXCLUDE_WINDOWS
    elif platform == "Darwin":
        to_exclude = EXCLUDE_MAC
    else:
        raise ValueError(f"Unexpected platform: {platform}")
    return current_projects.difference(to_exclude)


def _compute_projects_to_test(modified_projects: Set[str], platform: str) -> Set[str]:
    projects_to_test = set()
    for modified_project in modified_projects:
        if modified_project in RUNTIMES:
            continue
        # Skip all projects where we cannot run tests.
        if modified_project in PROJECT_CHECK_TARGETS:
            projects_to_test.add(modified_project)
        if modified_project not in DEPENDENTS_TO_TEST:
            continue
        for dependent_project in DEPENDENTS_TO_TEST[modified_project]:
            if (
                platform == "Windows"
                and dependent_project in EXCLUDE_DEPENDENTS_WINDOWS
            ):
                continue
            projects_to_test.add(dependent_project)
    projects_to_test = _exclude_projects(projects_to_test, platform)
    return projects_to_test


def _compute_projects_to_build(
    projects_to_test: Set[str], runtimes: Set[str]
) -> Set[str]:
    return _add_dependencies(projects_to_test, runtimes)


def _compute_project_check_targets(
    projects_to_test: Set[str], platform: str
) -> Set[str]:
    check_targets = set()
    for project_to_test in projects_to_test:
        if platform == "Darwin" and project_to_test in EXCLUDE_CHECK_TARGETS_MAC:
            continue
        if project_to_test in PROJECT_CHECK_TARGETS:
            check_targets.add(PROJECT_CHECK_TARGETS[project_to_test])
    # If we are testing mlir, but not clang, add 'check-clang-cir' which is a
    # subset of the full set of clang tests. Clang is a build dependency of
    # mlir because CIR depends on MLIR, but we don't want to test all of clang.
    if "mlir" in projects_to_test and "clang" not in projects_to_test:
        check_targets.add("check-clang-cir")
    return check_targets


def _compute_runtimes_to_test(modified_projects: Set[str], platform: str) -> Set[str]:
    runtimes_to_test = set()
    for modified_project in modified_projects:
        if modified_project in DEPENDENT_RUNTIMES_TO_TEST:
            runtimes_to_test.update(DEPENDENT_RUNTIMES_TO_TEST[modified_project])
    return _exclude_projects(runtimes_to_test, platform)


def _compute_runtimes_to_test_needs_reconfig(
    modified_projects: Set[str], platform: str
) -> Set[str]:
    runtimes_to_test = set()
    for modified_project in modified_projects:
        if modified_project in DEPENDENT_RUNTIMES_TO_TEST_NEEDS_RECONFIG:
            runtimes_to_test.update(
                DEPENDENT_RUNTIMES_TO_TEST_NEEDS_RECONFIG[modified_project]
            )
    return _exclude_projects(runtimes_to_test, platform)


def _compute_runtimes_to_build(
    runtimes_to_test: Set[str], modified_projects: Set[str], platform: str
) -> Set[str]:
    runtimes_to_build = set(runtimes_to_test)
    for modified_project in modified_projects:
        if modified_project in DEPENDENT_RUNTIMES_TO_BUILD:
            runtimes_to_build.update(DEPENDENT_RUNTIMES_TO_BUILD[modified_project])
    runtimes_to_build = _exclude_projects(runtimes_to_build, platform)
    runtimes_to_build -= CROSS_COMPILATION_RUNTIMES
    return runtimes_to_build


def _path_matches(matcher: tuple[str], file_path: tuple[str]) -> bool:
    if len(file_path) < len(matcher):
        return False
    for match_part, file_part in zip(matcher, file_path):
        if match_part == "*" or file_part == "*":
            continue
        if match_part != file_part:
            return False
    return True


def _get_modified_projects_for_file(modified_file: str) -> Set[str]:
    modified_projects = set()
    path_parts = pathlib.Path(modified_file).parts
    for meta_project_files in META_PROJECTS.keys():
        if _path_matches(meta_project_files, path_parts):
            meta_project = META_PROJECTS[meta_project_files]
            if meta_project in SKIP_PROJECTS:
                return set()
            modified_projects.add(meta_project)
    modified_projects.add(pathlib.Path(modified_file).parts[0])
    return modified_projects


def _get_modified_projects(
    modified_files: list[str], *, include_tests: bool = True
) -> Set[str]:
    modified_projects = set()
    for modified_file in modified_files:
        path_parts = pathlib.Path(modified_file).parts
        if (
            not include_tests
            and len(path_parts) > 1
            and path_parts[0] in PROJECT_CHECK_TARGETS
            and path_parts[0] not in RUNTIMES
            and path_parts[1] in ("test", "unittests")
        ):
            continue
        modified_projects.update(_get_modified_projects_for_file(modified_file))
    return modified_projects


def get_env_variables(modified_files: list[str], platform: str) -> Set[str]:
    # Project test changes require the project's own checks, but do not affect
    # dependents. Keep runtime changes here: runtime testing is selected via
    # the runtime mappings below rather than projects_to_test.
    modified_projects = _get_modified_projects(modified_files)
    modified_projects_with_dependents = _get_modified_projects(
        modified_files, include_tests=False
    )
    projects_to_test = _compute_projects_to_test(
        modified_projects_with_dependents, platform
    )
    projects_to_test.update(
        _exclude_projects(
            (modified_projects & PROJECT_CHECK_TARGETS.keys()) - RUNTIMES, platform
        )
    )
    runtimes_to_test = _compute_runtimes_to_test(
        modified_projects_with_dependents, platform
    )
    runtimes_to_test_needs_reconfig = _compute_runtimes_to_test_needs_reconfig(
        modified_projects_with_dependents, platform
    )
    runtimes_to_build = _compute_runtimes_to_build(
        runtimes_to_test | runtimes_to_test_needs_reconfig, modified_projects, platform
    )
    cross_runtimes_to_test = runtimes_to_test & CROSS_COMPILATION_RUNTIMES
    projects_to_build = _compute_projects_to_build(
        projects_to_test, runtimes_to_build | cross_runtimes_to_test
    )
    projects_check_targets = _compute_project_check_targets(projects_to_test, platform)
    runtimes_check_targets = _compute_project_check_targets(runtimes_to_test, platform)
    runtimes_check_targets_needs_reconfig = _compute_project_check_targets(
        runtimes_to_test_needs_reconfig, platform
    )

    # Remove any metaprojects from the list of projects to build.
    for project in SKIP_BUILD_PROJECTS:
        projects_to_build.discard(project)

    # We use a semicolon to separate the projects/runtimes as they get passed
    # to the CMake invocation and thus we need to use the CMake list separator
    # (;). We use spaces to separate the check targets as they end up getting
    # passed to ninja.
    return {
        "projects_to_build": ";".join(sorted(projects_to_build)),
        "project_check_targets": " ".join(sorted(projects_check_targets)),
        "runtimes_to_build": ";".join(sorted(runtimes_to_build)),
        "runtimes_check_targets": " ".join(sorted(runtimes_check_targets)),
        "runtimes_check_targets_needs_reconfig": " ".join(
            sorted(runtimes_check_targets_needs_reconfig)
        ),
    }


if __name__ == "__main__":
    current_platform = platform.system()
    if len(sys.argv) == 2:
        current_platform = sys.argv[1]
    changed_files = [line.strip() for line in sys.stdin.readlines()]
    env_variables = get_env_variables(changed_files, current_platform)
    print(json.dumps(env_variables))
