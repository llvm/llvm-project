# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tests for compute_projects.py"""

import unittest

import compute_projects


class TestComputeProjects(unittest.TestCase):
    def test_project_tests_only(self):
        cases = {
            "mlir": ("clang;llvm;mlir", "check-clang-cir check-mlir", ""),
            "clang": ("clang;llvm", "check-clang check-clang-python", ""),
            "lld": ("lld;llvm", "check-lld", ""),
            "clang-tools-extra": (
                "clang;clang-tools-extra;llvm",
                "check-clang-tools",
                "",
            ),
            "flang": ("clang;flang;lld;llvm", "check-flang", "openmp"),
            "lldb": (
                "clang;lld;lldb;llvm",
                "check-lldb",
                "compiler-rt;libcxx;libcxxabi;libunwind",
            ),
        }
        for project, (build, checks, runtimes) in cases.items():
            for directory in ("test", "unittests"):
                with self.subTest(project=project, directory=directory):
                    self.assertEqual(
                        compute_projects.get_env_variables(
                            [
                                f"{project}/{directory}/CMakeLists.txt",
                                f"{project}/docs/index.rst",
                            ],
                            "Linux",
                        ),
                        {
                            "projects_to_build": build,
                            "project_check_targets": checks,
                            "runtimes_to_build": runtimes,
                            "runtimes_check_targets": "",
                            "runtimes_check_targets_needs_reconfig": "",
                        },
                    )

    def test_project_tests_platform_exclusions(self):
        cases = [
            ("Windows", "mlir", "clang;llvm;mlir", "check-clang-cir check-mlir", ""),
            ("Windows", "flang", "clang;flang;llvm", "check-flang", ""),
            ("Windows", "lldb", "clang;lld;lldb;llvm", "check-lldb", "compiler-rt"),
            ("Darwin", "mlir", "", "", ""),
            ("Darwin", "flang", "", "", ""),
            ("Darwin", "lldb", "clang;lld;lldb;llvm", "", "compiler-rt"),
        ]
        for platform, project, build, checks, runtimes in cases:
            with self.subTest(platform=platform, project=project):
                self.assertEqual(
                    compute_projects.get_env_variables(
                        [f"{project}/test/CMakeLists.txt"], platform
                    ),
                    {
                        "projects_to_build": build,
                        "project_check_targets": checks,
                        "runtimes_to_build": runtimes,
                        "runtimes_check_targets": "",
                        "runtimes_check_targets_needs_reconfig": "",
                    },
                )

    def test_project_tests_with_source_changes(self):
        for project in ("mlir", "clang", "lld", "clang-tools-extra", "flang", "lldb"):
            for platform in ("Linux", "Windows", "Darwin"):
                for source_file in (
                    f"{project}/CMakeLists.txt",
                    ".ci/compute_projects.py",
                ):
                    with self.subTest(
                        project=project, platform=platform, source=source_file
                    ):
                        self.assertEqual(
                            compute_projects.get_env_variables(
                                [f"{project}/test/CMakeLists.txt", source_file],
                                platform,
                            ),
                            compute_projects.get_env_variables(
                                [f"{project}/CMakeLists.txt", source_file], platform
                            ),
                        )

    def test_runtime_tests_unchanged(self):
        for runtime in compute_projects.RUNTIMES:
            for platform in ("Linux", "Windows", "Darwin"):
                with self.subTest(runtime=runtime, platform=platform):
                    self.assertEqual(
                        compute_projects.get_env_variables(
                            [f"{runtime}/test/CMakeLists.txt"], platform
                        ),
                        compute_projects.get_env_variables(
                            [f"{runtime}/CMakeLists.txt"], platform
                        ),
                    )

    def test_llvm_tests_only(self):
        for platform in ("Linux", "Windows", "Darwin"):
            for test_file in (
                "llvm/test/Transforms/InstCombine/add.ll",
                "llvm/test/CMakeLists.txt",
                "llvm/unittests/ADT/SmallVectorTest.cpp",
                "llvm/unittests/CMakeLists.txt",
            ):
                for docs in ([], ["llvm/docs/TestingGuide.rst"]):
                    files = [test_file] + docs
                    with self.subTest(platform=platform, files=files):
                        self.assertEqual(
                            compute_projects.get_env_variables(files, platform),
                            {
                                "projects_to_build": "llvm",
                                "project_check_targets": "check-llvm",
                                "runtimes_to_build": "",
                                "runtimes_check_targets": "",
                                "runtimes_check_targets_needs_reconfig": "",
                            },
                        )

    def test_llvm_tests_with_other_changes(self):
        for platform in ("Linux", "Windows", "Darwin"):
            for other_file in (
                "llvm/lib/IR/Verifier.cpp",
                "llvm/include/llvm/IR/Verifier.h",
                "llvm/CMakeLists.txt",
                "llvm/utils/lit/lit/main.py",
                "clang/lib/AST/ASTContext.cpp",
                ".ci/compute_projects.py",
            ):
                with self.subTest(platform=platform, other_file=other_file):
                    expected = compute_projects.get_env_variables(
                        [other_file], platform
                    )
                    check_targets = set(expected["project_check_targets"].split())
                    check_targets.add("check-llvm")
                    expected["project_check_targets"] = " ".join(sorted(check_targets))
                    self.assertEqual(
                        compute_projects.get_env_variables(
                            [
                                "llvm/test/Assembler/basic.ll",
                                "llvm/unittests/ADT/SmallVectorTest.cpp",
                                other_file,
                            ],
                            platform,
                        ),
                        expected,
                    )

    def test_llvm(self):
        env_variables = compute_projects.get_env_variables(
            ["llvm/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "bolt;clang;clang-tools-extra;cross-project-tests;flang;lld;lldb;llvm;mlir;polly",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-bolt check-clang check-clang-python check-clang-tools check-cross-project check-flang check-lld check-lldb check-llvm check-mlir check-polly",
        )
        self.assertEqual(
            env_variables["runtimes_to_build"],
            "libcxx;libcxxabi;libunwind",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "check-cxx check-cxxabi check-unwind",
        )

    def test_llvm_windows(self):
        env_variables = compute_projects.get_env_variables(
            ["llvm/CMakeLists.txt"], "Windows"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "clang;clang-tools-extra;lld;llvm;mlir;polly",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang check-clang-python check-clang-tools check-lld check-llvm check-mlir check-polly",
        )
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "",
        )

    def test_llvm_mac(self):
        env_variables = compute_projects.get_env_variables(
            ["llvm/CMakeLists.txt"], "Darwin"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "clang;clang-tools-extra;lld;lldb;llvm",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang check-clang-python check-clang-tools check-lld check-llvm",
        )
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "",
        )

    def test_mlir_mac(self):
        env_variables = compute_projects.get_env_variables(
            ["mlir/CMakeLists.txt"], "Darwin"
        )
        self.assertEqual(env_variables["projects_to_build"], "")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_cir_windows(self):
        env_variables = compute_projects.get_env_variables(
            ["clang/lib/CIR/CMakeLists.txt"], "Windows"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "clang;clang-tools-extra;lld;llvm",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang check-clang-python check-clang-tools",
        )
        self.assertEqual(env_variables["runtimes_to_build"], "compiler-rt")
        self.assertEqual(env_variables["runtimes_check_targets"], "check-compiler-rt")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_cir_mac(self):
        env_variables = compute_projects.get_env_variables(
            ["clang/lib/CIR/CMakeLists.txt"], "Darwin"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "clang;clang-tools-extra;lld;lldb;llvm",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang check-clang-python check-clang-tools",
        )
        self.assertEqual(env_variables["runtimes_to_build"], "compiler-rt")
        self.assertEqual(env_variables["runtimes_check_targets"], "check-compiler-rt")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_lldb_mac(self):
        env_variables = compute_projects.get_env_variables(
            ["lldb/CMakeLists.txt"], "Darwin"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;lld;lldb;llvm")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "compiler-rt")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_libclc_mac(self):
        env_variables = compute_projects.get_env_variables(
            ["libclc/CMakeLists.txt"], "Darwin"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;llvm")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_clang(self):
        env_variables = compute_projects.get_env_variables(
            ["clang/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "clang;clang-tools-extra;cross-project-tests;lld;lldb;llvm",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang check-clang-python check-clang-tools check-cross-project check-lldb",
        )
        self.assertEqual(
            env_variables["runtimes_to_build"],
            "compiler-rt;libc;libcxx;libcxxabi;libunwind",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "check-compiler-rt check-libc",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "check-cxx check-cxxabi check-unwind",
        )

    def test_clang_windows(self):
        env_variables = compute_projects.get_env_variables(
            ["clang/CMakeLists.txt"], "Windows"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "clang;clang-tools-extra;lld;llvm",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang check-clang-python check-clang-tools",
        )
        self.assertEqual(env_variables["runtimes_to_build"], "compiler-rt")
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "check-compiler-rt",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "",
        )

    def test_compiler_rt(self):
        env_variables = compute_projects.get_env_variables(
            ["compiler-rt/lib/asan/asan_allocator.cpp"], "Linux"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "clang;lld",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "",
        )
        self.assertEqual(env_variables["runtimes_to_build"], "compiler-rt")
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "check-compiler-rt",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "",
        )

    def test_orc_rt(self):
        env_variables = compute_projects.get_env_variables(
            ["orc-rt/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "llvm")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "orc-rt")
        self.assertEqual(env_variables["runtimes_check_targets"], "check-orc-rt")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_bolt(self):
        env_variables = compute_projects.get_env_variables(
            ["bolt/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "bolt;clang;lld;llvm")
        self.assertEqual(env_variables["project_check_targets"], "check-bolt")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_lldb(self):
        env_variables = compute_projects.get_env_variables(
            ["lldb/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;lldb;llvm")
        self.assertEqual(env_variables["project_check_targets"], "check-lldb")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_mlir(self):
        env_variables = compute_projects.get_env_variables(
            ["mlir/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;flang;llvm;mlir")
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang-cir check-flang check-mlir",
        )
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_mlir_windows(self):
        env_variables = compute_projects.get_env_variables(
            ["mlir/CMakeLists.txt"], "Windows"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;llvm;mlir")
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang-cir check-mlir",
        )
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_flang(self):
        env_variables = compute_projects.get_env_variables(
            ["flang/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;flang;lld;llvm")
        self.assertEqual(env_variables["project_check_targets"], "check-flang")
        self.assertEqual(env_variables["runtimes_to_build"], "flang-rt;openmp")
        self.assertEqual(env_variables["runtimes_check_targets"], "check-flang-rt")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_invalid_subproject(self):
        env_variables = compute_projects.get_env_variables(
            ["llvm-libgcc/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_top_level_file(self):
        env_variables = compute_projects.get_env_variables(["README.md"], "Linux")
        self.assertEqual(env_variables["projects_to_build"], "")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_exclude_libcxx_in_projects(self):
        env_variables = compute_projects.get_env_variables(
            ["libcxx/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_include_libc_in_runtimes(self):
        env_variables = compute_projects.get_env_variables(
            ["libc/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;lld")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "libc")
        self.assertEqual(env_variables["runtimes_check_targets"], "check-libc")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_include_libclc_in_runtimes(self):
        env_variables = compute_projects.get_env_variables(
            ["libclc/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;llvm")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "check-libclc",
        )
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_exclude_docs(self):
        for project in compute_projects.PROJECT_CHECK_TARGETS:
            for platform in ("Linux", "Windows", "Darwin"):
                with self.subTest(project=project, platform=platform):
                    env_variables = compute_projects.get_env_variables(
                        [f"{project}/docs/index.rst"], platform
                    )
                    self.assertTrue(
                        all(value == "" for value in env_variables.values())
                    )

    def test_exclude_gn(self):
        env_variables = compute_projects.get_env_variables(
            ["llvm/utils/gn/build/BUILD.gn"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_ci(self):
        env_variables = compute_projects.get_env_variables(
            [".ci/compute_projects.py"], "Linux"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "bolt;clang;clang-tools-extra;cross-project-tests;flang;lld;lldb;llvm;mlir;polly",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-bolt check-clang check-clang-python check-clang-tools check-cross-project check-flang check-lit check-lld check-lldb check-llvm check-mlir check-polly",
        )
        self.assertEqual(
            env_variables["runtimes_to_build"],
            "compiler-rt;flang-rt;libc;libcxx;libcxxabi;libunwind;offload;openmp;orc-rt",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "check-compiler-rt check-flang-rt check-libc check-libclc check-orc-rt offload openmp",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "check-cxx check-cxxabi check-unwind",
        )

    def test_windows_ci(self):
        env_variables = compute_projects.get_env_variables(
            [".ci/compute_projects.py"], "Windows"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "clang;clang-tools-extra;lld;llvm;mlir;polly",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang check-clang-python check-clang-tools check-lit check-lld check-llvm check-mlir check-polly",
        )
        self.assertEqual(
            env_variables["runtimes_to_build"],
            "compiler-rt;orc-rt",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "check-compiler-rt check-libclc check-orc-rt",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "",
        )

    def test_lldb(self):
        env_variables = compute_projects.get_env_variables(
            ["lldb/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;lld;lldb;llvm")
        self.assertEqual(env_variables["project_check_targets"], "check-lldb")
        self.assertEqual(
            env_variables["runtimes_to_build"], "compiler-rt;libcxx;libcxxabi;libunwind"
        )
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_clang_tools_extra(self):
        env_variables = compute_projects.get_env_variables(
            ["clang-tools-extra/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(
            env_variables["projects_to_build"], "clang;clang-tools-extra;lld;llvm"
        )
        self.assertEqual(env_variables["project_check_targets"], "check-clang-tools")
        self.assertEqual(env_variables["runtimes_to_build"], "libc")
        self.assertEqual(env_variables["runtimes_check_targets"], "check-libc")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_premerge_workflow(self):
        env_variables = compute_projects.get_env_variables(
            [".github/workflows/premerge.yaml"], "Linux"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "bolt;clang;clang-tools-extra;cross-project-tests;flang;lld;lldb;llvm;mlir;polly",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-bolt check-clang check-clang-python check-clang-tools check-cross-project check-flang check-lit check-lld check-lldb check-llvm check-mlir check-polly",
        )
        self.assertEqual(
            env_variables["runtimes_to_build"],
            "compiler-rt;flang-rt;libc;libcxx;libcxxabi;libunwind;offload;openmp;orc-rt",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "check-compiler-rt check-flang-rt check-libc check-libclc check-orc-rt offload openmp",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "check-cxx check-cxxabi check-unwind",
        )

    def test_other_github_workflow(self):
        env_variables = compute_projects.get_env_variables(
            [".github/workflows/docs.yml"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "")
        self.assertEqual(env_variables["project_check_targets"], "")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_third_party_benchmark(self):
        env_variables = compute_projects.get_env_variables(
            ["third-party/benchmark/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "bolt;clang;clang-tools-extra;cross-project-tests;flang;lld;lldb;llvm;mlir;polly",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-bolt check-clang check-clang-python check-clang-tools check-cross-project check-flang check-lit check-lld check-lldb check-llvm check-mlir check-polly",
        )
        self.assertEqual(
            env_variables["runtimes_to_build"],
            "compiler-rt;flang-rt;libc;libcxx;libcxxabi;libunwind;offload;openmp;orc-rt",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "check-compiler-rt check-flang-rt check-libc check-libclc check-orc-rt offload openmp",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "check-cxx check-cxxabi check-unwind",
        )

    def test_lit(self):
        env_variables = compute_projects.get_env_variables(
            ["llvm/utils/lit/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "bolt;clang;clang-tools-extra;cross-project-tests;flang;lld;lldb;llvm;mlir;polly",
        )
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-bolt check-clang check-clang-python check-clang-tools check-cross-project check-flang check-lit check-lld check-lldb check-llvm check-mlir check-polly",
        )
        self.assertEqual(
            env_variables["runtimes_to_build"],
            "libcxx;libcxxabi;libunwind",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "",
        )
        self.assertEqual(
            env_variables["runtimes_check_targets_needs_reconfig"],
            "check-cxx check-cxxabi check-unwind",
        )

    def test_cross_project_tests(self):
        env_variables = compute_projects.get_env_variables(
            ["cross-project-tests/CMakeLists.txt"], "Linux"
        )
        self.assertEqual(
            env_variables["projects_to_build"],
            "clang;cross-project-tests;lld;lldb;llvm",
        )
        self.assertEqual(env_variables["project_check_targets"], "check-cross-project")
        self.assertEqual(env_variables["runtimes_to_build"], "")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_lldb_windows(self):
        env_variables = compute_projects.get_env_variables(
            ["lldb/CMakeLists.txt"], "Windows"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;lld;lldb;llvm")
        self.assertEqual(env_variables["project_check_targets"], "check-lldb")
        self.assertEqual(env_variables["runtimes_to_build"], "compiler-rt")
        self.assertEqual(env_variables["runtimes_check_targets"], "")
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")

    def test_libc_shared(self):
        env_variables = compute_projects.get_env_variables(
            ["libc/shared/math/acos.h"], "Linux"
        )
        self.assertEqual(env_variables["projects_to_build"], "clang;lld;llvm")
        self.assertEqual(
            env_variables["project_check_targets"],
            "check-clang check-clang-python check-llvm",
        )
        self.assertEqual(
            env_variables["runtimes_to_build"], "libc;libcxx;libcxxabi;libunwind"
        )
        self.assertEqual(
            env_variables["runtimes_check_targets"],
            "check-cxx check-cxxabi check-libc check-unwind",
        )
        self.assertEqual(env_variables["runtimes_check_targets_needs_reconfig"], "")


if __name__ == "__main__":
    unittest.main()
