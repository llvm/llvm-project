# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Changed-test filters, including unchanged Ninja check targets running lit."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import compute_lit_filter


class SourceFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def add_test(self, filename, contents="; RUN: true\n"):
        path = self.root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
        return filename


class TestFilter(SourceFixture):
    def test_tests_and_docs(self):
        files = [self.add_test("llvm/test/a.ll"), self.add_test("mlir/test/a.mlir")]
        pattern = re.compile(
            compute_lit_filter.get_filter(files + ["mlir/docs/a.md"], self.root)
        )
        for name in ("LLVM :: a.ll", "MLIR :: a.mlir", "Clang :: CIR/a.cpp"):
            self.assertIsNotNone(pattern.search(name), name)
        for name in ("LLVM :: b.ll", "MLIR :: b.mlir", "LLVM-Unit :: ADT/test"):
            self.assertIsNone(pattern.search(name), name)

    def test_literal_paths(self):
        file = self.add_test("clang/test/spaces and [regex].cpp")
        pattern = re.compile(compute_lit_filter.get_filter([file], self.root))
        self.assertIsNotNone(pattern.search("Clang :: spaces and [regex].cpp"))
        self.assertIsNone(pattern.search("Clang :: spaces and r.cpp"))
        self.assertIsNone(pattern.search("Clang :: spaces and [regex].cpp.extra"))

    def test_fallbacks(self):
        test = self.add_test("llvm/test/a.ll")
        for filename in (
            "llvm/lib/IR/Verifier.cpp",
            "llvm/test/CMakeLists.txt",
            "llvm/test/lit.cfg.py",
            "llvm/test/CodeGen/lit.local.cfg",
            "llvm/test/Inputs/a.ll",
            "llvm/test/Unit/a.test",
            "llvm/unittests/ADT/SmallVectorTest.cpp",
            "mlir/test/lib/test.py",
            "lldb/test/API/a.cpp",
            "compiler-rt/test/a.c",
            "llvm/test/../lib/a.ll",
            "llvm/test/a\nb.ll",
        ):
            with self.subTest(filename=filename):
                self.assertEqual(
                    compute_lit_filter.get_filter([test, filename], self.root), ".*"
                )

    def test_missing_and_helper_files(self):
        helper = self.add_test("llvm/test/helper.ll", "; shared input\n")
        for files in ([], ["llvm/docs/a.md"], ["llvm/test/deleted.ll"], [helper]):
            with self.subTest(files=files):
                self.assertEqual(compute_lit_filter.get_filter(files, self.root), ".*")

    def test_renames(self):
        test = self.add_test("llvm/test/new.ll")
        for previous in ("llvm/test/old.ll", "llvm/lib/old.ll"):
            self.assertEqual(
                compute_lit_filter.get_filter([test, previous], self.root), ".*"
            )

    def test_limits(self):
        self.assertEqual(
            compute_lit_filter.get_candidates(["llvm/test/a.ll"] * 300), []
        )
        self.assertEqual(
            compute_lit_filter.get_candidates(["llvm/test/" + "a" * 16000 + ".ll"]), []
        )


@unittest.skipUnless(shutil.which("ninja"), "Ninja is required")
class TestNinjaFilter(SourceFixture):
    def setUp(self):
        super().setUp()
        self.build = self.root / "build"
        self.build.mkdir()
        lit_path = Path(__file__).resolve().parent.parent / "llvm/utils/lit"
        runner = self.root / "lit.py"
        runner.write_text(
            f"import sys\nsys.path.insert(0, {str(lit_path)!r})\n"
            "from lit.main import main\nmain()\n"
        )
        source = self.root / "llvm/test"
        source.mkdir(parents=True)
        (source / "lit.cfg.py").write_text(
            "import lit.formats\nconfig.name = 'LLVM'\n"
            "config.suffixes = ['.ll']\nconfig.excludes = ['excluded.ll']\n"
            "config.test_format = lit.formats.ShTest()\n"
            f"config.test_source_root = {str(source)!r}\n"
            f"config.test_exec_root = {str(self.build)!r}\n"
        )
        self.add_test("llvm/test/changed.ll")
        self.add_test("llvm/test/untouched.ll", "; RUN: false\n")
        self.add_test("llvm/test/Unit/untouched.ll", "; RUN: false\n")
        (source / "Unit/lit.cfg.py").write_text(
            "config.name = 'LLVM-Unit'\n"
            f"config.test_source_root = {str(source / 'Unit')!r}\n"
            f"config.test_exec_root = {str(self.build / 'Unit')!r}\n"
        )
        (self.root / "prerequisite.py").write_text(
            f"from pathlib import Path\nPath({str(self.build / 'built')!r}).touch()\n"
        )
        (self.build / "build.ninja").write_text(
            f'rule prerequisite\n  command = "{sys.executable}" "{self.root / "prerequisite.py"}"\n'
            f'rule lit\n  command = "{sys.executable}" "{runner}" -v "$suite"\n'
            "build built: prerequisite\nbuild check-llvm: lit | built\n"
            f"  suite = {source}\n"
        )

    def run_ninja(self, files, targets=None):
        env = dict(
            os.environ, LIT_FILTER=compute_lit_filter.get_filter(files, self.root)
        )
        return subprocess.run(
            ["ninja", "-C", str(self.build)] + (targets or ["check-llvm"]),
            env=env,
            text=True,
            capture_output=True,
        )

    def test_ninja_runs_only_changed_tests(self):
        result = self.run_ninja(["llvm/test/changed.ll"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.build / "built").exists())
        self.assertIn("LLVM :: changed.ll", result.stdout)
        self.assertNotIn("LLVM :: untouched.ll", result.stdout)
        self.assertNotIn("LLVM-Unit :: untouched.ll", result.stdout)

    def test_auxiliary_check_runs_normally(self):
        auxiliary = self.root / "clang/test"
        self.add_test("clang/test/auxiliary.ll", "; RUN: false\n")
        config = (self.root / "llvm/test/lit.cfg.py").read_text()
        config = config.replace("'LLVM'", "'Clang'")
        config = config.replace(str(self.root / "llvm/test"), str(auxiliary))
        (auxiliary / "lit.cfg.py").write_text(config)
        with (self.build / "build.ninja").open("a") as ninja:
            ninja.write(f"build check-clang-cir: lit | built\n  suite = {auxiliary}\n")
        result = self.run_ninja(
            ["llvm/test/changed.ll"], ["check-llvm", "check-clang-cir"]
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PASS: LLVM :: changed.ll", result.stdout)
        self.assertIn("FAIL: Clang :: auxiliary.ll", result.stdout)

    def test_ninja_propagates_failure(self):
        result = self.run_ninja(["llvm/test/untouched.ll"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FAIL: LLVM :: untouched.ll", result.stdout)

    def test_no_matches_fails(self):
        self.add_test("llvm/test/excluded.ll")
        result = self.run_ninja(["llvm/test/excluded.ll"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("filter did not match any tests", result.stdout)

    def test_source_change_runs_full_suite(self):
        result = self.run_ninja(["llvm/test/changed.ll", "llvm/lib/IR/Verifier.cpp"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LLVM :: changed.ll", result.stdout)
        self.assertIn("FAIL: LLVM :: untouched.ll", result.stdout)


if __name__ == "__main__":
    unittest.main()
