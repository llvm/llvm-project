# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Compute LIT_FILTER for test-only changes without changing check targets.

The compute job collects candidate paths; the build job checks their contents.
Unsupported changes leave the filter unrestricted. Auxiliary suites belonging
to other projects still run normally, and lit still rejects empty matches.
"""

import json
import os
from pathlib import Path, PurePosixPath
import re
import sys


LIT_SUITES = {"llvm": "LLVM", "mlir": "MLIR", "clang": "Clang", "lld": "lld"}
# A conservative subset of suite suffixes; shared files without RUN lines are
# rejected separately once the build job has checked out the source tree.
TEST_SUFFIXES = {".ll", ".mir", ".mlir", ".td", ".test", ".c", ".cpp", ".s", ".yaml"}
RUN_LINE = re.compile(r"^\s*(?://|;|#|!)\s*RUN:", re.MULTILINE)


def get_candidates(changed_files):
    # Large diffs can hit file-list limits in GitHub's compare/files APIs.
    if len(changed_files) >= 300:
        return []
    candidates = set()
    for filename in changed_files:
        path = PurePosixPath(filename)
        parts = path.parts
        if len(parts) >= 3 and parts[1] == "docs":
            continue
        if (
            len(parts) < 3
            or parts[0] not in LIT_SUITES
            or parts[1] != "test"
            or any(part in {"Inputs", "Unit", ".."} for part in parts)
            or path.suffix not in TEST_SUFFIXES
            or any(ord(char) < 32 for char in filename)
        ):
            return []
        candidates.add(filename)
    # Bound both workflow output and the resulting filter environment variable.
    result = sorted(candidates)
    return result if len(json.dumps(result)) < 16000 else []


def get_filter(changed_files, source_root):
    candidates = get_candidates(changed_files)
    if not candidates:
        return ".*"
    suites = set()
    tests = []
    for filename in candidates:
        path = source_root / filename
        if not path.is_file() or path.is_symlink():
            return ".*"
        if not RUN_LINE.search(path.read_text(errors="replace")):
            return ".*"
        parts = PurePosixPath(filename).parts
        suite = LIT_SUITES[parts[0]]
        suites.add(re.escape(suite))
        tests.append(re.escape(suite + " :: " + "/".join(parts[2:])))
    # Filter the touched projects (including their unit suites). Keep auxiliary
    # checks from other projects, such as Clang CIR checks for MLIR, unrestricted.
    # Do not allow empty runs: a primary suite with no matching test must fail.
    return (
        r"^(?!(?:"
        + "|".join(sorted(suites))
        + r")(?:-[^ ]+)? :: )"
        + r"|^(?:"
        + "|".join(tests)
        + r")$"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--candidates"]:
        print(json.dumps(get_candidates(sys.stdin.read().splitlines())))
    else:
        print(
            get_filter(
                json.loads(os.environ.get("CHANGED_TEST_FILES") or "[]"),
                Path(__file__).resolve().parent.parent,
            )
        )
