#!/usr/bin/env python3
"""Run the RUN lines of an MLIR lit test and print what they produce.

When adding a test case to an existing test file, you usually want to see what
the file's RUN line produces for it before writing the CHECK lines. This script
runs the RUN lines of the test file with FileCheck removed and prints the
output, so there is no need to copy the RUN line and the test case into a
scratch file.

A typical workflow for a new test case `@foo` in `test.mlir`:

  1. Add `@foo` to the test file, in its own `// -----` chunk, without CHECK
     lines.
  2. Look at the output:
       $ inspect-lit-test.py test.mlir --func foo
  3. Change the code under test (or the test case) and repeat step 2.
  4. Write the CHECK lines and run them on `@foo` only:
       $ inspect-lit-test.py test.mlir --func foo --check

Each output is preceded by a `// RUN n: <command>` header, where the command is
the RUN line as written in the test file. Outputs written with -o from two
different builds can therefore be compared with diff.

Example usage:
$ PATH=build/bin:$PATH inspect-lit-test.py test.mlir
$ inspect-lit-test.py test.mlir --func foo --run all
$ inspect-lit-test.py test.mlir --func foo --run 2,3 -o out.mlir
$ inspect-lit-test.py test.mlir --func foo --extra-args=--mlir-print-ir-after-all
$ inspect-lit-test.py test.mlir --check

Notes:
  - Tools are looked up in PATH. From the root of the LLVM project, you can run
    this script with `PATH=build/bin:$PATH` (adapt to your build directory).
  - Only the %s, %S, %p, %t, %T and %% substitutions are supported. The ones
    from lit.cfg.py and from DEFINE: lines are currently NOT supported.
  - Pipelines run with `bash -o pipefail`.
  - With --check, FileCheck gets the same -enable-var-scope as in lit.
  - Without --check, a RUN line made of FileCheck alone prints the file
    FileCheck reads, e.g., %t in `RUN: FileCheck %s < %t`.
"""

# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import argparse
import os
import re
import subprocess
import sys
import tempfile
import textwrap

# A regex to match a RUN line, capturing the command after the colon.
RUN_RE = re.compile(r"//\s*RUN:(.*)$")
# A regex to match a FileCheck invocation, capturing the optional "not" prefix.
FILECHECK_RE = re.compile(r"(^|\|)\s*(not\s+)?FileCheck\b.*$")
# A regex to match the file a FileCheck invocation reads, capturing the path.
INPUT_FILE_RE = re.compile(r"(?:<|--?input-file[=\s])\s*(\S+)")
# A regex to match the first tool in a RUN line, capturing the optional "not" prefix.
TOOL_RE = re.compile(r"^(not\s+)?\S+")
# A regex to match the supported lit substitutions.
SUBST_RE = re.compile(r"%%|%[sSptT](?![a-zA-Z_])")
# A marker that separates chunks in a test file.
SPLIT_MARKER = "// -----"
# The error of FileCheck when none of its prefixes is used in the test file.
NO_CHECKS_MSG = "error: no check strings found with prefix"


def symbol_def_re(name):
    # Matches an op that defines the symbol `@name`, e.g., `func.func @name(`,
    # `func.func private @name(` or `llvm.func @name(`.
    return re.compile(r"^\s*[\w.]+\s+(\w+\s+)*@" + re.escape(name) + r"(?![\w.$])")


def get_run_lines(lines):
    # Extract the RUN lines from the test file, joining lines continued with `\`.
    run_lines = []
    cmd = ""
    for line in lines:
        m = RUN_RE.search(line)
        if not m:
            continue
        part = m.group(1).strip()
        if part.endswith("\\"):
            cmd += part[:-1].rstrip() + " "
            continue
        run_lines.append(cmd + part)
        cmd = ""
    return run_lines


def parse_run_arg(arg, num_run_lines):
    if arg == "all":
        return list(range(1, num_run_lines + 1))
    nums = [int(n) for n in arg.split(",")]
    for n in nums:
        if n < 1 or n > num_run_lines:
            sys.exit(f"error: RUN line {n} does not exist ({num_run_lines} found)")
    return nums


def has_body(lines, i):
    # Tells a definition from a call or a declaration of the same symbol, by
    # looking for the `{` that opens the body before the next statement. The
    # signature can continue on more indented lines, or on lines starting with
    # e.g., `-> (...)` or `{`.
    indent = len(lines[i]) - len(lines[i].lstrip())
    for j in range(i, len(lines)):
        line = lines[j].rstrip()
        stripped = line.lstrip()
        # CHECK lines can be interleaved with the signature.
        if stripped.startswith("//"):
            continue
        new_statement = (
            j > i
            and stripped
            and len(line) - len(stripped) <= indent
            and not stripped.startswith(("{", "->", ")", "attributes"))
        )
        if new_statement:
            return False
        if line.endswith("{"):
            return True
    return False


def isolate_chunk(lines, func):
    def_re = symbol_def_re(func)

    # Find the start of the chunk containing the function
    start = 0
    for i, line in enumerate(lines):
        if line.startswith(SPLIT_MARKER):
            start = i + 1
        elif def_re.search(line) and has_body(lines, i):
            break
    else:
        sys.exit(f"error: no op defining @{func} with a body")

    # Find the end of the chunk containing the function
    end = len(lines)
    for j in range(i, len(lines)):
        if lines[j].startswith(SPLIT_MARKER):
            end = j
            break

    # We replace the other chunks with blank lines, so that line numbers in
    # diagnostics and FileCheck errors match the test file.
    blank_lines = ["\n"] * start
    return blank_lines + lines[start:end]


def extract_func(output, func):
    def_re = symbol_def_re(func)

    # Find the function definition in the output and return the lines of the
    # function, including the body. The printer always puts the `{` that opens
    # the body on the same line, which also tells definitions and calls apart.
    lines = output.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if not def_re.search(line) or not line.rstrip().endswith("{"):
            continue
        indent = line[: len(line) - len(line.lstrip())]
        for j in range(i + 1, len(lines)):
            if lines[j].rstrip() == indent + "}":
                return "".join(lines[i : j + 1])

    return None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("test", help="the lit test file")
    parser.add_argument(
        "--run",
        help="RUN lines to execute: N, a list N,M,... or 'all' (default: 1,\n"
        "or 'all' with --check).\n"
        "A RUN line continued with `\\` counts as one. The selected lines\n"
        "run in order and share %%t.",
    )
    parser.add_argument(
        "--func",
        help="run only the `// -----` chunk that defines this function and\n"
        "print only the function, i.e., the op with a body that defines the\n"
        "symbol (e.g., func.func or llvm.func). The other chunks are replaced\n"
        "with blank lines, so line numbers in diagnostics and FileCheck\n"
        "errors match the test file.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="keep FileCheck and print PASS or FAIL for each RUN line. Stops\n"
        "at the first failure. With --func, the RUN lines without check\n"
        "lines for the function print SKIP.",
    )
    parser.add_argument(
        "--extra-args",
        help="arguments added, as they are, after the first tool of each RUN\n"
        "line only (e.g., mlir-opt), so they must be valid for that tool.\n"
        "E.g., --extra-args=--mlir-print-ir-after-all",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=argparse.FileType("w"),
        default=sys.stdout,
        help="write the output to this file instead of stdout",
    )
    args = parser.parse_args()
    if args.check and args.output is not sys.stdout:
        parser.error("--check does not produce output, -o cannot be used")

    test = os.path.abspath(args.test)
    with open(test) as f:
        lines = f.readlines()
    run_lines = get_run_lines(lines)
    if not run_lines:
        sys.exit(f"error: no RUN lines in {args.test}")
    if args.run is None:
        args.run = "all" if args.check else "1"
    selected = parse_run_arg(args.run, len(run_lines))

    with tempfile.TemporaryDirectory() as tmpdir:
        src = test
        if args.func:
            src = os.path.join(tmpdir, os.path.basename(test))
            with open(src, "w") as f:
                f.writelines(isolate_chunk(lines, args.func))

        # Substitute the supported lit substitutions.
        # - `%%` is replaced with `%`
        # - `%s` is replaced with the path to the test file
        # - `%S` is replaced with the directory of the test file
        # - `%p` is replaced with the directory of the test file
        # - `%t` is replaced with a temporary file path in the temporary directory
        # - `%T` is replaced with the temporary directory path
        subst = {
            "%%": "%",
            "%s": src,
            "%S": os.path.dirname(test),
            "%p": os.path.dirname(test),
            "%t": os.path.join(tmpdir, os.path.basename(test) + ".tmp"),
            "%T": tmpdir,
        }

        # Use the FileCheck options of mlir/test/lit.cfg.py. With --func, the
        # prefixes used only in the other chunks are unused, which FileCheck
        # rejects by default. The user's FILECHECK_OPTS come last to win.
        filecheck_opts = ["-enable-var-scope"]
        if args.func:
            filecheck_opts.append("--allow-unused-prefixes")
        filecheck_opts.append(os.environ.get("FILECHECK_OPTS", ""))
        filecheck_env = dict(os.environ, FILECHECK_OPTS=" ".join(filecheck_opts))

        sep = ""
        for n in selected:
            cmd = run_lines[n - 1]
            # Remove FileCheck from the command if --check is not specified. A
            # RUN line with only FileCheck is replaced by printing the file it
            # reads (e.g., `FileCheck %s < %t`), if any.
            if not args.check:
                no_filecheck = FILECHECK_RE.sub("", cmd).strip()
                if not no_filecheck:
                    m = INPUT_FILE_RE.search(cmd)
                    if not m:
                        continue
                    no_filecheck = f"cat {m.group(1)}"
                cmd = no_filecheck

            # Add extra arguments to the first tool in the command if specified.
            if args.extra_args:
                cmd = TOOL_RE.sub(lambda m: f"{m.group(0)} {args.extra_args}", cmd, 1)

            # Substitute the supported lit substitutions in the command.
            real_cmd = SUBST_RE.sub(lambda m: subst[m.group(0)], cmd)

            # Run the command in a shell with `pipefail`.
            shell = ["bash", "-o", "pipefail", "-c", real_cmd]

            # If --check is specified, run the command and print PASS, SKIP or
            # FAIL. With --func, a RUN line whose prefixes are all used only in
            # the other chunks does not check the function, so it is skipped.
            if args.check:
                res = subprocess.run(
                    shell,
                    cwd=tmpdir,
                    env=filecheck_env,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if args.func and NO_CHECKS_MSG in res.stderr:
                    print(f"SKIP: RUN {n}: no check lines for @{args.func}")
                    continue
                sys.stderr.write(res.stderr)
                if res.returncode:
                    sys.exit(f"FAIL: RUN {n}: {cmd}")
                print(f"PASS: RUN {n}: {cmd}")
                continue

            # If --check is not specified, run the command and print the output.
            res = subprocess.run(shell, cwd=tmpdir, stdout=subprocess.PIPE, text=True)
            out = res.stdout
            if args.func and out:
                func_out = extract_func(out, args.func)
                if func_out is None:
                    print(f"warning: @{args.func} not in the output", file=sys.stderr)
                else:
                    out = textwrap.dedent(func_out)
            args.output.write(f"{sep}// RUN {n}: {cmd}\n{out}")
            sep = "\n"
            if res.returncode:
                sys.exit(f"error: RUN {n} exited with code {res.returncode}")


if __name__ == "__main__":
    main()
