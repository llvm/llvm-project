#!/usr/bin/env python3
"""Check a PR title/description against the LLVM AI tool trailer policy.

See llvm/docs/AIToolPolicy.md. The PR title and description become the commit
message when the PR is squash-merged, so those are what we check. The text is
read from the PR_TITLE and PR_BODY environment variables so that untrusted
input never passes through shell interpolation.

Writes a PR comment (in the format consumed by issue-write.yml) to --comments
and exits non-zero if a violation is found.
"""

import argparse
import json
import os
import re
import sys

POLICY_URL = "https://llvm.org/docs/AIToolPolicy.html"

# Product and vendor names that must not appear in attribution trailers.
PRODUCTS = (
    r"claude|anthropic|copilot|codex|openai|chatgpt|gpt-?\d|gemini|cursor"
    r"|devin|jules|aider|windsurf|qwen|llama|deepseek|grok|mistral"
)

CO_AUTHORED = re.compile(r"^\s*Co-authored-by:\s*(.*)$", re.I | re.M)
ASSISTED_BY = re.compile(r"^\s*Assisted-by:\s*(.*?)\s*$", re.I | re.M)
GENERATED_WITH = re.compile(
    r"^.*\b(generated|created|written|authored)\s+(with|by|using)\b.*"
    r"\b(" + PRODUCTS + r")\b.*$",
    re.I | re.M,
)
PRODUCT = re.compile(r"\b(" + PRODUCTS + r")\b|\[bot\]|noreply@", re.I)


def check(text):
    problems = []
    for m in CO_AUTHORED.finditer(text):
        if PRODUCT.search(m.group(1)):
            problems.append(
                f"`{m.group(0).strip()}`: `Co-authored-by:` must list people, "
                "not tools."
            )
    for m in ASSISTED_BY.finditer(text):
        if PRODUCT.search(m.group(1)):
            problems.append(
                f"`{m.group(0).strip()}`: do not name a product or model; "
                "use `Assisted-by: LLM`."
            )
    for m in GENERATED_WITH.finditer(text):
        problems.append(
            f"`{m.group(0).strip()}`: remove product advertising; use "
            "`Assisted-by: LLM` instead."
        )
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comments", required=True)
    args = parser.parse_args()

    text = os.environ.get("PR_TITLE", "") + "\n\n" + os.environ.get("PR_BODY", "")
    problems = check(text.replace("\r\n", "\n"))

    comments = []
    if problems:
        body = (
            "⚠️ The PR title and description become the commit message when "
            "this PR is merged, and they do not follow the trailer rules in "
            f"the [LLVM AI Tool Use Policy]({POLICY_URL}):<br/>"
            + "<br/>".join("- " + p for p in problems)
            + "<br/>Please edit the PR description. If you used AI tools, "
            "add the trailer `Assisted-by: LLM`."
        )
        comments.append({"body": body})
        for p in problems:
            print(f"::error::{p}")
    with open(args.comments, "w") as f:
        json.dump(comments, f)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
