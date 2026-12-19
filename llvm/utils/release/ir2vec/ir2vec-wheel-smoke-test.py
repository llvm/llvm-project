#!/usr/bin/env python3
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Smoke test for an installed ir2vec wheel.

Run with the interpreter the wheel was installed into, from a directory that
does NOT contain an `ir2vec` directory (so the installed package is imported):

    python ir2vec-wheel-smoke-test.py [EXPECTED_VERSION]
"""

import os
import sys
import tempfile

import numpy as np

import ir2vec

IR = """
define i32 @add(i32 %a, i32 %b) {
entry:
  %s = add i32 %a, %b
  ret i32 %s
}

define i32 @branch(i32 %x) {
entry:
  %c = icmp sgt i32 %x, 0
  br i1 %c, label %pos, label %neg
pos:
  ret i32 1
neg:
  ret i32 -1
}
"""


def main() -> int:
    if len(sys.argv) > 1:
        assert ir2vec.__version__ == sys.argv[1], (ir2vec.__version__, sys.argv[1])
    assert "site-packages" in ir2vec.__file__, ir2vec.__file__
    assert os.path.exists(ir2vec.SEED_EMBEDDING_75D), ir2vec.SEED_EMBEDDING_75D

    vocab = ir2vec.loadVocab(ir2vec.SEED_EMBEDDING_75D)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.ll")
        with open(path, "w") as f:
            f.write(IR)
        for mode in (ir2vec.IR2VecKind.Symbolic, ir2vec.IR2VecKind.FlowAware):
            tool = ir2vec.initEmbedding(filename=path, mode=mode, vocab=vocab)
            assert sorted(tool.getFuncNames()) == ["add", "branch"]
            emb = tool.getFuncEmb("branch")
            assert isinstance(emb, np.ndarray) and emb.shape == (75,), emb.shape
            assert np.isfinite(emb).all() and np.abs(emb).sum() > 0
            fmap = tool.getFuncEmbMap()
            assert set(fmap) == {"add", "branch"}
            bbs = tool.getBBEmbMap("branch")
            assert set(bbs) == {"entry", "pos", "neg"}, set(bbs)
            assert len(tool.getInstEmbMap("add")) == 2
        try:
            tool.getFuncEmb("nonexistent")
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for an unknown function")
    print(f"ir2vec {ir2vec.__version__} OK ({sys.version.split()[0]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
