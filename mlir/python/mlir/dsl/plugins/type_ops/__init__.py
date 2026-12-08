# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The ``type_ops`` plugins: the MLIR types and ops behind the DSL types."""

from .upstream_dialects import UpstreamDialectTypeOps

__all__ = ["UpstreamDialectTypeOps"]
