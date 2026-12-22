#!/bin/sh
# This script is used by print-debuginfo test. A test case is
# interesting if it still has the location "a.py":2:1.

if grep -q '"a.py":2:1' "$1"; then
  exit 1
fi
exit 0