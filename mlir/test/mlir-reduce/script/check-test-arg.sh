#!/bin/sh

# The script is used by the test-arg test. The test case is interesting
# only if the extra argument given with test-arg comes first and the test
# file comes second.
if [ "$1" = "--expected-arg" ] && [ -f "$2" ]; then
    exit 1
fi
exit 0