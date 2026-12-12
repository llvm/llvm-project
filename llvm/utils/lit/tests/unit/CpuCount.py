# RUN: %{python} %s
# REQUIRES: system-linux

"""Tests for automatic worker counts under CPU affinity and cgroup limits.

A container runtime can cap the CPU time of a group of processes without
shrinking the CPU affinity mask, so os.sched_getaffinity() still reports every
CPU of the host. The cap is visible through two cgroup v2 files, which these
tests fake:

  /proc/self/cgroup
      One line, "0::<path>", naming this process's cgroup, e.g.
      "0::/pod/worker". The directory /sys/fs/cgroup/<path> belongs to it.
      (cgroup v1 uses lines like "2:cpu,cpuacct:/pod/worker" instead.)

  /sys/fs/cgroup/<path>/cpu.max
      "<quota> <period>", both in microseconds: the group may use <quota> us of
      CPU time in every <period> us window, which is quota / period CPUs.
      "4000000 100000" is 40 CPUs, "50000 100000" is half a CPU, and
      "max 100000" means no limit.

Limits nest: a process is held to the tightest quota found in its own cgroup
directory or in any parent directory up to /sys/fs/cgroup.
"""

import pathlib
import unittest
from unittest.mock import patch

import lit.util

# A large host: the affinity mask lists all of these CPUs.
HOST_CPUS = 192

CGROUP_ROOT = "/sys/fs/cgroup"


class CpuCountTests(unittest.TestCase):
    def setUp(self):
        # Fake file contents keyed by absolute path. A value that is an
        # exception instance is raised instead of returned.
        self.files = {}
        self.affinity = HOST_CPUS
        self.run_in_cgroup("/pod/worker")

        def read_text(path):
            value = self.files.get(str(path), FileNotFoundError(str(path)))
            if isinstance(value, OSError):
                raise value
            return value

        patches = [
            patch("lit.util.sys.platform", "linux"),
            patch(
                "os.sched_getaffinity",
                side_effect=lambda pid: range(self.affinity),
                create=True,
            ),
            patch.object(pathlib.Path, "read_text", read_text),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def run_in_cgroup(self, line):
        """Fake /proc/self/cgroup. A bare path "/a/b" means "0::/a/b"."""
        if line.startswith("/"):
            line = "0::" + line
        self.files["/proc/self/cgroup"] = line

    def set_cpu_max(self, cgroup, contents):
        """Fake the cpu.max file of cgroup, a path such as "/pod/worker"."""
        self.files[CGROUP_ROOT + cgroup.rstrip("/") + "/cpu.max"] = contents

    def assertCpus(self, expected):
        self.assertEqual(lit.util.usable_core_count(), expected)

    def test_quota_of_own_cgroup(self):
        for cpu_max, expected in [
            # 4,000,000 us of CPU time per 100,000 us window: 40 CPUs.
            ("4000000 100000", 40),
            # The quota is rounded down: 2.5 CPUs allow 2 workers.
            ("250000 100000", 2),
            # Less than one CPU still gets one worker.
            ("50000 100000", 1),
            # "max" means unlimited, so only the affinity mask applies.
            ("max 100000", HOST_CPUS),
            # Nonsensical values are ignored rather than trusted.
            ("0 100000", HOST_CPUS),
            ("100000 0", HOST_CPUS),
            ("garbage", HOST_CPUS),
            ("", HOST_CPUS),
        ]:
            with self.subTest(cpu_max=cpu_max):
                self.set_cpu_max("/pod/worker", cpu_max)
                self.assertCpus(expected)

    def test_parent_quota_applies(self):
        # The worker may use 40 CPUs, but its parent "pod" only has 8.
        self.set_cpu_max("/pod/worker", "4000000 100000")
        self.set_cpu_max("/pod", "800000 100000")
        self.assertCpus(8)
        # An unlimited child is still held to its parent's limit.
        self.set_cpu_max("/pod/worker", "max 100000")
        self.assertCpus(8)

    def test_affinity_can_be_tighter_than_quota(self):
        self.set_cpu_max("/pod/worker", "4000000 100000")  # 40 CPUs
        self.affinity = 4
        self.assertCpus(4)

    def test_cgroup_namespace_root(self):
        # Inside a container with its own cgroup namespace, the process often
        # sees itself in "/", whose cpu.max is /sys/fs/cgroup/cpu.max.
        self.run_in_cgroup("/")
        self.set_cpu_max("/", "4000000 100000")
        self.assertCpus(40)


if __name__ == "__main__":
    unittest.main()
