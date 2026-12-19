import gdbremote_testcase
from lldbsuite.test.decorators import no_match, skipIf, skipIfMTE, skipUnlessPlatform


@skipIfMTE
class TestGdbRemoteRegisterPackets(gdbremote_testcase.GdbRemoteTestCaseBase):
    def exchange(self, request):
        self.reset_test_sequence()
        self.test_sequence.add_log_lines(
            [
                f"read packet: ${request}#00",
                {
                    "direction": "send",
                    "regex": r"^\$([^#]+)#[0-9a-fA-F]{2}$",
                    "capture": {1: "reply"},
                },
            ],
            True,
        )
        return self.expect_gdbremote_sequence()["reply"]

    @skipUnlessPlatform(["linux", "freebsd"])
    @skipIf(
        archs=no_match(["x86_64", "aarch64", "riscv64", "powerpc64", "powerpc64le"])
    )
    def test_register_packet_round_trip(self):
        self.build()
        self.set_inferior_startup_launch()
        self.prep_debug_monitor_and_inferior()
        self.add_register_info_collection_packets()
        registers = self.parse_register_info_packets(self.expect_gdbremote_sequence())
        self.add_lldb_register_index(registers)
        by_name = {reg["name"]: reg for reg in registers}
        arch = self.getArchitecture()

        # Linux omits offsets for dynamic register sets. Pin the fields we
        # use to their historical locations, independent of the server.
        offsets = {}
        if self.getPlatform() == "linux":
            if arch == "aarch64":
                offsets = {"x9": 9 * 8, "pc": 32 * 8}
            elif arch == "riscv64":
                offsets = {"pc": 0, "ra": 8, "t0": 40, "ft0": 256, "ft1": 264}

        def read(reg):
            return self.exchange(f"p{reg['lldb_register_index']:x}")

        def field(packet, reg):
            if offsets:
                self.assertNotIn("offset", reg)
                start = offsets[reg["name"]] * 2
            else:
                start = int(reg["offset"]) * 2
            return packet[start : start + int(reg["bitsize"]) // 4]

        # Compare the raw target-order bytes at a single stop. The register
        # number in the stop reply is hexadecimal, the reported offset decimal.
        stop = self.exchange("?")
        self.assertRegex(stop, r"^T[0-9a-fA-F]{2}")
        expedited = self.extract_registers_from_stop_notification(stop[3:])
        pc = self.find_generic_register_with_name(registers, "pc")
        self.assertIsNotNone(pc)
        before = self.exchange("g")
        self.assertEqual(expedited[pc["lldb_register_index"]], read(pc))
        self.assertEqual(field(before, pc), read(pc))

        if arch == "riscv64":
            self.assertEqual(by_name["t0"]["alt-name"], "x5")
            self.assertEqual(read(by_name["zero"]), "00" * 8)
            if self.getPlatform() == "linux":
                # The historical packet overlaps x0 and ft0. Only p returns
                # the constant when the packet also contains floating point.
                self.assertEqual(field(before, by_name["ra"]), read(by_name["ra"]))
                if "ft0" in by_name:
                    for name in ("ft0", "ft1"):
                        reg = by_name[name]
                        self.assertEqual(field(before, reg), read(reg))
                else:
                    self.assertEqual(before[256 * 2 : 264 * 2], "00" * 8)

        scratch = {"x86_64": "rax", "aarch64": "x9", "riscv64": "t0"}
        names = [scratch.get(arch, "r12")]
        if self.getPlatform() == "freebsd":
            if arch == "riscv64" and "ft0" in by_name:
                names.append("ft0")
            if arch in ("powerpc64", "powerpc64le"):
                # vs0 spans the FP and VSX sets. vr0 exercises VMX separately.
                names.append("vs0" if "vs0" in by_name else "f0")
                if "vr0" in by_name:
                    names.append("vr0")

        original = {}
        changed = {}
        for name in names:
            reg = by_name[name]
            value = read(reg)
            self.assertEqual(len(value), 32 if name in ("vs0", "vr0") else 16)
            self.assertEqual(field(before, reg), value)
            original[name] = value
            changed[name] = bytes(b ^ 0x5A for b in bytes.fromhex(value)).hex()

        self.reset_test_sequence()
        self.add_QSaveRegisterState_packets(None)
        ok, state = self.parse_QSaveRegisterState_response(
            self.expect_gdbremote_sequence()
        )
        self.assertTrue(ok)
        try:
            for name, value in changed.items():
                index = by_name[name]["lldb_register_index"]
                self.assertEqual(self.exchange(f"P{index:x}={value}"), "OK")
            packet = self.exchange("g")
            for name, value in changed.items():
                self.assertEqual(field(packet, by_name[name]), value)
                self.assertEqual(read(by_name[name]), value)
            if "vs0" in changed:
                # f0 supplies the high doubleword in either byte order.
                high = 0 if arch == "powerpc64" else 16
                self.assertEqual(read(by_name["f0"]), changed["vs0"][high : high + 16])
                self.assertEqual(read(by_name["vs32"]), changed["vr0"])
        finally:
            self.reset_test_sequence()
            self.add_QRestoreRegisterState_packets(state)
            self.expect_gdbremote_sequence()

        packet = self.exchange("g")
        for name, value in original.items():
            self.assertEqual(read(by_name[name]), value)
            self.assertEqual(field(packet, by_name[name]), value)
