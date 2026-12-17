#!/usr/bin/env python3
"""Unit tests for Enek5130Rgb.py (no root or live hardware required)."""

import json
import os
import tempfile
import unittest
from unittest import mock

import Enek5130Rgb

# Real probe reports captured from Acer Predator Helios Neo 16S AI (PHN16S-71)
PHN16S_A1 = bytes.fromhex("a1 03 65 21 83")
PHN16S_A3_KB = bytes.fromhex("a3 21 01 09 04 fb 07 00 00")
PHN16S_A3_LOGO = bytes.fromhex("a3 83 01 05 01 3b 00 00 00")
PHN16S_A3_TURBO = bytes.fromhex("a3 65 01 05 01 3b 00 00 00")

# Hypothetical Nitro ENEK5130 laptop with keyboard only (no back logo)
NITRO_A1 = bytes.fromhex("a1 01 21 00 00")


class Enek5130ProtocolTest(unittest.TestCase):
    def test_parse_a1_and_a3_phn16s(self):
        targets = Enek5130Rgb.parse_a1_targets(PHN16S_A1)
        self.assertEqual(targets, [0x65, 0x21, 0x83])

        kb = Enek5130Rgb.TargetCapabilities.from_a3_report(PHN16S_A3_KB)
        self.assertEqual(kb.target, 0x21)
        self.assertEqual(kb.enabled, 1)
        self.assertEqual(kb.max_speed, 9)
        self.assertEqual(kb.zone_count, 4)
        self.assertEqual(kb.supported_modes, (1, 2, 4, 5, 6, 7, 8, 9, 10, 11))

        logo = Enek5130Rgb.TargetCapabilities.from_a3_report(PHN16S_A3_LOGO)
        self.assertEqual(logo.target, 0x83)
        self.assertEqual(logo.max_speed, 5)
        self.assertEqual(logo.zone_count, 1)
        self.assertEqual(logo.supported_modes, (1, 2, 4, 5, 6))

    def test_build_a4_blocks_mode_led_target(self):
        with self.assertRaisesRegex(ValueError, "0x65"):
            Enek5130Rgb.build_a4_packet(0x65, 0x02, 100, 0, 0, 255, 0, 0, 0x01)

    def test_build_a4_validates_bounds(self):
        pkt = Enek5130Rgb.build_a4_packet(0x21, 0x02, 80, 0, 0, 0xFF, 0x10, 0x20, 0x0F)
        self.assertEqual(pkt, bytes.fromhex("a4 21 02 50 00 00 ff 10 20 0f 00"))

        with self.assertRaises(ValueError):
            Enek5130Rgb.build_a4_packet(0x21, 0x02, 101, 0, 0, 0, 0, 0, 0x0F)
        with self.assertRaises(ValueError):
            Enek5130Rgb.build_a4_packet(0x21, 32, 50, 0, 0, 0, 0, 0, 0x0F)


class Enek5130ControllerTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.state_path = os.path.join(self.tmpdir.name, "enek5130_state.json")
        self.sent_packets = []

    def _make_controller(self, targets_map=None, probed=True):
        ctrl = Enek5130Rgb.Enek5130Controller(
            state_path=self.state_path,
            zone_write_delay=0.0,
        )
        if targets_map is None:
            targets_map = {
                0x65: Enek5130Rgb.TargetCapabilities.from_a3_report(PHN16S_A3_TURBO),
                0x21: Enek5130Rgb.TargetCapabilities.from_a3_report(PHN16S_A3_KB),
                0x83: Enek5130Rgb.TargetCapabilities.from_a3_report(PHN16S_A3_LOGO),
            }

        def fake_set_feature(fd, payload):
            self.sent_packets.append(payload)
            return len(payload)

        patches = [
            mock.patch.object(ctrl, "find_candidates", return_value=["/dev/hidraw4"]),
            mock.patch.object(ctrl, "_probe_device", return_value=targets_map if probed else None),
            mock.patch.object(Enek5130Rgb.os, "open", return_value=42),
            mock.patch.object(Enek5130Rgb.os, "close"),
            mock.patch.object(ctrl, "_verify_fd_identity"),
            mock.patch.object(ctrl, "_set_feature_fd", side_effect=fake_set_feature),
        ]
        if not probed:
            patches[1] = mock.patch.object(ctrl, "_probe_device", side_effect=OSError("unsupported"))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        ctrl.initialize()
        return ctrl

    def test_phn16s_probing_exposes_keyboard_and_back_logo(self):
        ctrl = self._make_controller()
        self.assertTrue(ctrl.is_available)
        self.assertTrue(ctrl.has_keyboard)
        self.assertTrue(ctrl.has_back_logo)
        self.assertTrue(ctrl.has_back_logo_effects)
        self.assertEqual(ctrl.keyboard_max_speed, 9)
        self.assertEqual(ctrl.back_logo_max_speed, 5)
        self.assertEqual(ctrl.back_logo_supported_modes, ["static", "breathing", "neon"])

    def test_nitro_without_back_logo_does_not_advertise_logo(self):
        ctrl = self._make_controller(
            targets_map={0x21: Enek5130Rgb.TargetCapabilities.from_a3_report(PHN16S_A3_KB)}
        )
        self.assertTrue(ctrl.has_keyboard)
        self.assertFalse(ctrl.has_back_logo)
        self.assertFalse(ctrl.has_back_logo_effects)
        self.assertFalse(ctrl.set_back_logo("FFFFFF", 100, True))

    def test_probe_failure_falls_back_to_keyboard_only(self):
        ctrl = self._make_controller(probed=False)
        self.assertTrue(ctrl.is_available)
        self.assertTrue(ctrl.has_keyboard)
        self.assertFalse(ctrl.has_back_logo)
        self.assertTrue(ctrl.set_keyboard_effect(3, 5, 100, 1, 0, 255, 255))
        self.assertEqual(len(self.sent_packets), 1)

    def test_keyboard_per_zone_and_persistence(self):
        ctrl = self._make_controller()
        ok = ctrl.set_keyboard_per_zone(["ff0000", "00ff00", "0000ff", "ff00ff"], 80)
        self.assertTrue(ok)
        self.assertEqual(
            self.sent_packets,
            [
                bytes.fromhex("a4 21 02 50 00 00 ff 00 00 01 00"),
                bytes.fromhex("a4 21 02 50 00 00 00 ff 00 02 00"),
                bytes.fromhex("a4 21 02 50 00 00 00 00 ff 04 00"),
                bytes.fromhex("a4 21 02 50 00 00 ff 00 ff 08 00"),
            ],
        )
        self.assertEqual(ctrl.get_per_zone_string(), "FF0000,00FF00,0000FF,FF00FF,80")

        # Verify persistence file and boot restore
        self.sent_packets.clear()
        ctrl2 = self._make_controller()
        restored = ctrl2.restore_state()
        self.assertEqual(restored, {"keyboard": True, "back_logo": False})
        self.assertEqual(len(self.sent_packets), 4)

    def test_keyboard_effect_clamps_speed_and_maps_shifting_to_wave(self):
        ctrl = self._make_controller()
        # Shifting (DAMX mode 4) maps to Wave (0x07), and max speed 9 is never exceeded
        self.assertTrue(ctrl.set_keyboard_effect(4, 9, 100, 2, 0, 255, 0))
        self.assertEqual(
            self.sent_packets[-1],
            bytes.fromhex("a4 21 07 64 09 02 00 ff 00 0f 00"),
        )
        self.assertEqual(ctrl.get_four_zone_string(), "4,9,100,2,0,255,0")

    def test_back_logo_static_effects_and_off(self):
        ctrl = self._make_controller()

        # Static cyan
        self.assertTrue(ctrl.set_back_logo("#00ffff", 100, True, mode="static", speed=3))
        self.assertEqual(
            self.sent_packets[-1],
            bytes.fromhex("a4 83 02 64 00 01 00 ff ff 01 00"),
        )
        self.assertEqual(ctrl.get_back_logo_color_string(), "00FFFF,100,1")

        # Breathing speed 3
        self.assertTrue(ctrl.set_back_logo("00FFFF", 90, True, mode="breathing", speed=3))
        self.assertEqual(
            self.sent_packets[-1],
            bytes.fromhex("a4 83 04 5a 03 01 00 ff ff 01 00"),
        )
        effect = ctrl.get_back_logo_effect_dict()
        self.assertEqual(effect["mode"], "breathing")
        self.assertEqual(effect["speed"], 3)
        self.assertEqual(effect["max_speed"], 5)

        # Neon speed 5
        self.assertTrue(ctrl.set_back_logo("FFFFFF", 100, True, mode="neon", speed=5))
        self.assertEqual(
            self.sent_packets[-1],
            bytes.fromhex("a4 83 05 64 05 01 ff ff ff 01 00"),
        )

        # Speed above firmware max_speed (5) is rejected
        self.assertFalse(ctrl.set_back_logo("FFFFFF", 100, True, mode="neon", speed=6))

        # Disable sends FW_MODE_OFF (0x01)
        self.assertTrue(ctrl.set_back_logo("00FFFF", 90, False, mode="breathing", speed=3))
        self.assertEqual(
            self.sent_packets[-1],
            bytes.fromhex("a4 83 01 00 00 00 00 00 00 01 00"),
        )
        self.assertEqual(ctrl.get_back_logo_color_string(), "00FFFF,90,0")

        # Restore state on fresh controller reapplies disabled back logo
        self.sent_packets.clear()
        ctrl2 = self._make_controller()
        restored = ctrl2.restore_state()
        self.assertEqual(restored, {"keyboard": False, "back_logo": True})
        self.assertEqual(
            self.sent_packets,
            [bytes.fromhex("a4 83 01 00 00 00 00 00 00 01 00")],
        )

    def test_corrupt_state_file_handled_gracefully(self):
        with open(self.state_path, "w", encoding="utf-8") as f:
            f.write("{not valid json")
        ctrl = self._make_controller()
        self.assertEqual(ctrl.state, {})
        self.assertEqual(ctrl.get_per_zone_string(), "")
        self.assertEqual(ctrl.get_back_logo_color_string(), "")

    def test_persisted_json_is_valid_and_atomic(self):
        ctrl = self._make_controller()
        self.assertTrue(ctrl.set_back_logo("123456", 75, True, mode="breathing", speed=2))
        with open(self.state_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual(saved["back_logo"]["color"], "123456")
        self.assertEqual(saved["back_logo"]["mode"], "breathing")
        self.assertEqual(saved["back_logo"]["speed"], 2)


if __name__ == "__main__":
    unittest.main()
