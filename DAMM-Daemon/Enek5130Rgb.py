#!/usr/bin/env python3
"""
Acer ENE KB5130 (ENEK5130, 0CF2:5130) I2C-HID RGB controller backend for DAMX-Daemon.

Supports:
- Dynamic hidraw discovery + HIDIOCGRAWINFO VID/PID verification.
- Firmware capability probing via Feature Reports 0xA1 (targets), 0xA2 (select target),
  and 0xA3 (max_speed, zone_count, mode_bitmap).
- Keyboard RGB (target 0x21): 4-zone static colors and native hardware effects.
- Rear lid/cover logo RGB (target 0x83): on/off, static color, breathing, neon.
- Safe validation against firmware-reported capabilities (never touches target 0x65
  Mode/Turbo LED, which is managed by the EC and can lock the I2C bus on animations).
- Atomic JSON state persistence for boot restore and GUI readback (since 0xA4 is write-only).
"""

from __future__ import annotations

import ctypes
import fcntl
import glob
import json
import logging
import os
import re
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

VENDOR_ID = 0x0CF2
PRODUCT_ID = 0x5130

ENEK5130_HID_ID = "HID_ID=0018:00000CF2:00005130"
ENEK5130_HID_NAME = "HID_NAME=ENEK5130:00 0CF2:5130"

DEFAULT_STATE_PATH = "/etc/DAMX_Daemon/enek5130_state.json"

# Lighting targets exposed by Report 0xA1
TARGET_KEYBOARD = 0x21
TARGET_BACK_LOGO = 0x83
TARGET_MODE_LED = 0x65  # Managed by EC; deliberately never driven by DAMX.

# Firmware 1-based mode IDs (matching 0xA3 mode_bitmap bit i -> mode i+1)
FW_MODE_OFF = 0x01
FW_MODE_STATIC = 0x02
FW_MODE_BREATHING = 0x04
FW_MODE_NEON = 0x05
FW_MODE_OPMODE = 0x06
FW_MODE_WAVE = 0x07
FW_MODE_SHIFTING = 0x08
FW_MODE_ZOOM = 0x09
FW_MODE_METEOR = 0x0A
FW_MODE_TWINKLING = 0x0B

# DAMX UI four-zone mode (0-7) -> ENEK5130 firmware mode
# Note: firmware 0x08 (Shifting) glitches on tested ENEK5130 units (ANV16S-41, PHN16S-71),
# so DAMX Shifting (mode 4) continues mapping to confirmed native Wave (0x07).
KEYBOARD_EFFECT_MAP: Dict[int, int] = {
    0: FW_MODE_STATIC,
    1: FW_MODE_BREATHING,
    2: FW_MODE_NEON,
    3: FW_MODE_WAVE,
    4: FW_MODE_WAVE,
    5: FW_MODE_ZOOM,
    6: FW_MODE_METEOR,
    7: FW_MODE_TWINKLING,
}

# Back logo effect name -> ENEK5130 firmware mode
BACK_LOGO_MODE_MAP: Dict[str, int] = {
    "static": FW_MODE_STATIC,
    "breathing": FW_MODE_BREATHING,
    "neon": FW_MODE_NEON,
}

# Linux ioctl encoding (<asm-generic/ioctl.h> & <linux/hidraw.h>)
_IOC_NRBITS = 8
_IOC_TYPEBITS = 8
_IOC_SIZEBITS = 14
_IOC_DIRBITS = 2

_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS

_IOC_WRITE = 1
_IOC_READ = 2


def _ioc(direction: int, ioc_type: str, nr: int, size: int) -> int:
    return (
        (direction << _IOC_DIRSHIFT)
        | (ord(ioc_type) << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (size << _IOC_SIZESHIFT)
    )


# struct hidraw_devinfo { __u32 bustype; __s16 vendor; __s16 product; };
HIDIOCGRAWINFO = _ioc(_IOC_READ, "H", 0x03, struct.calcsize("Ihh"))


def hidioc_sfeature(length: int) -> int:
    return _ioc(_IOC_WRITE | _IOC_READ, "H", 0x06, length)


def hidioc_gfeature(length: int) -> int:
    return _ioc(_IOC_WRITE | _IOC_READ, "H", 0x07, length)


def normalize_rgb_hex(color: str) -> Optional[str]:
    """Validate and normalize a 6-character RGB hex string to uppercase RRGGBB."""
    if not isinstance(color, str):
        return None
    cleaned = color.strip()
    if cleaned.startswith("#"):
        cleaned = cleaned[1:]
    if re.fullmatch(r"[0-9A-Fa-f]{6}", cleaned) is None:
        return None
    return cleaned.upper()


@dataclass(frozen=True)
class TargetCapabilities:
    """Capabilities reported by ENEK5130 Report 0xA3 for a lighting target."""

    target: int
    enabled: int
    max_speed: int
    zone_count: int
    mode_bitmap: int
    supported_modes: Tuple[int, ...]

    @classmethod
    def from_a3_report(cls, raw: bytes) -> "TargetCapabilities":
        if len(raw) < 9 or raw[0] != 0xA3:
            raise ValueError(f"Invalid 0xA3 report payload: {raw.hex()}")
        target = raw[1]
        enabled = raw[2]
        max_speed = raw[3]
        zone_count = raw[4]
        mode_bitmap = struct.unpack_from("<I", raw, 5)[0]
        supported_modes = tuple(bit + 1 for bit in range(32) if (mode_bitmap >> bit) & 1)
        return cls(
            target=target,
            enabled=enabled,
            max_speed=max_speed,
            zone_count=zone_count,
            mode_bitmap=mode_bitmap,
            supported_modes=supported_modes,
        )


def parse_a1_targets(raw: bytes) -> List[int]:
    """Parse Report 0xA1 (5 bytes) into a list of non-zero target IDs."""
    if len(raw) < 5 or raw[0] != 0xA1:
        raise ValueError(f"Invalid 0xA1 report payload: {raw.hex()}")
    count = min(raw[1], 3)
    return [raw[2 + i] for i in range(count) if raw[2 + i] != 0]


def build_a4_packet(
    target: int,
    mode: int,
    brightness: int,
    speed: int,
    direction: int,
    red: int,
    green: int,
    blue: int,
    zone_mask: int,
) -> bytes:
    """Validate field bounds against the ENEK5130 HID descriptor and build an 11-byte 0xA4 packet."""
    if target == TARGET_MODE_LED:
        raise ValueError("Target 0x65 (Mode/Turbo LED) is managed by EC and blocked for safety")
    if not (0 <= target <= 0xFF):
        raise ValueError(f"Invalid target: {target}")
    if not (0 <= mode <= 31):
        raise ValueError(f"Invalid mode (0..31): {mode}")
    if not (0 <= brightness <= 100):
        raise ValueError(f"Invalid brightness (0..100): {brightness}")
    if not (0 <= speed <= 255):
        raise ValueError(f"Invalid speed (0..255): {speed}")
    if not (0 <= direction <= 255):
        raise ValueError(f"Invalid direction/flag (0..255): {direction}")
    if not all(0 <= c <= 255 for c in (red, green, blue)):
        raise ValueError(f"Invalid RGB values: {red},{green},{blue}")
    if not (0 <= zone_mask <= 0xFFFF):
        raise ValueError(f"Invalid zone mask: {zone_mask:#x}")

    return bytes([
        0xA4,
        target,
        mode,
        brightness,
        speed,
        direction,
        red,
        green,
        blue,
        zone_mask & 0xFF,
        (zone_mask >> 8) & 0xFF,
    ])


class Enek5130Controller:
    """Manages ENEK5130 HID discovery, capability probing, RGB writes, and state persistence."""

    def __init__(
        self,
        state_path: str = DEFAULT_STATE_PATH,
        logger: Optional[logging.Logger] = None,
        zone_write_delay: float = 0.01,
    ) -> None:
        self.state_path = state_path
        self.log = logger or logging.getLogger("Enek5130Rgb")
        self.zone_write_delay = zone_write_delay

        self.device_path: str = ""
        self.targets: Dict[int, TargetCapabilities] = {}
        self.probed: bool = False
        self.state: Dict = {}

    # ------------------------------------------------------------------
    # Discovery & Probing
    # ------------------------------------------------------------------

    def find_candidates(self) -> List[str]:
        """Find all ENEK5130 hidraw device paths by stable sysfs identity."""
        candidates: List[str] = []
        for dev in sorted(glob.glob("/dev/hidraw*")):
            uevent_path = f"/sys/class/hidraw/{os.path.basename(dev)}/device/uevent"
            try:
                with open(uevent_path, "r", encoding="utf-8", errors="replace") as f:
                    uevent = f.read()
            except OSError:
                continue

            if ENEK5130_HID_ID in uevent or ENEK5130_HID_NAME in uevent:
                candidates.append(dev)
        return candidates

    def _verify_fd_identity(self, fd: int, device: str) -> None:
        """Double-check VID/PID on an opened hidraw file descriptor."""
        raw_info = bytearray(struct.calcsize("Ihh"))
        fcntl.ioctl(fd, HIDIOCGRAWINFO, raw_info, True)
        _bustype, vendor_s, product_s = struct.unpack("Ihh", raw_info)
        vendor = vendor_s & 0xFFFF
        product = product_s & 0xFFFF
        if vendor != VENDOR_ID or product != PRODUCT_ID:
            raise OSError(
                f"Unexpected HID device on {device}: "
                f"{vendor:04X}:{product:04X} (expected {VENDOR_ID:04X}:{PRODUCT_ID:04X})"
            )

    def _get_feature_fd(self, fd: int, report_id: int, length: int) -> bytes:
        buf = bytearray(length)
        buf[0] = report_id
        fcntl.ioctl(fd, hidioc_gfeature(length), buf, True)
        return bytes(buf)

    def _set_feature_fd(self, fd: int, payload: bytes) -> int:
        buf = ctypes.create_string_buffer(payload, len(payload))
        return fcntl.ioctl(fd, hidioc_sfeature(len(payload)), buf, True)

    def _probe_device(self, device: str) -> Dict[int, TargetCapabilities]:
        """Query Report 0xA1 and per-target capabilities via 0xA2/0xA3."""
        fd = os.open(device, os.O_RDWR)
        try:
            self._verify_fd_identity(fd, device)
            raw_a1 = self._get_feature_fd(fd, 0xA1, 5)
            target_ids = parse_a1_targets(raw_a1)
            caps: Dict[int, TargetCapabilities] = {}
            for target_id in target_ids:
                self._set_feature_fd(fd, bytes([0xA2, target_id]))
                raw_a3 = self._get_feature_fd(fd, 0xA3, 9)
                caps[target_id] = TargetCapabilities.from_a3_report(raw_a3)
            return caps
        finally:
            os.close(fd)

    def initialize(self) -> bool:
        """Discover ENEK5130, probe capabilities, and load persisted state."""
        candidates = self.find_candidates()
        self.device_path = candidates[0] if candidates else ""
        self.targets = {}
        self.probed = False
        self.load_state()

        if not candidates:
            return False

        for device in candidates:
            try:
                self.targets = self._probe_device(device)
                self.device_path = device
                self.probed = True
                summary = ", ".join(
                    f"0x{t:02X}(zones={c.zone_count},max_speed={c.max_speed},modes={list(c.supported_modes)})"
                    for t, c in self.targets.items()
                )
                self.log.info("Probed ENEK5130 on %s: %s", device, summary or "no targets")
                return True
            except Exception as exc:
                self.log.warning("ENEK5130 capability probe failed on %s: %s", device, exc)

        # Graceful fallback for ENEK5130 firmware that only supports 0xA4 writes:
        # keep keyboard lighting functional without advertising back_logo.
        self.log.info(
            "Falling back to keyboard-only ENEK5130 mode on %s (probe unavailable)",
            self.device_path,
        )
        return True

    # ------------------------------------------------------------------
    # Capabilities helpers
    # ------------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        return bool(self.device_path)

    @property
    def has_keyboard(self) -> bool:
        if not self.is_available:
            return False
        if not self.probed:
            return True
        return TARGET_KEYBOARD in self.targets

    @property
    def has_back_logo(self) -> bool:
        return self.is_available and self.probed and (TARGET_BACK_LOGO in self.targets)

    @property
    def keyboard_max_speed(self) -> int:
        caps = self.targets.get(TARGET_KEYBOARD)
        if caps and caps.max_speed > 0:
            return caps.max_speed
        return 9

    @property
    def back_logo_max_speed(self) -> int:
        caps = self.targets.get(TARGET_BACK_LOGO)
        if caps and caps.max_speed > 0:
            return caps.max_speed
        return 5

    @property
    def back_logo_supported_modes(self) -> List[str]:
        if not self.has_back_logo:
            return []
        caps = self.targets[TARGET_BACK_LOGO]
        return [
            name
            for name, fw_mode in BACK_LOGO_MODE_MAP.items()
            if fw_mode in caps.supported_modes
        ]

    @property
    def has_back_logo_effects(self) -> bool:
        modes = self.back_logo_supported_modes
        return any(m != "static" for m in modes)

    # ------------------------------------------------------------------
    # Low-level 0xA4 transport
    # ------------------------------------------------------------------

    def _validate_against_caps(self, target: int, fw_mode: int, speed: int) -> Tuple[bool, int]:
        """Validate mode against probed bitmap and clamp speed to firmware max_speed."""
        caps = self.targets.get(target)
        if caps is None:
            return True, speed

        if caps.supported_modes and fw_mode not in caps.supported_modes:
            self.log.error(
                "ENEK5130 mode 0x%02x is not supported by target 0x%02x (supported: %s)",
                fw_mode,
                target,
                list(caps.supported_modes),
            )
            return False, speed

        clamped_speed = min(max(0, speed), caps.max_speed) if caps.max_speed > 0 else 0
        if clamped_speed != speed:
            self.log.debug(
                "Clamped ENEK5130 speed for target 0x%02x from %d to %d (max_speed=%d)",
                target,
                speed,
                clamped_speed,
                caps.max_speed,
            )
        return True, clamped_speed

    def send_a4(
        self,
        target: int,
        fw_mode: int,
        brightness: int,
        speed: int,
        direction: int,
        red: int,
        green: int,
        blue: int,
        zone_mask: int,
    ) -> bool:
        """Validate and transmit an 11-byte ENEK5130 0xA4 Feature Report."""
        ok, clamped_speed = self._validate_against_caps(target, fw_mode, speed)
        if not ok:
            return False

        try:
            packet = build_a4_packet(
                target=target,
                mode=fw_mode,
                brightness=brightness,
                speed=clamped_speed,
                direction=direction,
                red=red,
                green=green,
                blue=blue,
                zone_mask=zone_mask,
            )
        except ValueError as exc:
            self.log.error("Invalid ENEK5130 packet: %s", exc)
            return False

        candidates = self.find_candidates()
        if self.device_path and self.device_path not in candidates:
            candidates.insert(0, self.device_path)

        if not candidates:
            self.log.debug("ENEK5130 HID RGB device not found")
            return False

        for device in candidates:
            try:
                fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
                try:
                    self._verify_fd_identity(fd, device)
                    ret = self._set_feature_fd(fd, packet)
                    self.log.info(
                        "Set ENEK5130 HID RGB via %s report=%s ret=%s",
                        device,
                        " ".join(f"{b:02x}" for b in packet),
                        ret,
                    )
                    self.device_path = device
                    return True
                finally:
                    os.close(fd)
            except Exception as exc:
                self.log.warning("Failed ENEK5130 HID RGB candidate %s: %s", device, exc)

        return False

    # ------------------------------------------------------------------
    # High-level Keyboard RGB (0x21)
    # ------------------------------------------------------------------

    def set_keyboard_per_zone(
        self,
        zones: List[str],
        brightness: int,
        *,
        persist: bool = True,
    ) -> bool:
        """Set all 4 ENEK5130 keyboard zones to individual static RGB colors."""
        if not self.has_keyboard:
            return False
        if len(zones) != 4:
            self.log.error("Expected 4 zone colors, got %d", len(zones))
            return False
        if isinstance(brightness, bool) or not isinstance(brightness, int) or not (0 <= brightness <= 100):
            self.log.error("Invalid ENEK5130 brightness: %s", brightness)
            return False

        normalized_zones: List[str] = []
        for idx, z in enumerate(zones, 1):
            nz = normalize_rgb_hex(z)
            if nz is None:
                self.log.error("Invalid hex color for zone %d: %s", idx, z)
                return False
            normalized_zones.append(nz)

        zone_masks = (0x01, 0x02, 0x04, 0x08)
        for i, (zone_hex, zone_mask) in enumerate(zip(normalized_zones, zone_masks)):
            red = int(zone_hex[0:2], 16)
            green = int(zone_hex[2:4], 16)
            blue = int(zone_hex[4:6], 16)
            if not self.send_a4(
                TARGET_KEYBOARD,
                FW_MODE_STATIC,
                brightness,
                0,
                0,
                red,
                green,
                blue,
                zone_mask,
            ):
                return False
            if self.zone_write_delay > 0 and i + 1 < len(zone_masks):
                time.sleep(self.zone_write_delay)

        if persist:
            kb_state = self.state.setdefault("keyboard", {})
            kb_state["kind"] = "per_zone"
            kb_state["per_zone"] = {
                "zones": normalized_zones,
                "brightness": brightness,
            }
            # Keep four_zone summary consistent when all 4 zones share a single color
            if len(set(normalized_zones)) == 1:
                c = normalized_zones[0]
                kb_state["four_zone"] = {
                    "mode": 0,
                    "speed": kb_state.get("four_zone", {}).get("speed", 5),
                    "brightness": brightness,
                    "direction": kb_state.get("four_zone", {}).get("direction", 1),
                    "red": int(c[0:2], 16),
                    "green": int(c[2:4], 16),
                    "blue": int(c[4:6], 16),
                }
            self.save_state()

        return True

    def set_keyboard_effect(
        self,
        mode: int,
        speed: int,
        brightness: int,
        direction: int,
        red: int,
        green: int,
        blue: int,
        *,
        persist: bool = True,
    ) -> bool:
        """Set ENEK5130 keyboard static (mode=0) or native dynamic effect (mode=1..7)."""
        if not self.has_keyboard:
            return False

        fw_mode = KEYBOARD_EFFECT_MAP.get(mode)
        if fw_mode is None:
            self.log.error("Unsupported DAMX keyboard lighting mode: %s", mode)
            return False

        if mode == 0:
            hid_speed = 0
            hid_direction = 0
        elif fw_mode in (FW_MODE_BREATHING, FW_MODE_NEON):
            hid_speed = min(self.keyboard_max_speed, max(0, speed))
            hid_direction = direction
        else:
            hid_speed = min(self.keyboard_max_speed, max(1, speed))
            hid_direction = direction

        if not self.send_a4(
            TARGET_KEYBOARD,
            fw_mode,
            brightness,
            hid_speed,
            hid_direction,
            red,
            green,
            blue,
            0x0F,
        ):
            return False

        if persist:
            kb_state = self.state.setdefault("keyboard", {})
            kb_state["kind"] = "four_zone"
            kb_state["four_zone"] = {
                "mode": mode,
                "speed": speed,
                "brightness": brightness,
                "direction": direction,
                "red": red,
                "green": green,
                "blue": blue,
            }
            if mode == 0:
                hex_color = f"{red:02X}{green:02X}{blue:02X}"
                kb_state["per_zone"] = {
                    "zones": [hex_color, hex_color, hex_color, hex_color],
                    "brightness": brightness,
                }
            self.save_state()

        return True

    # ------------------------------------------------------------------
    # High-level Back Logo / Lid Logo RGB (0x83)
    # ------------------------------------------------------------------

    def set_back_logo(
        self,
        color: str,
        brightness: int,
        enabled: bool,
        mode: str = "static",
        speed: int = 3,
        *,
        persist: bool = True,
    ) -> bool:
        """Set ENEK5130 rear lid logo RGB (target 0x83): off, static, breathing, or neon."""
        if not self.has_back_logo:
            return False

        normalized = normalize_rgb_hex(color)
        if normalized is None:
            self.log.error("Invalid back logo color: %s. Must be hexadecimal RRGGBB.", color)
            return False

        if isinstance(brightness, bool) or not isinstance(brightness, int) or not (0 <= brightness <= 100):
            self.log.error("Invalid back logo brightness (0..100): %s", brightness)
            return False

        if not isinstance(enabled, bool):
            self.log.error("Invalid back logo enabled value: %s", enabled)
            return False

        mode_key = str(mode).strip().lower() if mode is not None else "static"
        if mode_key not in BACK_LOGO_MODE_MAP:
            self.log.error(
                "Invalid back logo mode '%s'. Expected one of: %s",
                mode,
                ", ".join(BACK_LOGO_MODE_MAP.keys()),
            )
            return False

        if isinstance(speed, bool) or not isinstance(speed, int) or not (0 <= speed <= self.back_logo_max_speed):
            self.log.error(
                "Invalid back logo speed: %s (expected 0..%d)",
                speed,
                self.back_logo_max_speed,
            )
            return False

        red = int(normalized[0:2], 16)
        green = int(normalized[2:4], 16)
        blue = int(normalized[4:6], 16)

        if not enabled:
            sent = self.send_a4(
                TARGET_BACK_LOGO,
                FW_MODE_OFF,
                0,
                0,
                0,
                0,
                0,
                0,
                0x01,
            )
        else:
            fw_mode = BACK_LOGO_MODE_MAP[mode_key]
            hid_speed = 0 if fw_mode == FW_MODE_STATIC else speed
            sent = self.send_a4(
                TARGET_BACK_LOGO,
                fw_mode,
                brightness,
                hid_speed,
                0x01,
                red,
                green,
                blue,
                0x01,
            )

        if not sent:
            return False

        if persist:
            self.state["back_logo"] = {
                "color": normalized,
                "brightness": brightness,
                "enabled": enabled,
                "mode": mode_key,
                "speed": speed,
            }
            self.save_state()

        return True

    # ------------------------------------------------------------------
    # State persistence & readback helpers
    # ------------------------------------------------------------------

    def load_state(self) -> Dict:
        """Load persisted ENEK5130 lighting state from disk if present."""
        if not self.state_path or not os.path.exists(self.state_path):
            self.state = {}
            return self.state

        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.state = loaded
            else:
                self.log.warning("Ignoring malformed ENEK5130 state file: %s", self.state_path)
                self.state = {}
        except Exception as exc:
            self.log.warning("Failed to load ENEK5130 state from %s: %s", self.state_path, exc)
            self.state = {}
        return self.state

    def save_state(self) -> bool:
        """Atomically persist ENEK5130 lighting state to disk."""
        if not self.state_path:
            return False
        try:
            parent = os.path.dirname(self.state_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = f"{self.state_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2, sort_keys=True)
                f.write("\n")
            os.replace(tmp_path, self.state_path)
            return True
        except Exception as exc:
            self.log.error("Failed to save ENEK5130 state to %s: %s", self.state_path, exc)
            return False

    def restore_state(self) -> Dict[str, bool]:
        """Reapply persisted keyboard and back-logo settings on daemon startup."""
        results = {"keyboard": False, "back_logo": False}
        if not self.is_available or not self.state:
            return results

        kb = self.state.get("keyboard")
        if isinstance(kb, dict) and self.has_keyboard:
            kind = kb.get("kind")
            try:
                if kind == "per_zone" and isinstance(kb.get("per_zone"), dict):
                    pz = kb["per_zone"]
                    results["keyboard"] = self.set_keyboard_per_zone(
                        list(pz["zones"]),
                        int(pz["brightness"]),
                        persist=False,
                    )
                elif kind == "four_zone" and isinstance(kb.get("four_zone"), dict):
                    fz = kb["four_zone"]
                    results["keyboard"] = self.set_keyboard_effect(
                        int(fz["mode"]),
                        int(fz["speed"]),
                        int(fz["brightness"]),
                        int(fz["direction"]),
                        int(fz["red"]),
                        int(fz["green"]),
                        int(fz["blue"]),
                        persist=False,
                    )
            except Exception as exc:
                self.log.warning("Failed to restore persisted ENEK5130 keyboard lighting: %s", exc)

        logo = self.state.get("back_logo")
        if isinstance(logo, dict) and self.has_back_logo:
            try:
                results["back_logo"] = self.set_back_logo(
                    str(logo.get("color", "FFFFFF")),
                    int(logo.get("brightness", 100)),
                    bool(logo.get("enabled", True)),
                    mode=str(logo.get("mode", "static")),
                    speed=int(logo.get("speed", 3)),
                    persist=False,
                )
            except Exception as exc:
                self.log.warning("Failed to restore persisted ENEK5130 back logo lighting: %s", exc)

        return results

    def get_per_zone_string(self) -> str:
        """Return DAMX-formatted per_zone_mode string from persisted state, or ''."""
        kb = self.state.get("keyboard")
        if not isinstance(kb, dict):
            return ""
        pz = kb.get("per_zone")
        if not isinstance(pz, dict):
            return ""
        zones = pz.get("zones")
        brightness = pz.get("brightness")
        if not isinstance(zones, list) or len(zones) != 4 or not isinstance(brightness, int):
            return ""
        return f"{zones[0]},{zones[1]},{zones[2]},{zones[3]},{brightness}"

    def get_four_zone_string(self) -> str:
        """Return DAMX-formatted four_zone_mode string from persisted state, or ''."""
        kb = self.state.get("keyboard")
        if not isinstance(kb, dict):
            return ""
        fz = kb.get("four_zone")
        if not isinstance(fz, dict):
            return ""
        try:
            return (
                f"{int(fz['mode'])},{int(fz['speed'])},{int(fz['brightness'])},"
                f"{int(fz['direction'])},{int(fz['red'])},{int(fz['green'])},{int(fz['blue'])}"
            )
        except (KeyError, TypeError, ValueError):
            return ""

    def get_back_logo_color_string(self) -> str:
        """Return DAMX-formatted back_logo_color string ('RRGGBB,brightness,enable') from state."""
        logo = self.state.get("back_logo")
        if not isinstance(logo, dict):
            return ""
        color = normalize_rgb_hex(str(logo.get("color", "")))
        brightness = logo.get("brightness")
        enabled = logo.get("enabled")
        if color is None or not isinstance(brightness, int) or not isinstance(enabled, bool):
            return ""
        return f"{color},{brightness},{1 if enabled else 0}"

    def get_back_logo_effect_dict(self) -> Dict:
        """Return back logo effect state and firmware capabilities for GUI."""
        logo = self.state.get("back_logo") if isinstance(self.state.get("back_logo"), dict) else {}
        supported = self.back_logo_supported_modes
        mode = str(logo.get("mode", "static")).lower()
        if supported and mode not in supported:
            mode = supported[0]
        max_speed = self.back_logo_max_speed
        raw_speed = logo.get("speed", min(3, max_speed))
        speed = min(max(0, int(raw_speed)), max_speed) if isinstance(raw_speed, int) and not isinstance(raw_speed, bool) else min(3, max_speed)
        return {
            "mode": mode,
            "speed": speed,
            "max_speed": max_speed,
            "supported_modes": supported,
        }
