"""Explicit wire quantization and a bounded, non-flashing board diagnostic client."""
from itertools import permutations
import math
import time

import numpy as np


def quantize_input(feature, minimum, maximum):
    if not math.isfinite(minimum) or not math.isfinite(maximum) or maximum <= minimum:
        raise ValueError('Invalid compiler input range')
    x = np.asarray(feature, np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite input feature')
    return np.rint(np.clip((x - minimum) / (maximum - minimum), 0, 1) * 255).astype(np.uint8)


def pack_masks(masks):
    masks = np.asarray(masks, np.float32)
    maximum = max(float(masks.max()), 1e-4)
    return np.rint(np.clip(masks / maximum, 0, 1) * 255).astype(np.uint8), maximum


def unpack_masks(payload, maximum, permutation=(0, 1, 2)):
    if len(payload) != 12288 or sorted(permutation) != [0, 1, 2] or not math.isfinite(maximum) or maximum <= 0:
        raise ValueError('Invalid full-resolution B32 response')
    aligned = np.frombuffer(payload, np.uint8).reshape(3, 128, 32).astype(np.float32) * (maximum / 255)
    raw = np.empty_like(aligned)
    for identity, physical in enumerate(permutation):
        raw[physical] = aligned[identity]
    return raw


class BoardClient:
    """Uses existing PING/RESET_LOCK/B32 protocol; never resets or flashes the board.

    A PONG does not authenticate resident model or firmware. Report that limitation.
    """
    def __init__(self, port='COM4'):
        import serial
        self.serial = serial.Serial()
        self.serial.port, self.serial.timeout = port, 0.2
        self.serial.rts = self.serial.dtr = False
        self.serial.open()
        self.baudrate = None
        for baud in (500000, 115200):
            self.serial.baudrate = baud
            self.serial.reset_input_buffer()
            self.serial.write(b'\nPING\n')
            response = self._line('PONG_K210', 1.2)
            if response:
                self.baudrate = baud
                break
        if self.baudrate is None:
            self.close()
            raise RuntimeError('No PONG_K210; resident diagnostic firmware not confirmed')

    def _line(self, prefix, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self.serial.readline().decode('ascii', errors='replace').strip()
            if line.startswith(prefix):
                return line
        return ''

    def infer(self, tensor):
        if tensor.shape != (128, 32) or tensor.dtype != np.uint8:
            raise ValueError('Board input must be uint8 [128,32]')
        self.serial.reset_input_buffer()
        self.serial.write(b'\nRESET_LOCK\n')
        if not self._line('LOCK_RESET_OK', 1):
            raise RuntimeError('Cannot reset tracker for raw-core diagnostic')
        start = time.perf_counter()
        payload = b'B32\n' + tensor.tobytes()
        for offset in range(0, len(payload), 1024):
            self.serial.write(payload[offset:offset + 1024])
            self.serial.flush()
            time.sleep(0.003)
        header = self._line('R32|', 5)
        if not header:
            raise RuntimeError('No B32 response')
        fields = header.split('|')
        data = bytearray()
        deadline = time.monotonic() + 5
        while len(data) < 12288 and time.monotonic() < deadline:
            data.extend(self.serial.read(12288 - len(data)))
        permutation = list(permutations(range(3)))[int(fields[4])] if len(fields) > 4 else (0, 1, 2)
        raw = unpack_masks(data, float(fields[1]), permutation)
        return raw, {'kpu_ms': float(fields[2]), 'chip_ms': float(fields[3]),
                     'roundtrip_ms': (time.perf_counter() - start) * 1000,
                     'resident_model_verified': False, 'resident_transport_max_scan_verified': False}

    def close(self):
        self.serial.close()
