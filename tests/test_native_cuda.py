import os
import unittest

import torch

from native import load_native_cuda_library, unpack_int5, unpack_int6, unpack_int7


def _pack_codes(codes):
    if len(codes) % 4:
        raise ValueError("code count must be a multiple of four")
    packed = bytearray()
    for offset in range(0, len(codes), 4):
        word = 0
        for index, code in enumerate(codes[offset : offset + 4]):
            if not -32 <= code <= 31:
                raise ValueError("INT6 code out of range")
            word |= (code & 0x3F) << (6 * index)
        packed.extend((word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF))
    return packed


def _pack_w5_codes(codes):
    if len(codes) % 8:
        raise ValueError("code count must be a multiple of eight")
    packed = bytearray()
    for offset in range(0, len(codes), 8):
        word = 0
        for index, code in enumerate(codes[offset : offset + 8]):
            if not -16 <= code <= 15:
                raise ValueError("INT5 code out of range")
            word |= (code & 0x1F) << (5 * index)
        packed.extend(
            (
                word & 0xFF,
                (word >> 8) & 0xFF,
                (word >> 16) & 0xFF,
                (word >> 24) & 0xFF,
                (word >> 32) & 0xFF,
            )
        )
    return packed


def _pack_w7_codes(codes):
    if len(codes) % 8:
        raise ValueError("code count must be a multiple of eight")
    packed = bytearray()
    for offset in range(0, len(codes), 8):
        word = 0
        for index, code in enumerate(codes[offset : offset + 8]):
            if not -64 <= code <= 63:
                raise ValueError("INT7 code out of range")
            word |= (code & 0x7F) << (7 * index)
        packed.extend((word >> (8 * index)) & 0xFF for index in range(7))
    return packed


def _reference_decode(packed_cpu, rows, groups_per_row):
    values = []
    flat = packed_cpu.tolist()
    for row in range(rows):
        row_start = row * groups_per_row * 3
        for group in range(groups_per_row):
            offset = row_start + group * 3
            word = flat[offset] | (flat[offset + 1] << 8) | (flat[offset + 2] << 16)
            for index in range(4):
                value = (word >> (6 * index)) & 0x3F
                values.append(value if value < 32 else value - 64)
    return torch.tensor(values, dtype=torch.int8).reshape(rows, groups_per_row * 4)


def _reference_decode_w5(packed_cpu, rows, groups_per_row):
    values = []
    flat = packed_cpu.tolist()
    for row in range(rows):
        row_start = row * groups_per_row * 5
        for group in range(groups_per_row):
            offset = row_start + group * 5
            word = sum(flat[offset + index] << (8 * index) for index in range(5))
            for index in range(8):
                value = (word >> (5 * index)) & 0x1F
                values.append(value if value < 16 else value - 32)
    return torch.tensor(values, dtype=torch.int8).reshape(rows, groups_per_row * 8)


def _reference_decode_w7(packed_cpu, rows, groups_per_row):
    values = []
    flat = packed_cpu.tolist()
    for row in range(rows):
        row_start = row * groups_per_row * 7
        for group in range(groups_per_row):
            offset = row_start + group * 7
            word = sum(flat[offset + index] << (8 * index) for index in range(7))
            for index in range(8):
                value = (word >> (7 * index)) & 0x7F
                values.append(value if value < 64 else value - 128)
    return torch.tensor(values, dtype=torch.int8).reshape(rows, groups_per_row * 8)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestNativeCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("POTATOFORGE_CUDA_LIBRARY")
        cls.library = load_native_cuda_library(path) if path else load_native_cuda_library()
        if cls.library is None:
            raise unittest.SkipTest("standalone PotatoForge CUDA library is unavailable")
        cls.device = torch.device("cuda")

    def test_boundary_codes_and_cross_group_bytes_decode_exactly(self):
        codes = [
            -32,
            -31,
            -1,
            0,
            1,
            30,
            31,
            -17,
            16,
            -8,
            7,
            23,
        ]
        packed_cpu = torch.tensor(_pack_codes(codes), dtype=torch.uint8)
        packed = packed_cpu.to(self.device).reshape(1, -1).contiguous()
        actual = unpack_int6(packed, self.library)
        torch.cuda.synchronize(self.device)
        expected = _reference_decode(packed_cpu, 1, 3).to(self.device)
        self.assertTrue(torch.equal(actual, expected))

    def test_random_matrix_matches_reference(self):
        torch.manual_seed(1234)
        rows = 5
        groups_per_row = 7
        codes = torch.randint(-32, 32, (rows, groups_per_row * 4), dtype=torch.int16)
        packed_cpu = torch.tensor(
            sum(
                (
                    list(_pack_codes(row.tolist()))
                    for row in codes
                ),
                []
            ),
            dtype=torch.uint8,
        )
        packed = packed_cpu.to(self.device).reshape(rows, groups_per_row * 3).contiguous()
        actual = unpack_int6(packed, self.library)
        torch.cuda.synchronize(self.device)
        expected = _reference_decode(packed_cpu, rows, groups_per_row).to(self.device)
        self.assertTrue(torch.equal(actual, expected))

    def test_non_default_current_stream_orders_native_work(self):
        codes = [0, 1, -1, 31] * 2
        packed_cpu = torch.tensor(_pack_codes(codes), dtype=torch.uint8)
        expected = _reference_decode(packed_cpu, 1, 2).to(torch.int16)
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            packed = packed_cpu.to(self.device).reshape(1, -1).contiguous()
            packed = packed.clone()
            decoded = unpack_int6(packed, self.library)
            consumed = decoded.to(torch.int16) + 1
        stream.synchronize()
        self.assertTrue(torch.equal((consumed - 1).cpu(), expected))

    def test_w5_boundary_codes_cover_every_signed_pattern(self):
        codes = list(range(-16, 16))
        packed_cpu = torch.tensor(_pack_w5_codes(codes), dtype=torch.uint8)
        packed = packed_cpu.to(self.device).reshape(1, -1).contiguous()
        actual = unpack_int5(packed, self.library)
        torch.cuda.synchronize(self.device)
        expected = _reference_decode_w5(packed_cpu, 1, 4).to(self.device)
        self.assertTrue(torch.equal(actual, expected))

    def test_w5_random_matrix_matches_reference(self):
        torch.manual_seed(5678)
        rows = 5
        groups_per_row = 7
        codes = torch.randint(-16, 16, (rows, groups_per_row * 8), dtype=torch.int16)
        packed_cpu = torch.tensor(
            sum((list(_pack_w5_codes(row.tolist())) for row in codes), []),
            dtype=torch.uint8,
        )
        packed = packed_cpu.to(self.device).reshape(rows, groups_per_row * 5).contiguous()
        actual = unpack_int5(packed, self.library)
        torch.cuda.synchronize(self.device)
        expected = _reference_decode_w5(packed_cpu, rows, groups_per_row).to(self.device)
        self.assertTrue(torch.equal(actual, expected))

    def test_w5_non_default_current_stream_orders_native_work(self):
        codes = [0, 1, -1, 15, -16, 7, -8, 3]
        packed_cpu = torch.tensor(_pack_w5_codes(codes), dtype=torch.uint8)
        expected = _reference_decode_w5(packed_cpu, 1, 1).to(torch.int16)
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            packed = packed_cpu.to(self.device).reshape(1, -1).contiguous()
            packed = packed.clone()
            decoded = unpack_int5(packed, self.library)
            consumed = decoded.to(torch.int16) + 1
        stream.synchronize()
        self.assertTrue(torch.equal((consumed - 1).cpu(), expected))

    def test_w7_boundary_codes_cover_every_signed_pattern(self):
        codes = list(range(-64, 64))
        packed_cpu = torch.tensor(_pack_w7_codes(codes), dtype=torch.uint8)
        packed = packed_cpu.to(self.device).reshape(1, -1).contiguous()
        actual = unpack_int7(packed, self.library)
        torch.cuda.synchronize(self.device)
        expected = _reference_decode_w7(packed_cpu, 1, 16).to(self.device)
        self.assertTrue(torch.equal(actual, expected))

    def test_w7_random_matrix_matches_reference(self):
        torch.manual_seed(9012)
        rows = 5
        groups_per_row = 7
        codes = torch.randint(-64, 64, (rows, groups_per_row * 8), dtype=torch.int16)
        packed_cpu = torch.tensor(
            sum((list(_pack_w7_codes(row.tolist())) for row in codes), []),
            dtype=torch.uint8,
        )
        packed = packed_cpu.to(self.device).reshape(rows, groups_per_row * 7).contiguous()
        actual = unpack_int7(packed, self.library)
        torch.cuda.synchronize(self.device)
        expected = _reference_decode_w7(packed_cpu, rows, groups_per_row).to(self.device)
        self.assertTrue(torch.equal(actual, expected))

    def test_w7_cross_byte_fields_decode_exactly(self):
        codes = [-64, -63, -1, 0, 1, 62, 63, 17]
        packed_cpu = torch.tensor(_pack_w7_codes(codes), dtype=torch.uint8)
        packed = packed_cpu.to(self.device).reshape(1, -1).contiguous()
        actual = unpack_int7(packed, self.library)
        torch.cuda.synchronize(self.device)
        expected = _reference_decode_w7(packed_cpu, 1, 1).to(self.device)
        self.assertTrue(torch.equal(actual, expected))

    def test_w7_non_default_current_stream_orders_native_work(self):
        codes = [0, 1, -1, 63, -64, 17, -23, 5]
        packed_cpu = torch.tensor(_pack_w7_codes(codes), dtype=torch.uint8)
        expected = _reference_decode_w7(packed_cpu, 1, 1).to(torch.int16)
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            packed = packed_cpu.to(self.device).reshape(1, -1).contiguous()
            packed = packed.clone()
            decoded = unpack_int7(packed, self.library)
            consumed = decoded.to(torch.int16) + 1
        stream.synchronize()
        self.assertTrue(torch.equal((consumed - 1).cpu(), expected))


if __name__ == "__main__":
    unittest.main()
