// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/artifact/gguf_reader_test.cpp - the reader refuses what it cannot arbitrate (synthetic GGUF, no model,
// no GPU).
//
//   1. two tensors with distinct names: the file opens and find() sees both;
//   2. the same name twice: refused at open, and the error names the tensor and the file - GGUF has no
//      index to say which of the two a name means, and find() is first-match, so the alternative is a
//      lookup that silently picks by position.
//   3. no tensors, and the file ends at its header, before the 32-byte-aligned data start: the file opens,
//      with data_start() clamped to the file size.  A split model's first shard can hold metadata only and
//      end unpadded (unsloth's UD-Q5_K_XL shard 1 ends 6 bytes before its aligned data start; llama.cpp's
//      gguf-py reads it); nothing is ever read from its data section.
//   4. one tensor, and the file ends at its header: still refused at open ("data section starts past EOF").
//
// The fixture is a minimal GGUF v3 written here (header, no metadata, two F32[8] tensors, 32-byte
// alignment), so the test needs neither gguf-py nor a shard. The file is closed before it is removed.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/dequant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// A GGUF v3 file of F32[8] tensors named `names`, laid out 32 bytes apart from a 32-byte-aligned data start.
// `header_only`: the file ends right after the tensor directory - no alignment padding, no data.
std::filesystem::path write_gguf(const std::vector<std::string>& names, bool header_only = false) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, names.size());  // n_tensors
    put<uint64_t>(b, 0);             // n_kv
    for (size_t i = 0; i < names.size(); ++i) {
        put_str(b, names[i]);
        put<uint32_t>(b, 1);         // n_dims
        put<uint64_t>(b, 8);
        put<uint32_t>(b, 0);         // F32
        put<uint64_t>(b, 32 * i);    // offset from data_start
    }
    if (!header_only) b.resize((b.size() + 31) / 32 * 32 + 32 * names.size(), 0);
    const auto path = std::filesystem::temp_directory_path() / "strata_gguf_reader_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    return path;
}

// A GGUF v3 file with one tensor of any type/shape and `data_bytes` bytes of zeroed data after the
// 32-byte-aligned data start.
std::filesystem::path write_tensor_gguf(const std::string& name, uint32_t type, const std::vector<uint64_t>& shape,
                                        uint64_t offset, uint64_t data_bytes) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);  // n_tensors
    put<uint64_t>(b, 0);  // n_kv
    put_str(b, name);
    put<uint32_t>(b, (uint32_t) shape.size());
    for (uint64_t d : shape) put<uint64_t>(b, d);
    put<uint32_t>(b, type);
    put<uint64_t>(b, offset);
    b.resize((b.size() + 31) / 32 * 32 + (size_t) data_bytes, 0);
    const auto path = std::filesystem::temp_directory_path() / "strata_gguf_reader_type_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path;
}
}  // namespace

int main() {
    std::printf("gguf_reader_test\n");
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_k.weight"});
        std::string err;
        size_t n = 0;
        bool both = false;
        try {
            strata::GgufFile g(path.string());
            n = g.tensors().size();
            both = g.find("blk.0.attn_q.weight") && g.find("blk.0.attn_k.weight");
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 2 && both, "distinct names: the file opens and find() sees both tensors");
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_q.weight"});
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(!err.empty(), "the same name twice: refused at open");
        check(err.find("blk.0.attn_q.weight") != std::string::npos, "  the error names the tensor");
        check(err.find(path.filename().string()) != std::string::npos, "  the error names the file");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        const auto path = write_gguf({}, true);   // 24 bytes: the aligned data start (32) is past EOF
        std::string err;
        uint64_t size = 0, start = 1;
        size_t n = 1;
        try {
            strata::GgufFile g(path.string());
            size = g.file_size();
            start = g.data_start();
            n = g.tensors().size();
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 0, "no tensors, ends before the aligned data start: the file opens");
        check(err.empty() && start == size, "  data_start() is the file size (nothing to read past it)");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight"}, true);
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.find("data section starts past EOF") != std::string::npos,
              "one tensor, ends before the aligned data start: refused at open");
    }
    {
        // MXFP4 (GGUF type 39): 32 values in 17 bytes = one E8M0 scale byte + 16 nibble bytes.
        int elems = 0, bytes = 0;
        const bool geom = strata::block_geometry(39, elems, bytes) && elems == 32 && bytes == 17;
        check(geom, "mxfp4 block_geometry: 32 values, 17 bytes");
        strata::TensorInfo t;
        t.type = 39;
        t.shape = {256};
        check(strata::tensor_payload_bytes(t) == 8 * 17, "mxfp4 payload bytes: [256] -> 8 blocks * 17 = 136");
        t.shape = {64, 3};
        check(strata::tensor_payload_bytes(t) == 6 * 17, "mxfp4 payload bytes: [64, 3] -> 6 blocks * 17 = 102");
        t.shape = {48};
        check(strata::tensor_payload_bytes(t) == 0, "mxfp4 payload bytes: dim0 not a multiple of 32 -> 0");
    }
    {
        const std::string name = "blk.0.ffn_gate_exps.weight";
        const auto path = write_tensor_gguf(name, 39, {64}, 0, 34);
        bool found = false, payload_ok = false, bounds_ok = false;
        try {
            strata::GgufModel m({path.string()});
            const strata::TensorInfo* t = m.find(name);
            found = t != nullptr && t->type == 39 && t->shape.size() == 1 && t->shape[0] == 64;
            payload_ok = t != nullptr && strata::tensor_payload_bytes(*t) == 2 * 17;
            bounds_ok = t != nullptr && m.in_bounds(*t, 0);
        } catch (const std::exception& e) {
            std::printf("  (%s)\n", e.what());
        }
        std::filesystem::remove(path);
        check(found, "mxfp4 model: GgufModel opens a type-39 tensor of shape [64]");
        check(payload_ok, "mxfp4 model: tensor_payload_bytes is 2 blocks * 17 = 34");
        check(bounds_ok, "mxfp4 model: in_bounds accepts the 34-byte payload");
    }
    {
        const std::string name = "blk.0.ffn_gate_exps.weight";
        const auto path = write_tensor_gguf(name, 39, {64}, 0, 33);
        bool rejected = false;
        try {
            strata::GgufModel m({path.string()});
            const strata::TensorInfo* t = m.find(name);
            rejected = t != nullptr && !m.in_bounds(*t, 0);
        } catch (...) {
        }
        std::filesystem::remove(path);
        check(rejected, "mxfp4 model: in_bounds rejects a payload one byte short");
    }
    {
        // Dequantization: doubled E2M1 codebook (0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12), doubled because
        // the E8M0 scale is halved: d = 2^(e-128). Low nibble is element j, high nibble element j+16.
        uint8_t blk[17] = {127};  // d = 2^-1 = 0.5
        for (int j = 0; j < 16; ++j) blk[1 + j] = (uint8_t) ((j & 0x0F) | (((15 - j) & 0x0F) << 4));
        const float want[32] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f, 6.0f,
                                0.0f,  -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
                                -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
                                6.0f,  4.0f,  3.0f,  2.0f,  1.5f,  1.0f,  0.5f, 0.0f};
        float got[32];
        strata::dequantize_mxfp4(blk, got);
        bool same = true;
        for (int j = 0; j < 32; ++j) same = same && got[j] == want[j];
        check(same, "mxfp4 dequant: e=127 (scale 0.5), all codes, split-nibble order");
    }
    {
        uint8_t blk[17] = {130};  // d = 2^(130-128) = 4
        for (int j = 0; j < 16; ++j) blk[1 + j] = (uint8_t) (((15 - j) & 0x0F) | ((j & 0x0F) << 4));
        const float want[32] = {-48.0f, -32.0f, -24.0f, -16.0f, -12.0f, -8.0f, -4.0f, 0.0f,
                                48.0f,  32.0f,  24.0f,  16.0f,  12.0f,  8.0f,  4.0f, 0.0f,
                                0.0f,   4.0f,   8.0f,   12.0f,  16.0f,  24.0f,  32.0f, 48.0f,
                                0.0f,   -4.0f,  -8.0f,  -12.0f, -16.0f, -24.0f, -32.0f, -48.0f};
        float got[32];
        strata::dequantize_mxfp4(blk, got);
        bool same = true;
        for (int j = 0; j < 32; ++j) same = same && got[j] == want[j];
        check(same, "mxfp4 dequant: e=130 (non-unit scale 4), reversed nibbles");
    }
    {
        uint8_t blk[17];
        std::memset(blk + 1, 0x71, 16);  // low code 1 (+1), high code 7 (+12)
        float got[32];
        bool ok = true;
        for (uint8_t e = 0; e < 2; ++e) {
            blk[0] = e;  // e=0 -> 2^-128 and e=1 -> 2^-127, both subnormal
            strata::dequantize_mxfp4(blk, got);
            const float d = std::ldexp(1.0f, (int) e - 128);
            for (int j = 0; j < 16; ++j) ok = ok && got[j] == d && got[j + 16] == 12.0f * d;
        }
        check(ok, "mxfp4 dequant: e=0/1 subnormal scales 2^-128 and 2^-127");
    }
    std::printf(g_fail ? "gguf_reader_test: %d FAILED\n" : "gguf_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
