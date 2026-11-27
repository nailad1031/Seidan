#include "strata/glm/model.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
void check(bool ok, const std::string& msg) { if (!ok) throw std::runtime_error(msg); }
// Independent binary GGUF header walk, not the old Qwen reader/architecture guard.
// Tensor payload is never read here. Compare EVERY original descriptor against the
// canonical TSV written by tools/gguf_reader.py through tools/glm_pack.py.
class Header {
    std::ifstream f;
    uint64_t limit;
public:
    explicit Header(const strata::glm::ShardInfo& shard) : f(shard.path, std::ios::binary), limit(shard.bytes) {
        check(bool(f), "cannot open shard header");
    }
    uint64_t pos() { auto p = f.tellg(); check(p >= 0, "invalid GGUF position"); return uint64_t(p); }
    uint64_t u(int bytes) {
        uint64_t v = 0;
        for (int i = 0; i < bytes; ++i) {
            int c = f.get(); check(c != EOF, "truncated GGUF header");
            v |= uint64_t(uint8_t(c)) << (8 * i);
        }
        return v;
    }
    void skip(uint64_t bytes) {
        uint64_t p = pos(); check(p <= limit && bytes <= limit - p, "GGUF header outside file");
        f.seekg(std::streamoff(bytes), std::ios::cur); check(bool(f), "GGUF header seek failed");
    }
    std::string str() {
        uint64_t n = u(8); check(n <= 1048576 && n <= limit - pos(), "invalid GGUF header string");
        std::string s(size_t(n), '\0');
        f.read(s.data(), std::streamsize(n)); check(uint64_t(f.gcount()) == n, "truncated GGUF string");
        return s;
    }
    void skip_value(uint64_t type, int depth = 0) {
        check(depth < 8, "invalid GGUF metadata nesting");
        constexpr int sizes[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        check(type < std::size(sizes), "unknown GGUF metadata type");
        if (type == 8) skip(u(8));
        else if (type == 9) {
            uint64_t element = u(4), count = u(8);
            check(element < std::size(sizes) && element != 9 && count <= limit, "invalid GGUF array");
            if (sizes[element]) {
                check(count <= UINT64_MAX / uint64_t(sizes[element]), "GGUF array overflow");
                skip(count * uint64_t(sizes[element]));
            } else for (uint64_t i = 0; i < count; ++i) skip_value(element, depth + 1);
        } else skip(uint64_t(sizes[type]));
    }
};
void verify_headers(const strata::glm::Model& model) {
    uint64_t descriptors = 0;
    std::set<std::string> seen;
    for (size_t si = 0; si < model.shards.size(); ++si) {
        const auto& shard = model.shards[si];
        Header f(shard);
        check(f.u(4) == 0x46554747 && f.u(4) == 3, "invalid original GGUF magic/version");
        const uint64_t nt = f.u(8), nk = f.u(8);
        check(nt == shard.tensor_count && nk <= 1048576, "original GGUF counts mismatch");
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < nk; ++i) {
            std::string key = f.str();
            uint64_t type = f.u(4);
            if (key == "general.alignment") { check(type == 4, "invalid alignment metadata type"); alignment = f.u(4); }
            else f.skip_value(type);
        }
        struct Entry { std::string name; int type, ndim; int64_t ne[4]; uint64_t relative; };
        std::vector<Entry> entries;
        for (uint64_t i = 0; i < nt; ++i) {
            Entry e{}; std::fill(e.ne, e.ne + 4, 1);
            e.name = f.str(); uint64_t nd = f.u(4);
            check(nd >= 1 && nd <= 4, "invalid original tensor dimensions"); e.ndim = int(nd);
            for (int k = 0; k < e.ndim; ++k) { uint64_t d = f.u(8); check(d <= INT64_MAX, "GGUF shape overflow"); e.ne[k] = int64_t(d); }
            uint64_t ty = f.u(4); check(ty <= INT32_MAX, "GGUF type overflow"); e.type = int(ty); e.relative = f.u(8);
            entries.push_back(std::move(e));
        }
        check(alignment == shard.alignment && alignment > 0, "original alignment mismatch");
        uint64_t data_start = (f.pos() + alignment - 1) / alignment * alignment;
        check(data_start == shard.data_start, "original data_start mismatch");
        for (const auto& e : entries) {
            const auto* t = model.tensor(e.name);
            check(t && seen.insert(e.name).second, "missing/duplicate original tensor: " + e.name);
            check(e.relative <= UINT64_MAX - data_start, "original offset overflow");
            check(t->shard == int(si) && t->offset == data_start + e.relative && t->type == e.type &&
                  t->n_dims == e.ndim && std::equal(e.ne, e.ne + 4, t->ne) && t->bytes == strata::glm::tensor_bytes(e.type, e.ne),
                  "original header/gguf_reader TSV mismatch: " + e.name);
            ++descriptors;
        }
    }
    check(descriptors == model.tensors().size(), "original total descriptor count mismatch");
    std::cout << "Original GGUF headers: " << descriptors << " descriptors match gguf_reader.py pack offsets/shapes/types\n";
}
void probes(const strata::glm::Model& model) {
    uint64_t bytes_read = 0;
    for (const auto& p : model.offset_probes) {
        const auto* t = model.tensor(p.name);
        check(t != nullptr, "missing probe tensor");
        strata::glm::Slice actual{t->shard, t->offset, t->bytes};
        if (p.expert >= 0) {
            int il = std::stoi(p.name.substr(4, p.name.find('.', 4) - 4));
            std::string role = p.name.substr(p.name.find("ffn_") + 4);
            role = role.substr(0, role.find('_'));
            actual = model.expert_slice(il, role, p.expert);
        }
        check(actual.shard == p.slice.shard && actual.offset == p.slice.offset && actual.bytes == p.slice.bytes, "gguf_reader probe witness mismatch");
        std::ifstream f(model.shard_paths().at(size_t(actual.shard)), std::ios::binary);
        check(bool(f), "cannot open probe shard");
        std::array<char, 16> buf{};
        uint64_t n = std::min<uint64_t>(buf.size(), actual.bytes);
        for (uint64_t off : {actual.offset, actual.offset + actual.bytes - n}) {
            f.seekg(std::streamoff(off)); f.read(buf.data(), std::streamsize(n));
            check(uint64_t(f.gcount()) == n, "short payload probe read"); bytes_read += n;
        }
        std::cout << (p.expert >= 0 ? "expert probe " : "dense probe ") << p.name;
        if (p.expert >= 0) std::cout << " e=" << p.expert;
        std::cout << " shard=" << actual.shard << " offset=" << actual.offset << " bytes=" << actual.bytes << " read=" << 2 * n << "B OK\n";
    }
    std::cout << "Payload read: " << bytes_read << " bytes total (3 expert slices + 3 dense tensors, seed 530)\n";
}
void bounds(const strata::glm::Model& m) {
    for (int il : {-1, 0, 2, int(m.hparams.block_count)}) {
        bool rejected = false;
        try { (void)m.expert_slice(il, strata::glm::Role::gate, 0); } catch (const std::out_of_range&) { rejected = true; }
        check(rejected, "invalid expert layer accepted");
    }
    for (int e : {-1, int(m.hparams.expert_count)}) {
        bool rejected = false;
        try { (void)m.expert_slice(3, strata::glm::Role::gate, e); } catch (const std::out_of_range&) { rejected = true; }
        check(rejected, "invalid expert index accepted");
    }
    check(!m.layer_tensor(-1, "attn_norm.weight") && !m.tensor("missing"), "missing tensor lookup accepted");
}
} // namespace
int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--open-only")) {
        std::cerr << "usage: strata-glm-model-test PACK_DIR [--open-only]\n"; return 2;
    }
    try {
        strata::glm::Model model;
        std::string err;
        if (!model.open(std::filesystem::u8path(argv[1]), err)) {
            check(model.tensors().empty() && model.shards.empty(), "failed open retained stale refs");
            std::cerr << "Model::open: " << err << '\n'; return 1;
        }
        if (argc == 3) { std::cout << "Model::open OK\n"; return 0; }
        model.print_summary(); bounds(model); verify_headers(model); probes(model);
        // Check failed reopen clears a previously valid Model (not only an empty one).
        check(!model.open(std::filesystem::u8path(argv[1]) / "__missing_pack__", err) && model.tensors().empty() && model.shards.empty(), "failed reopen retained stale refs");
        std::cout << "PASS: GLM model invariants, original headers, slice bounds, offset probes, transactional reopen (CPU only)\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
