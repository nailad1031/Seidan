#include "strata/glm/model.hpp"
#include "strata/glm/prefix_image.hpp"   // prefix_sha256 (the metadata digests)

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace strata::glm {
namespace {
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
uint64_t multiply(uint64_t a, uint64_t b) {
    require(b == 0 || a <= UINT64_MAX / b, "byte/shape multiplication overflow");
    return a * b;
}
uint64_t add(uint64_t a, uint64_t b) {
    require(a <= UINT64_MAX - b, "offset overflow");
    return a + b;
}
std::string read_text(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    require(bool(f), "cannot open " + p.u8string());
    std::ostringstream s;
    s << f.rdbuf();
    require(!f.bad(), "read error: " + p.u8string());
    return s.str();
}
template<class T> T integer(const std::string& s) {
    T n{};
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    require(r.ec == std::errc() && r.ptr == s.data() + s.size(), "invalid integer: " + s);
    return n;
}

// Private JSON parser: strict syntax/types, exact uint64 numbers, UTF-8 strings,
// escaped UTF-16 surrogate pairs. No external dependency or model-specific substring parsing.
struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    std::string value;
    std::vector<Json> array;
    std::map<std::string, Json> object;
    const Json& at(const std::string& key) const {
        require(kind == Object, "expected JSON object");
        auto i = object.find(key);
        require(i != object.end(), "missing JSON field: " + key);
        return i->second;
    }
    std::string str() const { require(kind == String, "expected JSON string"); return value; }
    int64_t i64() const { require(kind == Number, "expected JSON number"); return integer<int64_t>(value); }
    uint64_t u64() const { require(kind == Number, "expected JSON number"); return integer<uint64_t>(value); }
    double number() const {
        require(kind == Number, "expected JSON number");
        size_t used = 0;
        double n = std::stod(value, &used);
        require(used == value.size() && std::isfinite(n), "nonfinite JSON number");
        return n;
    }
    bool boolean() const { require(kind == Bool, "expected JSON bool"); return value == "true"; }
    const std::vector<Json>& items() const { require(kind == Array, "expected JSON array"); return array; }
};
class JsonParser {
    const std::string& s;
    size_t p = 0;
    void ws() { while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p; }
    bool take(char c) { ws(); if (p < s.size() && s[p] == c) { ++p; return true; } return false; }
    void need(char c) { require(take(c), std::string("JSON: expected ") + c); }
    unsigned hex4() {
        unsigned n = 0;
        for (int i = 0; i < 4; ++i) {
            require(p < s.size(), "truncated Unicode escape");
            char c = s[p++];
            int h = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            require(h >= 0, "invalid Unicode escape");
            n = n * 16 + unsigned(h);
        }
        return n;
    }
    static void utf8(std::string& out, unsigned c) {
        if (c < 0x80) out += char(c);
        else if (c < 0x800) { out += char(0xc0 | (c >> 6)); out += char(0x80 | (c & 63)); }
        else if (c < 0x10000) { out += char(0xe0 | (c >> 12)); out += char(0x80 | ((c >> 6) & 63)); out += char(0x80 | (c & 63)); }
        else { out += char(0xf0 | (c >> 18)); out += char(0x80 | ((c >> 12) & 63)); out += char(0x80 | ((c >> 6) & 63)); out += char(0x80 | (c & 63)); }
    }
    std::string string() {
        need('"');
        std::string out;
        while (p < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[p++]);
            if (c == '"') return out;
            require(c >= 32, "control character in JSON string");
            if (c != '\\') { out += char(c); continue; }
            require(p < s.size(), "truncated JSON escape");
            char e = s[p++];
            switch (e) {
            case '"': case '\\': case '/': out += e; break;
            case 'b': out += '\b'; break; case 'f': out += '\f'; break;
            case 'n': out += '\n'; break; case 'r': out += '\r'; break; case 't': out += '\t'; break;
            case 'u': {
                unsigned cp = hex4();
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    require(p + 2 <= s.size() && s[p] == '\\' && s[p + 1] == 'u', "missing low surrogate");
                    p += 2;
                    unsigned low = hex4();
                    require(low >= 0xdc00 && low <= 0xdfff, "invalid low surrogate");
                    cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
                } else require(cp < 0xdc00 || cp > 0xdfff, "unpaired low surrogate");
                utf8(out, cp); break;
            }
            default: throw std::runtime_error("invalid JSON escape");
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }
    Json value(int depth) {
        require(depth <= 64, "JSON nesting too deep");
        ws(); require(p < s.size(), "truncated JSON");
        Json j;
        if (s[p] == '{') {
            ++p; j.kind = Json::Object;
            if (take('}')) return j;
            do {
                std::string k = string(); need(':');
                require(j.object.emplace(k, value(depth + 1)).second, "duplicate JSON key: " + k);
            } while (take(','));
            need('}');
        } else if (s[p] == '[') {
            ++p; j.kind = Json::Array;
            if (take(']')) return j;
            do { j.array.push_back(value(depth + 1)); } while (take(','));
            need(']');
        } else if (s[p] == '"') { j.kind = Json::String; j.value = string(); }
        else if (s[p] == 't' || s[p] == 'f' || s[p] == 'n') {
            const std::string lit = s[p] == 't' ? "true" : s[p] == 'f' ? "false" : "null";
            require(s.compare(p, lit.size(), lit) == 0, "invalid JSON literal");
            p += lit.size(); j.kind = lit == "null" ? Json::Null : Json::Bool; j.value = lit;
        } else {
            j.kind = Json::Number;
            size_t start = p;
            if (s[p] == '-') ++p;
            require(p < s.size() && s[p] >= '0' && s[p] <= '9', "invalid JSON number");
            if (s[p] == '0') ++p;
            else while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
            if (p < s.size() && s[p] == '.') {
                size_t d = ++p;
                while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
                require(p > d, "missing fractional digits");
            }
            if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
                ++p;
                if (p < s.size() && (s[p] == '-' || s[p] == '+')) ++p;
                size_t d = p;
                while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
                require(p > d, "missing exponent digits");
            }
            j.value = s.substr(start, p - start);
        }
        return j;
    }
public:
    explicit JsonParser(const std::string& text) : s(text) {}
    Json parse() { Json j = value(0); ws(); require(p == s.size(), "trailing JSON data"); return j; }
};
struct Geometry { int type; const char* name; uint64_t block, bytes; };
constexpr Geometry types[] = {
    {0,"F32",1,4}, {1,"F16",1,2}, {2,"Q4_0",32,18}, {3,"Q4_1",32,20},
    {6,"Q5_0",32,22}, {7,"Q5_1",32,24}, {8,"Q8_0",32,34}, {9,"Q8_1",32,36},
    {10,"Q2_K",256,84}, {11,"Q3_K",256,110}, {12,"Q4_K",256,144}, {13,"Q5_K",256,176},
    {14,"Q6_K",256,210}, {15,"Q8_K",256,292}, {16,"IQ2_XXS",256,66}, {17,"IQ2_XS",256,74},
    {18,"IQ3_XXS",256,98}, {19,"IQ1_S",256,50}, {20,"IQ4_NL",32,18}, {21,"IQ3_S",256,110},
    {22,"IQ2_S",256,82}, {23,"IQ4_XS",256,136}, {28,"F64",1,8}, {29,"IQ1_M",256,56},
    {30,"BF16",1,2}, {39,"MXFP4",32,17}, {40,"NVFP4",64,36}, {42,"Q2_0",64,18}
};
const Geometry& geometry(int type) {
    for (const auto& g : types) if (g.type == type) return g;
    throw std::runtime_error("unsupported ggml type: " + std::to_string(type));
}
Role parse_role(const std::string& s) {
    if (s == "gate") return Role::gate;
    if (s == "up") return Role::up;
    if (s == "down") return Role::down;
    throw std::runtime_error("invalid expert role: " + s);
}
std::vector<std::vector<std::string>> tsv(const std::string& text, const std::filesystem::path& path, const std::string& header,
                                         size_t columns) {
    std::istringstream f(text);
    std::string line;
    require(bool(std::getline(f, line)), "empty TSV: " + path.u8string());
    if (!line.empty() && line.back() == '\r') line.pop_back();
    require(line == header, "unexpected TSV header: " + path.u8string());
    std::vector<std::vector<std::string>> rows;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::vector<std::string> row;
        size_t begin = 0;
        for (;;) {
            size_t end = line.find('\t', begin);
            row.push_back(line.substr(begin, end == std::string::npos ? end : end - begin));
            if (end == std::string::npos) break;
            begin = end + 1;
        }
        require(row.size() == columns, "wrong TSV column count: " + path.u8string());
        rows.push_back(std::move(row));
    }
    return rows;
}
} // namespace

bool q8_0_loads_as_bf16(const std::string& name) {
    static const char* const suffixes[] = {
        ".hc_attn_fn.weight", ".hc_ffn_fn.weight", ".ssm_beta.weight", ".ssm_f_a.weight", ".ssm_f_b.weight",
        ".ssm_g_a.weight", ".ssm_g_b.weight", ".indexer.attn_k.weight", ".indexer.attn_q_b.weight",
        ".indexer_compressor_gate.weight"};
    if (name.rfind("blk.", 0) != 0) return false;
    for (const char* s : suffixes) {
        const size_t n = std::char_traits<char>::length(s);
        if (name.size() > n && name.compare(name.size() - n, n, s) == 0) return true;
    }
    return false;
}

const char* type_name(int type) { return geometry(type).name; }
uint64_t tensor_bytes(int type, const int64_t ne[4]) {
    const auto& g = geometry(type);
    for (int i = 0; i < 4; ++i) require(ne[i] > 0, "nonpositive tensor dimension");
    require(uint64_t(ne[0]) % g.block == 0, "ne0 is not a quantized block multiple");
    uint64_t n = multiply(uint64_t(ne[0]) / g.block, g.bytes);
    for (int i = 1; i < 4; ++i) n = multiply(n, uint64_t(ne[i]));
    return n;
}
const char* role_name(Role role) {
    switch (role) { case Role::gate: return "gate"; case Role::up: return "up"; case Role::down: return "down"; }
    throw std::out_of_range("invalid role enum");
}
const TensorRef* Model::tensor(const std::string& name) const {
    const auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}
const TensorRef* Model::layer_tensor(int il, const std::string& suffix) const {
    if (il < 0 || il >= hparams.block_count) return nullptr;
    return tensor("blk." + std::to_string(il) + "." + suffix);
}
const ExpertRole* Model::expert_role(int il, Role role) const {
    const int r = static_cast<int>(role);
    if (il < 0 || size_t(il) >= experts_.size() || r < 0 || r >= 3) return nullptr;
    const auto& ref = experts_[size_t(il)][size_t(r)];
    return ref.shard < 0 ? nullptr : &ref;
}
Slice Model::expert_slice(int il, Role role, int e) const {
    const auto* r = expert_role(il, role);
    if (!r || e < 0 || e >= hparams.expert_count) throw std::out_of_range("invalid layer/role/expert slice");
    return {r->shard, add(r->offset, multiply(uint64_t(e), r->slice_bytes)), r->slice_bytes};
}
Slice Model::expert_slice(int il, const std::string& role, int e) const { return expert_slice(il, parse_role(role), e); }
bool Model::open(const std::filesystem::path& dir, std::string& err) {
    try { Model m; m.load(dir); m.validate(); *this = std::move(m); err.clear(); return true; }
    catch (const std::exception& e) { *this = Model{}; err = e.what(); return false; }
}
void Model::load(const std::filesystem::path& dir) {
    pack_directory = dir;
    const auto text = read_text(dir / "glm_model.json");
    metadata_sha256[0] = prefix_sha256(text.data(), text.size());
    const Json j = JsonParser(text).parse();
    require(j.at("format").str() == "strata-glm-gguf-reference" && j.at("version").i64() == 1, "unsupported pack format/version");
    architecture = j.at("architecture").str();
    require(architecture == "glm5next" || architecture == "glm5-next", "unsupported architecture");
    const Json& hp = j.at("hparams");
    auto& h = hparams;
#define I(field) h.field = hp.at(#field).i64()
    I(block_count); I(main_block_count); I(nextn_predict_layers); I(context_length);
    I(embedding_length); I(feed_forward_length); I(vocab_size); I(attention_head_count);
    I(attention_q_lora_rank); I(attention_kv_lora_rank); I(rope_dimension_count);
    I(attention_key_length); I(attention_value_length); I(attention_key_length_mla); I(attention_value_length_mla);
    I(ssm_conv_kernel); I(kda_head_dim); I(attention_indexer_head_count); I(attention_indexer_key_length);
    I(attention_indexer_top_k); I(attention_indexer_kpool); I(hyper_connection_count); I(hyper_connection_sinkhorn_iterations);
    I(expert_count); I(expert_used_count); I(expert_group_count); I(expert_group_used_count); I(expert_gating_func);
    I(expert_feed_forward_length); I(expert_shared_feed_forward_length); I(expert_shared_count); I(leading_dense_block_count);
#undef I
#define F(field) h.field = hp.at(#field).number()
    F(attention_layer_norm_rms_epsilon); F(attention_layer_norm_epsilon); F(kda_gate_lower_bound);
    F(hyper_connection_epsilon); F(expert_weights_scale);
#undef F
#define B(field) h.field = hp.at(#field).boolean()
    B(expert_weights_norm); B(attention_indexer_kpool_select_tail); B(attention_indexer_index_share_mtp);
#undef B
    for (const auto& v : hp.at("attention_head_count_kv").items()) h.attention_head_count_kv.push_back(v.i64());
    for (const auto& v : hp.at("swiglu_clamp_exp").items()) h.swiglu_clamp_exp.push_back(v.number());
    for (const auto& v : hp.at("swiglu_clamp_shexp").items()) h.swiglu_clamp_shexp.push_back(v.number());
    for (const auto& v : hp.at("attention_indexer_types").items()) h.attention_indexer_types.push_back(v.boolean());
    for (const auto& v : j.at("layers").items()) {
        require(v.at("layer").i64() == int64_t(layers.size()), "unordered layer table");
        std::string a = v.at("attention").str(), f = v.at("ffn").str();
        require(a == "KDA" || a == "MLA+DSA", "unknown attention kind");
        require(f == "dense-FFN" || f == "MoE", "unknown FFN kind");
        layers.push_back({a == "KDA" ? LayerKind::Attention::KDA : LayerKind::Attention::MLA_DSA,
                          f == "MoE", v.at("nextn").boolean(), v.at("hyper_connection").boolean()});
    }
    require(h.block_count > 0 && h.block_count <= 1024, "invalid block_count");
    experts_.resize(size_t(h.block_count));
    std::map<std::string, int> shard_ids;
    for (const auto& v : j.at("shards").items()) {
        ShardInfo s;
        s.name = v.at("name").str();
        require(!s.name.empty() && std::filesystem::u8path(s.name).filename().u8string() == s.name, "invalid shard filename");
        s.path = std::filesystem::u8path(v.at("path").str());
        if (s.path.is_relative()) s.path = dir / s.path;
        s.bytes = v.at("bytes").u64(); s.data_start = v.at("data_start").u64();
        s.alignment = v.at("alignment").u64(); s.tensor_count = v.at("tensor_count").u64();
        require(s.path.filename().u8string() == s.name, "shard filename/path mismatch");
        require(shard_ids.emplace(s.name, int(shards.size())).second, "duplicate shard filename");
        require(std::filesystem::file_size(s.path) == s.bytes, "shard file size changed: " + s.name);
        shard_paths_.push_back(s.path);
        shards.push_back(std::move(s));
    }
    require(!shards.empty(), "empty shard list");
    auto shard_id = [&](const std::string& name) {
        auto it = shard_ids.find(name); require(it != shard_ids.end(), "unknown shard: " + name); return it->second;
    };
    const auto tensors_text = read_text(dir / "glm_tensors.tsv");
    metadata_sha256[1] = prefix_sha256(tensors_text.data(), tensors_text.size());
    for (const auto& r : tsv(tensors_text, dir / "glm_tensors.tsv",
                             "name\ttype\ttype_name\tne0\tne1\tne2\tne3\tshard\toffset\tbytes\tn_dims", 11)) {
        TensorRef t;
        t.name = r[0]; t.type = integer<int>(r[1]);
        require(r[2] == type_name(t.type), "type name/id mismatch: " + t.name);
        for (int k = 0; k < 4; ++k) t.ne[k] = integer<int64_t>(r[size_t(3 + k)]);
        t.shard = shard_id(r[7]); t.offset = integer<uint64_t>(r[8]); t.bytes = integer<uint64_t>(r[9]); t.n_dims = integer<int>(r[10]);
        require(tensor_index_.emplace(t.name, tensors_.size()).second, "duplicate tensor: " + t.name);
        tensors_.push_back(std::move(t));
    }
    require(tensors_.size() == j.at("tensor_count").u64(), "tensor count mismatch");
    size_t expert_count = 0;
    const auto experts_text = read_text(dir / "glm_experts.tsv");
    metadata_sha256[2] = prefix_sha256(experts_text.data(), experts_text.size());
    for (const auto& r : tsv(experts_text, dir / "glm_experts.tsv", "layer\trole\ttype\tshard\toffset\tslice_bytes\tn_expert", 7)) {
        int il = integer<int>(r[0]); Role role = parse_role(r[1]);
        require(il >= 0 && il < h.block_count, "expert layer outside layer table");
        auto& e = experts_[size_t(il)][size_t(role)];
        require(e.shard < 0, "duplicate expert layer/role");
        e = {integer<int>(r[2]), shard_id(r[3]), integer<uint64_t>(r[4]), integer<uint64_t>(r[5])};
        require(integer<int64_t>(r[6]) == h.expert_count, "expert count mismatch");
        ++expert_count;
    }
    require(expert_count == j.at("expert_role_count").u64(), "expert role count mismatch");
    const auto& tk = j.at("tokenizer");
    tokenizer.model = tk.at("model").str(); tokenizer.pre = tk.at("pre").str();
    tokenizer.pre_pattern = tk.at("pre_pattern").str(); tokenizer.pre_pattern_source = tk.at("pre_pattern_source").str();
    tokenizer.export_note = tk.at("export_note").str();
    tokenizer.vocab_size = tk.at("vocab_size").i64(); tokenizer.n_merges = tk.at("n_merges").i64();
    tokenizer.add_bos_token = tk.at("add_bos_token").boolean(); tokenizer.add_eos_token = tk.at("add_eos_token").boolean();
    require(tk.at("special_ids").kind == Json::Object && tk.at("special_tokens").kind == Json::Object, "invalid special tokens object");
    for (const auto& kv : tk.at("special_ids").object) tokenizer.special_ids.emplace(kv.first, kv.second.i64());
    for (const auto& kv : tk.at("special_tokens").object) tokenizer.special_tokens.emplace(kv.first, kv.second.str());
    for (const auto& v : tk.at("eog_ids").items()) tokenizer.eog_ids.push_back(v.i64());
    chat_template = j.at("chat_template").str();
    require(j.at("bytes_by_class").kind == Json::Object, "invalid class byte counts");
    for (const auto& kv : j.at("bytes_by_class").object) bytes_by_class.emplace(kv.first, kv.second.u64());
    for (const auto& v : j.at("offset_probes").items()) {
        OffsetProbe p;
        p.name = v.at("name").str();
        const auto e = v.at("expert").i64();
        require(e >= -1 && e < h.expert_count, "probe expert outside range"); p.expert = int(e);
        p.slice = {shard_id(v.at("shard").str()), v.at("offset").u64(), v.at("bytes").u64()};
        offset_probes.push_back(std::move(p));
    }
}

void Model::validate() const {
    const auto& h = hparams;
    require(h.main_block_count == 45 && h.nextn_predict_layers >= 0 && h.nextn_predict_layers <= 1 &&
            h.block_count == h.main_block_count + h.nextn_predict_layers, "expected 45 main blocks and optional one NextN");
    require(h.embedding_length == 4096 && h.attention_head_count == 64 && h.kda_head_dim == 128 &&
            h.hyper_connection_count == 4 && h.leading_dense_block_count == 3 && h.expert_count == 288,
            "unsupported GLM-5.3-Flash geometry");
    require(h.context_length > 0 && h.vocab_size > 0 && h.feed_forward_length > 0 && h.feed_forward_length <= 1048576 &&
            h.attention_q_lora_rank > 0 && h.attention_q_lora_rank <= 1048576 && h.attention_kv_lora_rank > 0 && h.attention_kv_lora_rank <= 1048576 &&
            h.expert_feed_forward_length > 0 && h.expert_feed_forward_length <= 1048576 && h.expert_shared_count > 0 && h.expert_shared_count <= 288,
            "invalid hparam dimensions");
    require(h.attention_key_length == h.attention_kv_lora_rank && h.attention_value_length == h.attention_kv_lora_rank &&
            h.rope_dimension_count == 0 && h.attention_key_length_mla > 0 && h.attention_key_length_mla <= 1048576 &&
            h.attention_value_length_mla > 0 && h.attention_value_length_mla <= 1048576 && h.ssm_conv_kernel == 4,
            "invalid MLA/KDA geometry");
    require(h.attention_indexer_head_count > 0 && h.attention_indexer_head_count <= 1024 && h.attention_indexer_key_length > 0 && h.attention_indexer_key_length <= 1048576 &&
            h.attention_indexer_kpool == 4 && h.attention_indexer_top_k > 0 && h.attention_indexer_top_k % h.attention_indexer_kpool == 0,
            "invalid indexer geometry");
    require(h.expert_shared_feed_forward_length == h.expert_feed_forward_length * h.expert_shared_count &&
            h.expert_used_count > 0 && h.expert_used_count <= h.expert_count && h.expert_group_count == 1 &&
            h.expert_group_used_count == 1 && h.expert_gating_func == 2 && h.expert_weights_norm,
            "invalid routed/shared expert hparams");
    require(h.attention_layer_norm_rms_epsilon > 0 && h.attention_layer_norm_epsilon > 0 && h.hyper_connection_epsilon > 0 &&
            h.hyper_connection_sinkhorn_iterations > 0 && h.kda_gate_lower_bound < 0 && h.expert_weights_scale > 0,
            "invalid numeric hparams");
    size_t n = size_t(h.block_count);
    require(layers.size() == n && h.attention_head_count_kv.size() == n && h.swiglu_clamp_exp.size() == n &&
            h.swiglu_clamp_shexp.size() == n && h.attention_indexer_types.size() == n, "per-layer array count mismatch");
    std::set<std::string> expected;
    auto shape = [&](const std::string& name, std::initializer_list<int64_t> dims, bool floating = false) {
        expected.insert(name);
        const auto* t = tensor(name);
        require(t != nullptr, "missing tensor: " + name);
        int64_t ne[4] = {1, 1, 1, 1};
        std::copy(dims.begin(), dims.end(), ne);
        require(std::equal(ne, ne + 4, t->ne), "shape mismatch: " + name);
        require(t->n_dims == int(dims.size()) || (name.find("ssm_conv1d_") != std::string::npos && t->n_dims == 4), "dimension count mismatch: " + name);
        if (floating) require(t->type == 0 || t->type == 1 || t->type == 30 || (t->type == 8 && q8_0_loads_as_bf16(name)),
                              "expected float tensor: " + name);
    };
    const int64_t d = h.embedding_length, heads = h.attention_head_count, kd = h.kda_head_dim;
    shape("token_embd.weight", {d, h.vocab_size}); shape("output.weight", {d, h.vocab_size}); shape("output_norm.weight", {d}, true);
    for (int il = 0; il < h.block_count; ++il) {
        const auto& l = layers[size_t(il)];
        const bool nextn = il >= h.main_block_count, mla = (il < h.main_block_count ? il % 4 == 3 : true);
        require(h.attention_head_count_kv[size_t(il)] == (mla ? 1 : 0) && (l.attention == LayerKind::Attention::MLA_DSA) == mla &&
                l.nextn == nextn && l.hyper_connection == !nextn && l.moe == (il >= h.leading_dense_block_count), "layer kind mismatch: " + std::to_string(il));
        require(h.attention_indexer_types[size_t(il)] && h.swiglu_clamp_exp[size_t(il)] > 0 && h.swiglu_clamp_shexp[size_t(il)] > 0, "invalid indexer type/clamp");
        const std::string prefix = "blk." + std::to_string(il) + ".";
        auto s = [&](const std::string& name, std::initializer_list<int64_t> dims, bool f = false) { shape(prefix + name, dims, f); };
        s("attn_norm.weight", {d}, true); s("ffn_norm.weight", {d}, true);
        if (!nextn) {
            const int64_t hc = h.hyper_connection_count, coeff = 2 * hc + hc * hc;
            for (const std::string branch : {"attn", "ffn"}) {
                s("hc_" + branch + "_base.weight", {coeff}, true);
                s("hc_" + branch + "_fn.weight", {d * hc, coeff}, true);
                s("hc_" + branch + "_scale.weight", {3}, true);
            }
        }
        if (!mla) {
            for (const std::string qkv : {"q", "k", "v"}) {
                s("attn_" + qkv + ".weight", {d, heads * kd});
                s("ssm_conv1d_" + qkv + ".weight", {h.ssm_conv_kernel, 1, heads * kd}, true);
            }
            s("attn_output.weight", {heads * kd, d}); s("ssm_a", {heads}, true);
            s("ssm_beta.weight", {d, heads}, true); s("ssm_dt.bias", {heads * kd}, true);
            for (const std::string fg : {"f", "g"}) {
                s("ssm_" + fg + "_a.weight", {d, kd}, true); s("ssm_" + fg + "_b.weight", {kd, heads * kd}, true);
            }
            s("ssm_norm.weight", {kd}, true);
        } else {
            const int64_t qr = h.attention_q_lora_rank, kr = h.attention_kv_lora_rank;
            const int64_t ik = h.attention_indexer_key_length, ih = h.attention_indexer_head_count;
            s("attn_q_a.weight", {d, qr}); s("attn_q_a_norm.weight", {qr}, true);
            s("attn_q_b.weight", {qr, heads * h.attention_key_length_mla});
            s("attn_kv_a_mqa.weight", {d, kr}); s("attn_kv_a_norm.weight", {kr}, true);
            s("attn_k_b.weight", {h.attention_key_length_mla, kr, heads});
            s("attn_v_b.weight", {kr, h.attention_value_length_mla, heads});
            s("attn_output.weight", {heads * h.attention_value_length_mla, d});
            s("indexer.attn_k.weight", {d, ik}, true); s("indexer.attn_q_b.weight", {qr, ih * ik}, true);
            s("indexer.k_norm.bias", {ik}, true); s("indexer.k_norm.weight", {ik}, true);
            s("indexer.proj.weight", {d, ih}, true); s("indexer_compressor_ape.weight", {ik, h.attention_indexer_kpool}, true);
            s("indexer_compressor_gate.weight", {d, ik}, true);
        }
        for (Role role : {Role::gate, Role::up, Role::down}) {
            std::string r = role_name(role);
            const bool down = role == Role::down;
            const auto* er = expert_role(il, role);
            if (!l.moe) {
                require(!er, "dense FFN must not contain routed experts");
                s("ffn_" + r + ".weight", {down ? h.feed_forward_length : d, down ? d : h.feed_forward_length});
            } else {
                s("ffn_" + r + "_shexp.weight", {down ? h.expert_shared_feed_forward_length : d, down ? d : h.expert_shared_feed_forward_length});
                s("ffn_" + r + "_exps.weight", {down ? h.expert_feed_forward_length : d, down ? d : h.expert_feed_forward_length, h.expert_count});
                const auto* tr = layer_tensor(il, "ffn_" + r + "_exps.weight");
                require(er && er->type == tr->type && er->shard == tr->shard && er->offset == tr->offset, "expert/tensor reference mismatch: " + tr->name);
                int64_t ne[4] = {tr->ne[0], tr->ne[1], 1, 1};
                require(er->slice_bytes == tensor_bytes(er->type, ne) && multiply(er->slice_bytes, uint64_t(h.expert_count)) == tr->bytes,
                        "expert slice contiguity/byte count mismatch: " + tr->name);
                for (int e = 0; e < h.expert_count; ++e) {
                    const auto slice = expert_slice(il, role, e);
                    require(add(slice.offset, slice.bytes) == add(tr->offset, multiply(uint64_t(e + 1), er->slice_bytes)), "nonconsecutive expert slice");
                }
            }
        }
        if (l.moe) { s("ffn_gate_inp.weight", {d, h.expert_count}, true); s("exp_probs_b.bias", {h.expert_count}, true); }
        if (nextn) {
            s("nextn.eh_proj.weight", {2 * d, d});
            for (const std::string norm : {"enorm", "hnorm", "shared_head_norm"}) s("nextn." + norm + ".weight", {d}, true);
        }
    }
    require(expected.size() == tensors_.size(), "unexpected tensor(s) outside the GLM inventory");
    std::map<std::string, uint64_t> classes;
    for (const auto& t : tensors_) {
        require(t.n_dims >= 1 && t.n_dims <= 4, "invalid tensor dimension count");
        for (int k = t.n_dims; k < 4; ++k) require(t.ne[k] == 1, "non-singleton padded dimension");
        require(t.bytes == tensor_bytes(t.type, t.ne), "tensor payload byte count mismatch: " + t.name);
        bool routed = t.name.find("_exps.weight") != std::string::npos;
        const auto cut = t.name.find('.', 4);
        std::string c;
        if (t.name.rfind("blk.", 0) != 0) c = "global_non_routed";
        else {
            int il = integer<int>(t.name.substr(4, cut - 4));
            c = (il >= h.main_block_count ? "nextn_" : "main_") + std::string(routed ? "routed" : "non_routed");
        }
        classes[c] = add(classes[c], t.bytes);
    }
    require(classes == bytes_by_class, "bytes_by_class mismatch");
    for (size_t si = 0; si < shards.size(); ++si) {
        const auto& s = shards[si];
        require(s.alignment > 0 && (s.alignment & (s.alignment - 1)) == 0 && s.data_start >= 24 && s.data_start <= s.bytes && s.data_start % s.alignment == 0, "invalid shard data_start/alignment");
        std::vector<const TensorRef*> refs;
        for (const auto& t : tensors_) if (t.shard == int(si)) refs.push_back(&t);
        require(refs.size() == s.tensor_count, "per-shard tensor count mismatch");
        std::sort(refs.begin(), refs.end(), [](auto a, auto b) { return a->offset < b->offset; });
        uint64_t end = s.data_start;
        for (auto t : refs) {
            uint64_t aligned = add(end, s.alignment - 1) / s.alignment * s.alignment;
            require(t->offset == aligned && t->offset <= s.bytes && t->bytes <= s.bytes - t->offset, "overlapping/nonconsecutive/out-of-file tensor: " + t->name);
            end = add(t->offset, t->bytes);
        }
        require(end == s.bytes, "shard final payload end mismatch");
    }
    require(tokenizer.model == "gpt2" && tokenizer.pre == "glm4" && !tokenizer.pre_pattern.empty() && tokenizer.vocab_size == h.vocab_size && tokenizer.n_merges > 0,
            "invalid tokenizer metadata");
    require(!chat_template.empty() && !tokenizer.eog_ids.empty(), "missing chat template/EOG");
    std::set<int64_t> eog;
    for (auto id : tokenizer.eog_ids) require(id >= 0 && id < h.vocab_size && eog.insert(id).second, "invalid/duplicate EOG ID");
    require(tokenizer.special_ids.size() == tokenizer.special_tokens.size(), "special token string count mismatch");
    for (const auto& kv : tokenizer.special_ids) require(kv.second >= 0 && kv.second < h.vocab_size && tokenizer.special_tokens.count(kv.first), "invalid special token ID/string");
    for (const std::string key : {"eos_token_id", "eot_token_id", "eom_token_id"}) {
        auto it = tokenizer.special_ids.find(key);
        require(it != tokenizer.special_ids.end() && eog.count(it->second), "EOG missing configured " + key);
    }
    require(offset_probes.size() == 6, "expected six offset probes");
    int expert_probes = 0;
    std::set<std::pair<std::string, int>> unique_probes;
    for (const auto& p : offset_probes) {
        const auto* t = tensor(p.name); require(t != nullptr, "probe references missing tensor");
        require(unique_probes.emplace(p.name, p.expert).second, "duplicate offset probe");
        bool routed = p.name.find("_exps.weight") != std::string::npos;
        require(routed == (p.expert >= 0), "probe tensor class mismatch");
        Slice want{t->shard, t->offset, t->bytes};
        if (routed) {
            const uint64_t sb = t->bytes / uint64_t(h.expert_count);
            want.offset = add(want.offset, multiply(uint64_t(p.expert), sb)); want.bytes = sb; ++expert_probes;
        }
        require(p.slice.shard == want.shard && p.slice.offset == want.offset && p.slice.bytes == want.bytes, "gguf_reader offset probe mismatch: " + p.name);
    }
    require(expert_probes == 3, "expected three expert and three dense probes");
}
void Model::print_summary() const {
    int kda = 0, mla = 0;
    for (const auto& l : layers) if (!l.nextn) (l.attention == LayerKind::Attention::KDA ? kda : mla)++;
    std::cout << architecture << ": " << hparams.main_block_count << " main blocks (" << kda << " KDA, " << mla << " MLA+DSA), "
              << hparams.nextn_predict_layers << " NextN; " << tensors_.size() << " tensors, " << shards.size() << " shards\n";
    for (const auto& kv : bytes_by_class) std::cout << kv.first << ": " << kv.second << " bytes\n";
    for (int il = 0; il < hparams.block_count; ++il) {
        if (!layers[size_t(il)].moe) continue;
        std::cout << "layer " << il << ":";
        for (Role r : {Role::gate, Role::up, Role::down}) {
            const auto* e = expert_role(il, r);
            std::cout << ' ' << role_name(r) << '=' << type_name(e->type) << '/' << e->slice_bytes << "B@shard" << e->shard;
        }
        std::cout << '\n';
    }
    std::cout << "tokenizer " << tokenizer.model << '/' << tokenizer.pre << ", vocab " << tokenizer.vocab_size << ", EOG:";
    for (auto id : tokenizer.eog_ids) std::cout << ' ' << id;
    std::cout << '\n';
}
} // namespace strata::glm
