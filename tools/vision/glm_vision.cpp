// Independent GLM-5.3-Flash image export; no decoder context or inference.
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "nlohmann/json.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 16384
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
namespace fs = std::filesystem;
using json = nlohmann::json;
constexpr int32_t width = 4096;
constexpr int max_image_tokens = 8000; // pinned projector metadata: 6272000 / (28 * 28)
constexpr size_t max_image_bytes = 64 * 1024 * 1024;
constexpr uint64_t max_image_pixels = 16 * 1024 * 1024;
constexpr size_t max_prompt_bytes = 1024 * 1024;

[[noreturn]] void fail(const std::string & message) { throw std::runtime_error(message); }
void require(bool condition, const std::string & message) { if (!condition) fail(message); }
std::string path_utf8(const fs::path & path) { return path.u8string(); }
fs::path absolute_path(const std::string & path) { return fs::absolute(fs::u8path(path)).lexically_normal(); }

struct options {
    std::string mmproj, model, image, out, provenance;
    std::string prompt = mtmd_default_marker();
    bool gpu = false, add_special = false, help = false;
    int threads = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    int image_limit = max_image_tokens;
};
int positive_int(const std::string & text, int low, int high) {
    require(!text.empty() && text.find_first_not_of("0123456789") == std::string::npos, "invalid integer: " + text);
    const auto number = std::stoll(text);
    require(number >= low && number <= high, "integer outside supported range: " + text);
    return static_cast<int>(number);
}
options parse_options(int argc, char ** argv) {
    options opt;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        require(seen.insert(arg).second, "repeated option " + arg + "; multiple images are unsupported");
        const auto next = [&]() {
            require(i + 1 < argc, "missing value for " + arg);
            return std::string(argv[++i]);
        };
        if (arg == "--mmproj") opt.mmproj = next();
        else if (arg == "--model") opt.model = next();
        else if (arg == "--image") opt.image = next();
        else if (arg == "--prompt") opt.prompt = next();
        else if (arg == "--out") opt.out = next();
        else if (arg == "--provenance") opt.provenance = next();
        else if (arg == "--threads") opt.threads = positive_int(next(), 1, 256);
        else if (arg == "--max-image-tokens") opt.image_limit = positive_int(next(), 16, max_image_tokens);
        else if (arg == "--gpu") opt.gpu = true;
        else if (arg == "--add-special") opt.add_special = true;
        else if (arg == "--help") opt.help = true;
        else fail("unsupported option " + arg + "; audio, video and multiple images are unsupported");
    }
    if (opt.help) return opt;
    for (const auto * arg : {"--mmproj", "--model", "--image", "--out"})
        require(seen.count(arg) != 0, std::string("required option: ") + arg);
    require(!opt.mmproj.empty() && !opt.model.empty() && !opt.image.empty() && !opt.out.empty(), "paths must not be empty");
    require(opt.prompt.size() <= max_prompt_bytes, "prompt exceeds 1 MiB");
    return opt;
}
void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) std::cerr << text;
}
struct backend_guard {
    backend_guard() { llama_backend_init(); }
    ~backend_guard() { llama_backend_free(); }
};
template<class T, void (*free_fn)(T *)>
using owner = std::unique_ptr<T, decltype(free_fn)>;

std::string gguf_string(const gguf_context * meta, const char * key) {
    const auto idx = gguf_find_key(meta, key);
    if (idx < 0) return {};
    require(gguf_get_kv_type(meta, idx) == GGUF_TYPE_STRING, std::string("invalid string metadata: ") + key);
    return gguf_get_val_str(meta, idx);
}
void check_projector(const std::string & path) {
    owner<gguf_context, gguf_free> meta(gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    require(meta != nullptr, "cannot read projector metadata");
    auto type = gguf_string(meta.get(), "clip.projector_type");
    if (type.empty()) type = gguf_string(meta.get(), "clip.vision.projector_type");
    require(type == "glm5v", "only the glm5v projector is supported; found: " + type);
    const auto idx = gguf_find_key(meta.get(), "clip.vision.projection_dim");
    require(idx >= 0 && gguf_get_kv_type(meta.get(), idx) == GGUF_TYPE_UINT32, "missing UINT32 projection_dim");
    require(gguf_get_val_u32(meta.get(), idx) == width, "GLM export requires projection_dim = 4096");
}
llama_token special_token(const llama_vocab * vocab, const char * spelling) {
    std::array<llama_token, 8> tokens{};
    const auto n = llama_tokenize(vocab, spelling, static_cast<int32_t>(std::strlen(spelling)),
                                  tokens.data(), static_cast<int32_t>(tokens.size()), false, true);
    require(n == 1 && tokens[0] != LLAMA_TOKEN_NULL, std::string("vocabulary lacks special token: ") + spelling);
    require((llama_vocab_get_attr(vocab, tokens[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0,
            std::string("not a special vocabulary token: ") + spelling);
    return tokens[0];
}
uint32_t be32(const unsigned char * p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
void check_still_format(const std::vector<unsigned char> & bytes) {
    const auto * b = bytes.data();
    const size_t n = bytes.size();
    const unsigned char png[] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (n >= 8 && std::memcmp(b, png, 8) == 0) {
        // stb would silently select the first frame of APNG; reject its animation control chunk.
        size_t off = 8;
        bool ended = false;
        while (off <= n && n - off >= 12) {
            const size_t len = be32(b + off);
            require(len <= n - off - 12, "truncated PNG chunk");
            require(std::memcmp(b + off + 4, "acTL", 4) != 0, "animated PNG/video is unsupported");
            const bool is_end = std::memcmp(b + off + 4, "IEND", 4) == 0;
            off += len + 12;
            if (is_end) { ended = true; break; }
        }
        require(ended && off == n, "PNG must contain exactly one complete image without trailing media");
        return;
    }
    if (n >= 2 && b[0] == 0xff && b[1] == 0xd8) {
        // Reject JPEG multi-picture containers (MPO/MPF) before the still-image decoder.
        size_t off = 2;
        bool in_scan = false;
        while (off < n) {
            if (in_scan) {
                while (off < n && b[off] != 0xff) ++off;
                require(off < n, "JPEG has no end-of-image marker");
            }
            require(b[off++] == 0xff, "invalid JPEG header");
            while (off < n && b[off] == 0xff) ++off;
            require(off < n, "truncated JPEG marker");
            const unsigned char marker = b[off++];
            if (in_scan && marker == 0x00) continue; // escaped entropy byte
            if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
            if (marker == 0xd9) {
                require(off == n, "JPEG must contain exactly one image without trailing media");
                return;
            }
            require(marker != 0xd8 && marker != 0x00, "multiple/invalid JPEG image markers");
            in_scan = false;
            require(n - off >= 2, "truncated JPEG segment");
            const size_t len = (size_t(b[off]) << 8) | b[off + 1];
            require(len >= 2 && len <= n - off, "invalid JPEG segment length");
            require(!(marker == 0xe2 && len >= 6 && std::memcmp(b + off + 2, "MPF\0", 4) == 0),
                    "multiple-picture JPEG/MPO is unsupported");
            off += len;
            in_scan = marker == 0xda;
        }
        fail("incomplete JPEG");
    }
    if (n >= 14 && b[0] == 'B' && b[1] == 'M') {
        const uint32_t declared = uint32_t(b[2]) | (uint32_t(b[3]) << 8) |
                                  (uint32_t(b[4]) << 16) | (uint32_t(b[5]) << 24);
        require(declared == n, "BMP must contain exactly one image");
        return;
    }
    fail("only still PNG, JPEG and BMP are supported; audio/video/GIF/WebP/TIFF are rejected");
}
owner<mtmd_bitmap, mtmd_bitmap_free> load_image(const fs::path & path) {
    require(fs::is_regular_file(path), "image is not a regular file");
    const auto length = fs::file_size(path);
    require(length > 0 && length <= max_image_bytes, "image must be between 1 byte and 64 MiB");
    std::vector<unsigned char> bytes(static_cast<size_t>(length));
    std::ifstream in(path, std::ios::binary);
    require(bool(in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()))),
            "cannot read image");
    check_still_format(bytes);
    int x = 0, y = 0, channels = 0;
    require(stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &x, &y, &channels) != 0,
            "invalid image header");
    require(x > 0 && y > 0 && x <= STBI_MAX_DIMENSIONS && y <= STBI_MAX_DIMENSIONS &&
            uint64_t(x) * uint64_t(y) <= max_image_pixels, "image exceeds 16384 per axis or 16 Mi pixels");
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgb(
        stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &x, &y, &channels, 3), stbi_image_free);
    require(rgb != nullptr, "cannot decode still image");
    owner<mtmd_bitmap, mtmd_bitmap_free> bitmap(mtmd_bitmap_init(static_cast<uint32_t>(x),
                                                               static_cast<uint32_t>(y), rgb.get()), mtmd_bitmap_free);
    require(bitmap != nullptr && !mtmd_bitmap_is_audio(bitmap.get()), "cannot construct image bitmap");
    mtmd_bitmap_set_mergeable(bitmap.get(), false);
    return bitmap;
}
fs::path executable_dir(const char * argv0) {
#ifdef _WIN32
    (void) argv0;
    std::vector<wchar_t> buffer(32768);
    const auto n = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    require(n > 0 && n < buffer.size(), "cannot locate executable for provenance");
    return fs::path(std::wstring(buffer.data(), n)).parent_path();
#else
    return fs::absolute(fs::u8path(argv0)).parent_path();
#endif
}
json projector_provenance(const fs::path & mmproj, const fs::path & record, bool explicit_record) {
    json result{{"path", path_utf8(mmproj)}, {"size_bytes", fs::file_size(mmproj)}, {"sha256", nullptr},
                {"sha256_status", "unavailable"}, {"build_provenance", nullptr}};
    if (!fs::is_regular_file(record)) {
        require(!explicit_record, "explicit provenance file is missing");
        return result;
    }
    require(fs::file_size(record) <= 4 * 1024 * 1024, "provenance file is too large");
    std::ifstream in(record);
    const json saved = json::parse(in);
    result["build_provenance"] = path_utf8(record);
    const auto & p = saved.at("mmproj");
    std::error_code identity_error;
    bool matches = fs::equivalent(mmproj, fs::u8path(p.at("path").get<std::string>()), identity_error) && !identity_error &&
                   p.at("size_bytes").get<uint64_t>() == fs::file_size(mmproj);
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA attr{};
    require(GetFileAttributesExW(mmproj.c_str(), GetFileExInfoStandard, &attr) != 0, "cannot stat projector");
    const uint64_t ticks = (uint64_t(attr.ftLastWriteTime.dwHighDateTime) << 32) | attr.ftLastWriteTime.dwLowDateTime;
    matches = matches && p.at("mtime_windows_100ns").get<uint64_t>() == ticks;
#else
    // The current provenance identity contract is Windows-specific.
    matches = false;
#endif
    const auto hash = p.at("sha256").get<std::string>();
    require(hash.size() == 64 && hash.find_first_not_of("0123456789abcdef") == std::string::npos,
            "invalid projector SHA256 in provenance");
    if (matches) {
        result["sha256"] = hash;
        result["sha256_status"] = "build_wrapper_hashed;runtime_path_size_mtime_match";
        result["source"] = p.at("source");
    } else {
        require(!explicit_record, "projector does not match explicit provenance path/size/mtime");
        result["sha256_status"] = "build_provenance_identity_mismatch";
    }
    return result;
}
struct output_bundle {
    fs::path directory;
    std::vector<fs::path> created;
    bool complete = false;
    explicit output_bundle(const fs::path & root) {
        fs::create_directories(root);
        require(fs::is_directory(root), "--out must be a directory");
        std::random_device random;
        const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
        for (int i = 0; i < 32; ++i) {
            directory = root / ("glm-vision-" + std::to_string(stamp) + "-" + std::to_string(random()));
            if (fs::create_directory(directory)) return;
        }
        fail("cannot reserve unique output directory");
    }
    ~output_bundle() {
        if (!complete) {
            std::error_code ec;
            for (const auto & path : created) fs::remove(path, ec);
            fs::remove(directory, ec); // never recursively delete an output root
        }
    }
    fs::path file(const std::string & name) {
        const auto path = directory / name;
        created.push_back(path);
        return path;
    }
};
void write_embeddings(const fs::path & path, const float * data, size_t n) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "GVE1 requires IEEE754 F32");
    const int32_t header[8] = {0x31455647, 1, static_cast<int32_t>(n), width, 0, 0, 0, 0};
    require(*reinterpret_cast<const unsigned char *>(header) == 'G', "GVE1 requires little-endian host");
    const auto bytes = n * static_cast<size_t>(width) * sizeof(float);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(bool(out), "cannot create embedding file");
    out.write(reinterpret_cast<const char *>(header), sizeof(header));
    out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(bytes));
    out.flush();
    require(bool(out), "embedding write failed");
    out.close();
    require(!out.fail() && fs::file_size(path) == sizeof(header) + bytes, "embedding close/size mismatch");
}
int run(const options & opt, const char * argv0) {
    const auto mmproj = absolute_path(opt.mmproj), model = absolute_path(opt.model), image = absolute_path(opt.image);
    require(fs::is_regular_file(mmproj) && fs::is_regular_file(model), "model and projector must be local regular files");
    const auto record = opt.provenance.empty() ? executable_dir(argv0) / "build-provenance.json" :
                                               absolute_path(opt.provenance);
    const auto provenance = projector_provenance(mmproj, record, !opt.provenance.empty());
    check_projector(path_utf8(mmproj));
    auto bitmap = load_image(image); // reject unsupported media before initializing model backends
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    backend_guard backend;
    auto model_params = llama_model_default_params();
    model_params.vocab_only = true;
    model_params.n_gpu_layers = 0;
    owner<llama_model, llama_model_free> text(
        llama_model_load_from_file(path_utf8(model).c_str(), model_params), llama_model_free);
    require(text != nullptr, "cannot load text model vocabulary");
    char architecture[128]{};
    require(llama_model_meta_val_str(text.get(), "general.architecture", architecture, sizeof(architecture)) > 0 &&
            std::string(architecture) == "glm5-next", "text vocabulary must come from a glm5-next model");
    const auto * vocab = llama_model_get_vocab(text.get());
    require(vocab != nullptr, "text model has no vocabulary");
    const auto begin_token = special_token(vocab, "<|begin_of_image|>");
    const auto end_token = special_token(vocab, "<|end_of_image|>");
    auto params = mtmd_context_params_default();
    params.use_gpu = opt.gpu;
    params.print_timings = false;
    params.warmup = false;
    params.n_threads = opt.threads;
    params.image_max_tokens = opt.image_limit;
    owner<mtmd_context, mtmd_free> ctx(mtmd_init_from_file(path_utf8(mmproj).c_str(), text.get(), params), mtmd_free);
    require(ctx != nullptr && mtmd_support_vision(ctx.get()), "cannot initialize GLM vision projector");
    require(!mtmd_support_audio(ctx.get()), "audio projectors are unsupported");
    require(!mtmd_decode_use_mrope(ctx.get()), "non-linear/M-RoPE decoder positions are unsupported");
    const std::string marker = mtmd_get_marker(ctx.get());
    require(!marker.empty(), "mtmd returned an empty marker");
    std::string prompt = opt.prompt;
    size_t markers = 0;
    for (size_t off = 0; (off = prompt.find(marker, off)) != std::string::npos; off += marker.size()) ++markers;
    require(markers <= 1, "multiple media markers/images are unsupported");
    const bool inserted = markers == 0;
    if (inserted) prompt = marker + (prompt.empty() ? "" : "\n" + prompt);
    require(prompt.size() <= max_prompt_bytes, "effective prompt exceeds 1 MiB");
    owner<mtmd_input_chunks, mtmd_input_chunks_free> chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
    require(chunks != nullptr, "cannot allocate chunk list");
    const mtmd_input_text input{prompt.data(), prompt.size(), opt.add_special, true};
    const mtmd_bitmap * images[] = {bitmap.get()};
    require(mtmd_tokenize(ctx.get(), chunks.get(), &input, images, 1) == 0, "mtmd tokenization/preprocessing failed");

    json ordered = json::array();
    int64_t offset = 0;
    size_t image_count = 0, image_index = 0;
    // Validate the entire list before writing or encoding: no discarded text/media chunks.
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
        require(chunk != nullptr, "mtmd returned a null chunk");
        const auto n = mtmd_input_chunk_get_n_tokens(chunk);
        const auto n_positions = mtmd_input_chunk_get_n_pos(chunk);
        require(n > 0 && n <= static_cast<size_t>(INT32_MAX) && n_positions >= 0 &&
                static_cast<size_t>(n_positions) == n, "unsupported position count: n_positions must equal n_tokens");
        require(offset + static_cast<int64_t>(n) <= INT32_MAX, "position range exceeds int32");
        json entry{{"index", i}, {"n_tokens", n}, {"n_positions", n_positions},
                   {"token_offset", offset}, {"position_offset", offset}, {"positions_mode", "linear"}};
        switch (mtmd_input_chunk_get_type(chunk)) {
            case MTMD_INPUT_CHUNK_TYPE_TEXT: {
                size_t count = 0;
                const auto * tokens = mtmd_input_chunk_get_tokens_text(chunk, &count);
                require(tokens != nullptr && count == n, "invalid text chunk");
                std::vector<llama_token> ids(tokens, tokens + count);
                for (const auto id : ids)
                    require(id >= 0 && id < llama_vocab_n_tokens(vocab), "invalid text token ID");
                entry["type"] = "text";
                entry["token_ids"] = ids;
                break;
            }
            case MTMD_INPUT_CHUNK_TYPE_IMAGE: {
                ++image_count; image_index = i;
                require(n <= static_cast<size_t>(opt.image_limit), "image token budget exceeded");
                require(!mtmd_decode_use_non_causal(ctx.get(), chunk), "non-causal image attention is unsupported");
                const auto * tokens = mtmd_input_chunk_get_tokens_image(chunk);
                require(tokens != nullptr && mtmd_image_tokens_get_n_tokens(tokens) == n, "invalid image chunk");
                for (size_t row = 0; row < n; ++row) {
                    const auto pos = mtmd_image_tokens_get_decoder_pos(tokens, 0, row);
                    require(pos.t == row && pos.x == row && pos.y == row && pos.z == row,
                            "non-linear positions at image row " + std::to_string(row) + ": (" +
                            std::to_string(pos.t) + "," + std::to_string(pos.x) + "," +
                            std::to_string(pos.y) + "," + std::to_string(pos.z) + ")");
                }
                entry["type"] = "image";
                entry["width"] = width;
                entry["dtype"] = "float32";
                entry["layout"] = "token_major";
                entry["embedding_file"] = "image-" + std::to_string(i) + ".gve1";
                entry["header_bytes"] = 32;
                entry["byte_length"] = 32 + n * static_cast<size_t>(width) * sizeof(float);
                entry["attention_mode"] = "causal";
                break;
            }
            case MTMD_INPUT_CHUNK_TYPE_AUDIO: fail("audio chunks are unsupported");
            default: fail("unknown mtmd chunk type; export aborted");
        }
        ordered.push_back(std::move(entry));
        offset += n_positions;
    }
    require(image_count == 1, "exactly one image chunk is supported; tiled/multiple images are rejected");
    require(image_index > 0 && image_index + 1 < ordered.size(), "missing image boundary text chunks");
    require(ordered[image_index - 1]["type"] == "text" && ordered[image_index + 1]["type"] == "text" &&
            ordered[image_index - 1]["token_ids"].back().get<llama_token>() == begin_token &&
            ordered[image_index + 1]["token_ids"].front().get<llama_token>() == end_token,
            "mtmd returned an unsupported GLM boundary token ordering");

    const auto * chunk = mtmd_input_chunks_get(chunks.get(), image_index);
    require(mtmd_encode_chunk(ctx.get(), chunk) == 0, "vision encoding failed");
    const auto * embeddings = mtmd_get_output_embd(ctx.get());
    require(embeddings != nullptr, "mtmd returned null embeddings");
    output_bundle output(absolute_path(opt.out));
    write_embeddings(output.file(ordered[image_index]["embedding_file"].get<std::string>()),
                     embeddings, mtmd_input_chunk_get_n_tokens(chunk));
    json manifest{
        {"schema", "glm-vision-manifest"}, {"version", 1}, {"model_family", "GLM-5.3-Flash"},
        {"mmproj", provenance}, {"text_model", {{"path", path_utf8(model)}, {"vocab_only", true},
                                               {"architecture", architecture}}},
        {"image", {{"path", path_utf8(image)}, {"width", mtmd_bitmap_get_nx(bitmap.get())},
                    {"height", mtmd_bitmap_get_ny(bitmap.get())}}},
        {"prompt", {{"effective_text", prompt}, {"media_marker", marker}, {"marker_inserted", inserted},
                     {"add_special", opt.add_special}, {"parse_special", true}, {"chat_template_applied", false}}},
        {"backend", opt.gpu ? "gpu_requested" : "cpu"}, {"threads", opt.threads},
        {"width", width}, {"positions_mode", "linear"}, {"position_base", 0},
        {"n_tokens", offset}, {"n_positions", offset}, {"chunks", ordered},
        {"binary", {{"magic", "GVE1"}, {"magic_int32", 0x31455647}, {"version", 1},
                     {"endianness", "little"}, {"header_int32_count", 8}, {"reserved", {0, 0, 0, 0}}}}
    };
    const auto manifest_path = output.file("manifest.json");
    std::ofstream out(manifest_path, std::ios::binary);
    out << manifest.dump(2) << '\n';
    out.flush();
    require(bool(out), "manifest write failed");
    out.close();
    require(!out.fail(), "manifest close failed");
    output.complete = true;
    std::cout << path_utf8(manifest_path) << '\n';
    return 0;
}
} // namespace

int encoder_main(int argc, char ** argv) {
    try {
        const auto opt = parse_options(argc, argv);
        if (opt.help) {
            std::cout << "glm-vision --mmproj FILE --model FILE --image FILE --out DIRECTORY [--prompt TEXT]\n"
                         "  [--threads 1..256] [--max-image-tokens 16..8000] [--gpu] [--add-special]\n"
                         "  [--provenance FILE]  CPU default; one still PNG/JPEG/BMP; outputs a unique bundle.\n";
            return 0;
        }
        return run(opt, argv[0]);
    } catch (const std::exception & error) {
        std::cerr << "glm-vision: " << error.what() << '\n';
        return 1;
    }
}

#ifdef _WIN32
int wmain(int argc, wchar_t ** argv) {
    try {
        std::vector<std::string> utf8;
        std::vector<char *> args;
        utf8.reserve(argc);
        args.reserve(argc);
        for (int i = 0; i < argc; ++i) {
            const int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1, nullptr, 0, nullptr, nullptr);
            require(n > 0, "invalid UTF-16 command-line argument");
            std::string value(static_cast<size_t>(n), '\0');
            require(WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1, value.data(), n, nullptr, nullptr) != 0,
                    "cannot convert command-line argument");
            value.pop_back();
            utf8.push_back(std::move(value));
        }
        for (auto & value : utf8) args.push_back(value.data());
        return encoder_main(argc, args.data());
    } catch (const std::exception & error) {
        std::cerr << "glm-vision: " << error.what() << '\n';
        return 1;
    }
}
#else
int main(int argc, char ** argv) { return encoder_main(argc, argv); }
#endif
