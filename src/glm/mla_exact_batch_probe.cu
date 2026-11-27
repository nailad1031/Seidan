// Public MLACAP1 replay only. Parent runs this finite GPU diagnostic under gpu_lock.
#include "strata/glm/dsa.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace {
constexpr size_t MiB = size_t(1) << 20;
constexpr size_t AllocationLimit = 1024 * MiB;
constexpr size_t FreeFloor = 2304 * MiB;
constexpr int Heads = 64, Window = 64;
struct Failure : std::runtime_error {
    int code;
    Failure(int c, const std::string& message) : std::runtime_error(message), code(c) {}
};
void require(bool condition, const std::string& message, int code = 2) {
    if (!condition) throw Failure(code, message);
}
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw Failure(3, std::string(operation) + ": " + cudaGetErrorString(status));
}
uint32_t bits(float value) {
    uint32_t result; std::memcpy(&result, &value, sizeof(result)); return result;
}
bool finite_bits(float value) { return (bits(value) & 0x7f800000u) != 0x7f800000u; }
void finite(const std::vector<float>& data) {
    for (float value : data) require(finite_bits(value), "nonfinite captured F32 section");
}
void finite_half_blocks(const std::vector<uint8_t>& data, size_t stride) {
    require(data.size() % stride == 0, "invalid half-block section");
    for (size_t i = 0; i < data.size(); i += stride) {
        const uint16_t scale = uint16_t(data[i]) | (uint16_t(data[i + 1]) << 8);
        require((scale & 0x7c00u) != 0x7c00u, "nonfinite captured half scale");
    }
}
std::string quote(const std::string& value) {
    std::ostringstream result; result << '"';
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') result << '\\' << char(ch);
        else if (ch < 32 || ch > 126)
            result << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << int(ch) << std::dec;
        else result << char(ch);
    }
    result << '"'; return result.str();
}
int bounded(const char* text, int low, int high) {
    int value = 0; const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, value);
    require(text != end && *text >= '0' && *text <= '9' && parsed.ec == std::errc() &&
            parsed.ptr == end && value >= low && value <= high, "invalid bounded numeric argument");
    return value;
}
struct Options { std::string path; int tokens = 64, reps = 10; };
void usage() {
    std::puts("strata-glm-mla-exact-batch-probe <PUBLIC MLACAP1 file> [T64..2048; default64] [reps1..50; default10]\n"
              "Whole-batch allocation must be at most1GiB; retain2304MiB device-free memory.\n"
              "T>64 is synthetic modulo64 repetition. Run only under the parent's gpu_lock.\n"
              "Local CUDA-event API intervals only: no TTFT/prefill/E2E, resource peaks, or adoption.");
}
Options parse(int argc, char** argv) {
    require(argc >= 2 && argc <= 4, "expected capture path, optional T and repetitions; use --help");
    Options options; options.path = argv[1]; require(!options.path.empty(), "empty capture path");
    if (argc >= 3) options.tokens = bounded(argv[2], 64, 2048);
    if (argc == 4) options.reps = bounded(argv[3], 1, 50);
    return options;
}
struct Capture {
    std::array<uint32_t, 16> header{};
    uint64_t position = 0, fnv = 14695981039346656037ull;
    size_t bytes = 0;
    int rows = 0, cols = 0;
    std::vector<float> rounded, reference;
    std::vector<uint8_t> weights;
};
void fingerprint(uint64_t& hash, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) { hash ^= p[i]; hash *= 1099511628211ull; }
}
template<class T> std::vector<T> read(std::ifstream& file, size_t count, uint64_t& hash) {
    std::vector<T> result(count);
    const size_t bytes = count * sizeof(T);
    require(bool(file.read(reinterpret_cast<char*>(result.data()), std::streamsize(bytes))), "truncated capture section");
    fingerprint(hash, result.data(), bytes); return result;
}
Capture load(const std::string& path) {
    const uint32_t endian = 1;
    require(*reinterpret_cast<const uint8_t*>(&endian) == 1 && sizeof(float) == 4 &&
            std::numeric_limits<float>::is_iec559, "requires little-endian IEEE F32");
    const auto supplied = std::filesystem::u8path(path);
    require(std::filesystem::is_regular_file(supplied), "capture must be a regular file");
    std::ifstream file(supplied, std::ios::binary | std::ios::ate);
    require(bool(file), "cannot open supplied public capture");
    const std::streamoff length = file.tellg();
    require(length >= 72 && length <= std::streamoff(64 * MiB), "capture size outside72bytes..64MiB");
    file.seekg(0); Capture capture; char magic[8]{};
    require(bool(file.read(magic, 8)) && std::memcmp(magic, "MLACAP1\0", 8) == 0 &&
            bool(file.read(reinterpret_cast<char*>(capture.header.data()), 64)), "invalid MLACAP1 header");
    fingerprint(capture.fnv, magic, 8); fingerprint(capture.fnv, capture.header.data(), 64);
    const auto& h = capture.header;
    require(h[0] == 1 && h[1] <= 1 && h[2] < 128 && h[3] >= 64 && h[3] <= 2048 &&
            h[4] == Window && h[5] == Heads && h[6] == (h[1] ? 256u : 512u) &&
            h[7] == (h[1] ? 512u : 256u) && h[8] <= 1 && h[11] == 8 && h[12] == 8 &&
            h[13] == 0 && h[14] == 0 && h[15] == 0, "unsupported capture geometry/version/flags");
    capture.position = uint64_t(h[9]) | (uint64_t(h[10]) << 32);
    require(capture.position <= 131072, "capture position outside bounds");
    capture.rows = int(h[6]); capture.cols = int(h[7]);
    const size_t input = size_t(Window) * Heads * capture.cols;
    const size_t output = size_t(Window) * Heads * capture.rows;
    const size_t packed_bytes = size_t(Window) * Heads * (capture.cols / 32) * 36;
    const size_t weight_bytes = size_t(Heads) * capture.rows * (capture.cols / 32) * 34;
    const size_t quantized_bytes = h[8] ? packed_bytes : input * sizeof(float);
    capture.bytes = 72 + input * 8 + packed_bytes + weight_bytes + output * 12 + quantized_bytes;
    require(length == std::streamoff(capture.bytes), "capture size does not exactly match header");
    auto original = read<float>(file, input, capture.fnv);
    capture.rounded = read<float>(file, input, capture.fnv);
    auto packed = read<uint8_t>(file, packed_bytes, capture.fnv);
    capture.weights = read<uint8_t>(file, weight_bytes, capture.fnv);
    capture.reference = read<float>(file, output, capture.fnv);
    auto candidate = read<float>(file, output, capture.fnv);
    auto actual = read<float>(file, output, capture.fnv);
    auto quantized = read<uint8_t>(file, quantized_bytes, capture.fnv);
    require(file.peek() == std::char_traits<char>::eof() && !file.bad(), "capture changed or has trailing bytes");
    finite(original); finite(capture.rounded); finite(capture.reference); finite(candidate); finite(actual);
    finite_half_blocks(capture.weights, 34); finite_half_blocks(packed, 36);
    if (h[8]) finite_half_blocks(quantized, 36);
    else for (size_t i = 0; i < input; ++i) {
        float value; std::memcpy(&value, quantized.data() + i * 4, 4);
        require(finite_bits(value), "nonfinite actual quantized F32 section");
    }
    const size_t blocks = size_t(capture.cols) / 32;

    for (size_t b = 0; b < packed.size() / 36; ++b) {

        const uint8_t* p = packed.data() + b * 36;

        require(p[2] == 0 && p[3] == 0, "nonzero packed padding");

        const uint16_t u = uint16_t(p[0]) | (uint16_t(p[1]) << 8);

        const int e = (u >> 10) & 31, m = u & 1023;

        const double magnitude = e ? std::ldexp(1.0 + double(m) / 1024, e - 15)

                                   : std::ldexp(double(m), -24);

        const float scale = float((u & 0x8000u) ? -magnitude : magnitude);

        require(!(scale < 0.0f), "negative packed half scale");

        const size_t head = b / (Window * blocks);

        const size_t token = (b / blocks) % Window;

        const size_t block = b % blocks;

        for (size_t j = 0; j < 32; ++j) {

            const int q = p[4 + j] < 128 ? int(p[4 + j]) : int(p[4 + j]) - 256;

            require(q != -128, "invalid packed -128");

            volatile float product = float(q) * scale;

            const float reconstructed = product;

            const float rounded_value = capture.rounded[

                (token * Heads + head) * capture.cols + block * 32 + j];

            require(bits(reconstructed) == bits(rounded_value) ||

                    (reconstructed == 0.0f && rounded_value == 0.0f),

                    "packed/rounded mismatch beyond zero signs");

        }

    }

    const void* expected_quantized = h[8]

        ? static_cast<const void*>(packed.data())

        : static_cast<const void*>(capture.rounded.data());

    require(std::memcmp(quantized.data(), expected_quantized, quantized_bytes) == 0,

            "actual_quantized does not match dispatch");

    const auto& expected_actual = h[8] ? candidate : capture.reference;

    require(std::memcmp(actual.data(), expected_actual.data(), output * sizeof(float)) == 0,

            "actual does not match dispatch");

    return capture;

}
struct Comparison {
    size_t elements = 0, different = 0, first = 0;
    double max_abs = 0, squared = 0;
    bool pass() const { return different == 0; }
    void print() const {
        std::cout << "{\"elements\":" << elements << ",\"finite\":true,\"bit_mismatches\":" << different
                  << ",\"bitwise_equal\":" << (pass() ? "true" : "false") << ",\"max_abs\":" << max_abs
                  << ",\"rmse\":" << std::sqrt(squared / double(elements)) << ",\"first_mismatch_index\":";
        if (pass()) std::cout << "null"; else std::cout << first;
        std::cout << '}';
    }
};
Comparison compare(const float* got, const float* expected, size_t count) {
    Comparison result; result.elements = count;
    require(count > 0, "empty output comparison", 5);
    for (size_t i = 0; i < count; ++i) {
        require(finite_bits(got[i]) && finite_bits(expected[i]), "nonfinite GPU output/reference", 5);
        if (bits(got[i]) != bits(expected[i])) {
            if (result.different == 0) result.first = i;
            ++result.different;
        }
        const double delta = std::fabs(double(got[i]) - double(expected[i]));
        result.max_abs = std::max(result.max_abs, delta); result.squared += delta * delta;
    }
    return result;
}
struct Memory { size_t free = 0, total = 0; };
Memory guard(size_t allocation = 0) {
    Memory result; check(cudaMemGetInfo(&result.free, &result.total), "cudaMemGetInfo");
    require(result.free >= FreeFloor && allocation <= result.free - FreeFloor,
            "device0 free memory cannot retain2304MiB floor", 4); return result;
}
struct DeviceState {
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, middle = nullptr, end = nullptr;
    uint8_t* weights = nullptr;
    float* input = nullptr; float* reference = nullptr; float* candidate = nullptr;
    DeviceState() = default;
    DeviceState(const DeviceState&) = delete;
    DeviceState& operator=(const DeviceState&) = delete;
    cudaError_t cleanup() noexcept {
        cudaError_t first = cudaSuccess;
        const auto note = [&](cudaError_t status) { if (first == cudaSuccess && status != cudaSuccess) first = status; };
        if (stream) note(cudaStreamSynchronize(stream));
        if (weights) { note(cudaFree(weights)); weights = nullptr; }
        if (input) { note(cudaFree(input)); input = nullptr; }
        if (reference) { note(cudaFree(reference)); reference = nullptr; }
        if (candidate) { note(cudaFree(candidate)); candidate = nullptr; }
        if (start) { note(cudaEventDestroy(start)); start = nullptr; }
        if (middle) { note(cudaEventDestroy(middle)); middle = nullptr; }
        if (end) { note(cudaEventDestroy(end)); end = nullptr; }
        if (stream) { note(cudaStreamDestroy(stream)); stream = nullptr; }
        return first;
    }
    void close() { check(cleanup(), "drain/cleanup"); }
    ~DeviceState() {
        const cudaError_t status = cleanup();
        if (status != cudaSuccess) std::fprintf(stderr, "MLA replay cleanup: %s\n", cudaGetErrorString(status));
    }
};
void launch(DeviceState& gpu, const Capture& capture, int tokens, bool exact) {
    if (exact)
        strata::glm::q8_0_head_gemv_exact_batch(gpu.weights, gpu.input, gpu.candidate, Heads,
                                               capture.rows, capture.cols, tokens, gpu.stream);
    else
        strata::glm::q8_0_head_gemv(gpu.weights, gpu.input, gpu.reference, Heads,
                                   capture.rows, capture.cols, tokens, gpu.stream);
    check(cudaGetLastError(), exact ? "exact_batch launch" : "reference launch");
}
void print_array(const std::vector<float>& values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
    std::cout << ']';
}
int execute(const Options& options) {
    Capture capture = load(options.path);
    const size_t input_count = size_t(options.tokens) * Heads * capture.cols;
    const size_t output_count = size_t(options.tokens) * Heads * capture.rows;
    const size_t input_bytes = input_count * sizeof(float), output_bytes = output_count * sizeof(float);
    const size_t allocated = capture.weights.size() + input_bytes + 2 * output_bytes;
    require(allocated <= AllocationLimit, "whole-batch weights/input/two outputs exceed1GiB allocation ceiling", 4);
    std::vector<float> rounded(input_count), reference(output_count), candidate(output_count);
    const size_t token_width = size_t(Heads) * capture.cols;
    for (int t = 0; t < options.tokens; ++t)
        std::memcpy(rounded.data() + size_t(t) * token_width,
                    capture.rounded.data() + size_t(t % Window) * token_width, token_width * sizeof(float));
    check(cudaSetDevice(0), "cudaSetDevice0");
    cudaDeviceProp property{}; check(cudaGetDeviceProperties(&property, 0), "device0 properties");
    require(property.major >= 12, "device0 requires the compiled SM120+ CUDA image", 4);
    DeviceState gpu; check(cudaStreamCreateWithFlags(&gpu.stream, cudaStreamNonBlocking), "stream create");
    guard(allocated);
    check(cudaMalloc(reinterpret_cast<void**>(&gpu.weights), capture.weights.size()), "allocate weights"); guard();
    check(cudaMalloc(reinterpret_cast<void**>(&gpu.input), input_bytes), "allocate rounded"); guard();
    check(cudaMalloc(reinterpret_cast<void**>(&gpu.reference), output_bytes), "allocate referenceY"); guard();
    check(cudaMalloc(reinterpret_cast<void**>(&gpu.candidate), output_bytes), "allocate candidateY");
    const Memory after_alloc = guard();
    check(cudaMemcpyAsync(gpu.weights, capture.weights.data(), capture.weights.size(), cudaMemcpyHostToDevice, gpu.stream), "copy weights once");
    check(cudaMemcpyAsync(gpu.input, rounded.data(), input_bytes, cudaMemcpyHostToDevice, gpu.stream), "copy rounded once");
    check(cudaMemsetAsync(gpu.reference, 0xff, output_bytes, gpu.stream), "poison reference output");
    check(cudaMemsetAsync(gpu.candidate, 0xff, output_bytes, gpu.stream), "poison candidate output");
    launch(gpu, capture, options.tokens, false); launch(gpu, capture, options.tokens, true);
    check(cudaMemcpyAsync(reference.data(), gpu.reference, output_bytes, cudaMemcpyDeviceToHost, gpu.stream), "read full reference");
    check(cudaMemcpyAsync(candidate.data(), gpu.candidate, output_bytes, cudaMemcpyDeviceToHost, gpu.stream), "read full candidate");
    check(cudaStreamSynchronize(gpu.stream), "correctness drain"); guard();
    const Comparison paired = compare(candidate.data(), reference.data(), output_count);
    const Comparison stored = compare(reference.data(), capture.reference.data(), capture.reference.size());
    std::vector<float> reference_ms, exact_ms;
    if (paired.pass() && stored.pass()) {
        check(cudaEventCreate(&gpu.start), "start event create");
        check(cudaEventCreate(&gpu.middle), "middle event create");
        check(cudaEventCreate(&gpu.end), "end event create"); guard();
        launch(gpu, capture, options.tokens, false); launch(gpu, capture, options.tokens, true);
        check(cudaStreamSynchronize(gpu.stream), "one warmup pair drain"); guard();
        for (int rep = 0; rep < options.reps; ++rep) {
            const bool first_exact = (rep % 2) != 0;
            guard(); check(cudaEventRecord(gpu.start, gpu.stream), "record start");
            launch(gpu, capture, options.tokens, first_exact);
            check(cudaEventRecord(gpu.middle, gpu.stream), "record middle");
            launch(gpu, capture, options.tokens, !first_exact);
            check(cudaEventRecord(gpu.end, gpu.stream), "record end");
            check(cudaEventSynchronize(gpu.end), "paired timing drain");
            float first = 0, second = 0;
            check(cudaEventElapsedTime(&first, gpu.start, gpu.middle), "first interval");
            check(cudaEventElapsedTime(&second, gpu.middle, gpu.end), "second interval");
            require(finite_bits(first) && finite_bits(second) && first > 0 && second > 0, "invalid local CUDA-event interval", 3);
            reference_ms.push_back(first_exact ? second : first); exact_ms.push_back(first_exact ? first : second);
            guard();
        }
    }
    const Memory after_work = guard();
    gpu.close(); // Check drain and every owned release before emitting any success.
    const bool pass = paired.pass() && stored.pass();
    std::cout << std::setprecision(17) << "{\"schema\":1,\"state\":" << quote(pass ? "completed" : "correctness_failed")
              << ",\"capture_path\":" << quote(options.path) << ",\"capture_fnv1a64\":" << quote(std::to_string(capture.fnv))
              << ",\"capture_bytes\":" << capture.bytes << ",\"role\":" << quote(capture.header[1] ? "value" : "key")
              << ",\"layer\":" << capture.header[2] << ",\"position\":" << capture.position
              << ",\"capture_actual_T\":" << capture.header[3] << ",\"window_T\":64,\"replay_T\":" << options.tokens
              << ",\"synthetic_repeated_case\":" << (options.tokens > Window ? "true" : "false")
              << ",\"input_scope\":" << quote(options.tokens > Window ? "captured rounded token rows repeated modulo64" : "captured64 rounded token rows")
              << ",\"heads\":64,\"rows\":" << capture.rows << ",\"cols\":" << capture.cols
              << ",\"device\":0,\"device_name\":" << quote(property.name)
              << ",\"allocation_bytes\":{\"weights\":" << capture.weights.size() << ",\"rounded\":" << input_bytes
              << ",\"referenceY\":" << output_bytes << ",\"candidateY\":" << output_bytes << ",\"total\":" << allocated
              << ",\"inclusive_ceiling\":" << AllocationLimit << "},\"free_floor_bytes\":" << FreeFloor
              << ",\"device_free_after_alloc_bytes\":" << after_alloc.free << ",\"device_free_after_work_bytes\":" << after_work.free
              << ",\"memory_scope\":\"two device0 observations; no resource peak claim\",\"reference_exact_all_elements\":";
    paired.print(); std::cout << ",\"reference_stored_first64\":"; stored.print();
    std::cout << ",\"timing_scope\":\"local CUDA-event API launch intervals on resident data; excludes copies, parsing and correctness; no TTFT/prefill/E2E\","
              << "\"timing_performed\":" << (pass ? "true" : "false") << ",\"warmup_pairs\":" << (pass ? 1 : 0)
              << ",\"timed_pairs\":" << reference_ms.size() << ",\"pair_order\":\"reference first on even reps; exact first on odd reps\","
              << "\"reference_ms\":";
    print_array(reference_ms); std::cout << ",\"exact_batch_ms\":"; print_array(exact_ms);
    std::cout << ",\"adoption\":false,\"engine_selector\":false}\n";
    return pass ? 0 : 5;
}
} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#endif
    if (argc == 2 && std::string(argv[1]) == "--help") { usage(); return 0; }
    try { return execute(parse(argc, argv)); }
    catch (const Failure& failure) {
        std::cout << "{\"schema\":1,\"state\":\"failed\",\"error\":" << quote(failure.what())
                  << ",\"exit_code\":" << failure.code << ",\"adoption\":false}\n";
        std::fprintf(stderr, "MLA exact-batch probe: %s\n", failure.what()); return failure.code;
    } catch (const std::exception& failure) {
        std::cout << "{\"schema\":1,\"state\":\"failed\",\"error\":" << quote(failure.what())
                  << ",\"exit_code\":2,\"adoption\":false}\n";
        std::fprintf(stderr, "MLA exact-batch probe: %s\n", failure.what()); return 2;
    }
}
