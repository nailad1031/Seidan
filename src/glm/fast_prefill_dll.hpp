// src/glm/fast_prefill_dll.hpp - GLMNEXT-26 gamma0 (opt-in, default OFF): loading the fast prefill DLL (prefix_native.dll)
// and the one thread every DLL call runs on.  Host only (no CUDA): src/glm/fast_dll_table_test.cpp runs fast_dll_open
// with a fake loader and FastPrefillWorker as it is; fast_prefill_dll.cpp holds the Windows side of the loader.
//
//  * fast_dll_open: the file's SHA-256 first (a mismatch never reaches LoadLibraryW), then the module and its exports:
//    pi_open, pi_close, pi_error, p2_prefix_run_borrowed_v1, p2_prefix_lease_guard_v1 are required, the v2 pair
//    (p2_prefix_run_borrowed_v2, p2_prefix_lease_guard_v2, C4) is optional and required only by api 2.
//    GLMNEXT-85 B1: p2_prefix_run_borrowed_img_v1 is optional and never required (absent: nullptr, no error).
//  * FastPrefillWorker: pi_open's thread is every run's thread (W144 brief sec.4: pi_open and run on the same thread).  The
//    DLL's pi::Context sets its runtime's current device on the thread that calls pi_open (bridge.cuh:31-33) and the
//    v1 run does not set it again (entry_borrowed.inc:31-58); its pi::error is thread_local (bridge.cuh:17).  call()
//    runs a job there and waits; while it waits it calls a tick every 2 ms (the STOP watcher copies the request's
//    stop flag into the lease cell), so no extra watcher thread is needed.
#pragma once

#include "strata/glm/fast_lend_plan.hpp"
#include "strata/glm/fast_prefill_types.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace strata::glm {

/// The OS calls fast_dll_open makes, injectable for the host test.
/// GLMNEXT-83 WP2: two optional members, used only to classify a failure (the error text stays R6's):
///   exists           asked only after file_sha256 failed: false = dll_missing (soft), true = dll_unreadable (hard).
///                    Unset: a failed hash is dll_unreadable (the safe side).
///   last_load_error  asked only after load failed: the OS error of that load (GetLastError on the loading thread).
///                    Unset: os_error 0.
struct FastDllLoader {
    std::function<bool(const std::string& path, std::string& sha256_hex, std::string& err)> file_sha256;
    std::function<void*(const std::string& path, std::string& err)> load;   // LoadLibraryW; nullptr + err on failure
    std::function<void*(void* module, const char* name)> symbol;            // GetProcAddress; nullptr when absent
    std::function<bool(const std::string& path)> exists;                    // optional (WP2)
    std::function<int()> last_load_error;                                   // optional (WP2)
};

/// Why fast_dll_open failed (GLMNEXT-83 WP2).  None = loaded.
enum class FastDllOpenCode { None, Loader, Api, ShaFormat, Missing, Unreadable, ShaMismatch, Load, ExportsV1, ExportsV2 };

/// The open-failure code token of sec.3.2.2 (FastOpenFailure::code).
inline const char* fast_dll_open_code_name(FastDllOpenCode c) {
    switch (c) {
    case FastDllOpenCode::None: return "none";
    case FastDllOpenCode::Loader: return "loader";
    case FastDllOpenCode::Api: return "api";
    case FastDllOpenCode::ShaFormat: return "sha_format";
    case FastDllOpenCode::Missing: return "dll_missing";
    case FastDllOpenCode::Unreadable: return "dll_unreadable";
    case FastDllOpenCode::ShaMismatch: return "sha_mismatch";
    case FastDllOpenCode::Load: return "dll_load";
    case FastDllOpenCode::ExportsV1: return "exports_v1";
    case FastDllOpenCode::ExportsV2: return "exports_v2";
    }
    return "loader";
}

/// The real loader (fast_prefill_dll.cpp): the file streamed through PrefixSha256, LoadLibraryW, GetProcAddress.  The
/// module is never unloaded (as glmnext's ctypes load): its static CUDA runtime's teardown is left to process exit.
FastDllLoader fast_dll_system_loader();

template <class Fn> Fn fast_dll_symbol(const FastDllLoader& L, void* module, const char* name) {
    return reinterpret_cast<Fn>(L.symbol(module, name));
}

/// GLMNEXT-83 WP2: the same open with the failure's code and OS error (the error text is R6's, byte for byte).  A sha256
/// mismatch, a failed hash and every check before them return without calling load().
inline bool fast_dll_open(const FastDllLoader& L, const std::string& path, const std::string& want_sha256, int api,
                          FastPrefillApi& out, std::string& err, FastDllOpenCode& code, int& os_error) {
    out = FastPrefillApi{};
    code = FastDllOpenCode::None;
    os_error = 0;
    auto fail = [&code](FastDllOpenCode c) { code = c; return false; };
    if (!L.file_sha256 || !L.load || !L.symbol) { err = "fast prefill dll: incomplete loader"; return fail(FastDllOpenCode::Loader); }
    if (api != 1 && api != 2) { err = "fast prefill dll: api must be 1 or 2"; return fail(FastDllOpenCode::Api); }
    if (!fast_is_sha256_hex(want_sha256)) { err = "fast prefill dll: the expected sha256 is not 64 hex"; return fail(FastDllOpenCode::ShaFormat); }
    std::string got, why;
    if (!L.file_sha256(path, got, why)) {
        err = "fast prefill dll: cannot hash " + path + ": " + why;
        bool present = true;                              // no exists(): unreadable (hard), never a silent skip
        if (L.exists) {
            try { present = L.exists(path); } catch (...) { present = true; }
        }
        return fail(present ? FastDllOpenCode::Unreadable : FastDllOpenCode::Missing);
    }
    if (fast_lower(got) != fast_lower(want_sha256)) {
        err = "fast prefill dll: sha256 of " + path + " is " + fast_lower(got) + ", expected " + fast_lower(want_sha256) +
              " (not loaded)";
        return fail(FastDllOpenCode::ShaMismatch);        // P3: never load(), in every mode
    }
    void* m = L.load(path, why);
    if (!m) {
        if (L.last_load_error) {
            try { os_error = L.last_load_error(); } catch (...) { os_error = 0; }
        }
        err = "fast prefill dll: cannot load " + path + ": " + why;
        return fail(FastDllOpenCode::Load);
    }
    FastPrefillApi a;
    a.module = m;
    a.pi_open = fast_dll_symbol<FastPiOpenFn>(L, m, kFastSymPiOpen);
    a.pi_close = fast_dll_symbol<FastPiCloseFn>(L, m, kFastSymPiClose);
    a.pi_error = fast_dll_symbol<FastPiErrorFn>(L, m, kFastSymPiError);
    a.run_borrowed_v1 = fast_dll_symbol<FastRunBorrowedFn>(L, m, kFastSymRunV1);
    a.lease_guard_v1 = fast_dll_symbol<FastLeaseGuardV1Fn>(L, m, kFastSymGuardV1);
    a.run_borrowed_v2 = fast_dll_symbol<FastRunBorrowedFn>(L, m, kFastSymRunV2);
    a.lease_guard_v2 = fast_dll_symbol<FastLeaseGuardV2Fn>(L, m, kFastSymGuardV2);
    a.run_borrowed_img_v1 = fast_dll_symbol<FastRunBorrowedImgFn>(L, m, kFastSymRunImgV1);   // GLMNEXT-85 B1: optional
    a.has_chunk_iq_fn = fast_dll_symbol<FastHasChunkIqFn>(L, m, kFastSymHasChunkIq);         // Phase 2A/2B: optional
    a.chunk_iq = a.has_v2() && a.has_chunk_iq_fn != nullptr && a.has_chunk_iq_fn() == 1;
    a.run_borrowed_v3 = fast_dll_symbol<FastRunBorrowedV3Fn>(L, m, kFastSymRunV3);           // R7.4 Phase 2C: optional
    a.run_borrowed_img_v2 = fast_dll_symbol<FastRunBorrowedImgV2Fn>(L, m, kFastSymRunImgV2); // R7.4 Phase 2C: optional
    a.has_kv_in_place_fn = fast_dll_symbol<FastHasKvInPlaceFn>(L, m, kFastSymHasKvInPlace);  // R7.4 Phase 2C: optional
    a.kv_in_place = a.has_v2() && a.run_borrowed_v3 != nullptr && a.run_borrowed_img_v2 != nullptr &&
                    a.has_kv_in_place_fn != nullptr && a.has_kv_in_place_fn() == 1;
    a.kv_in_place_caps_fn = fast_dll_symbol<FastKvInPlaceCapsFn>(L, m, kFastSymKvInPlaceCaps);  // optional
    a.has_kv_in_place_caps_export = (a.kv_in_place_caps_fn != nullptr);
    a.kv_in_place_caps = (a.kv_in_place && a.kv_in_place_caps_fn != nullptr) ? a.kv_in_place_caps_fn() : 0u;
    // prefix DLL v3.3 (optional, never required): resolved here, asked only after the required exports passed below
    a.get_abi_v33 = fast_dll_symbol<FastGetAbiV33Fn>(L, m, kFastSymGetAbiV33);
    a.bind_weights_v33 = fast_dll_symbol<FastBindWeightsV33Fn>(L, m, kFastSymBindWeightsV33);
    a.run_borrowed_v33 = fast_dll_symbol<FastRunBorrowedV33Fn>(L, m, kFastSymRunV33);
    if (!a.has_v1()) {
        std::string missing;
        auto need = [&missing](bool have, const char* name) { if (!have) missing += std::string(missing.empty() ? "" : ", ") + name; };
        need(a.pi_open != nullptr, kFastSymPiOpen);
        need(a.pi_close != nullptr, kFastSymPiClose);
        need(a.pi_error != nullptr, kFastSymPiError);
        need(a.run_borrowed_v1 != nullptr, kFastSymRunV1);
        need(a.lease_guard_v1 != nullptr, kFastSymGuardV1);
        err = "fast prefill dll: " + path + " lacks " + missing;
        return fail(FastDllOpenCode::ExportsV1);
    }
    if (api == 2 && !a.has_v2()) {
        err = "fast prefill dll: api 2 needs " + std::string(kFastSymRunV2) + " and " + kFastSymGuardV2 + " (DLL v2); " +
              path + " has " + (a.run_borrowed_v2 ? "only the run" : a.lease_guard_v2 ? "only the guard" : "neither");
        return fail(FastDllOpenCode::ExportsV2);
    }
    // the version word last, once every required export is there, and only with the v2 pair and the v3.3 run; a
    // version the engine does not accept leaves every v3.3 feature off (the entries above are used as before)
    a.abi_v33 = (a.has_v2() && a.get_abi_v33 && a.run_borrowed_v33) ? a.get_abi_v33() : 0u;
    a.v33_features = fast_abi_v33_features(a.abi_v33);
    out = a;
    return true;
}

/// The R6 signature (kept): no code, no OS error.
inline bool fast_dll_open(const FastDllLoader& L, const std::string& path, const std::string& want_sha256, int api,
                          FastPrefillApi& out, std::string& err) {
    FastDllOpenCode code = FastDllOpenCode::None;
    int os_error = 0;
    return fast_dll_open(L, path, want_sha256, api, out, err, code, os_error);
}

/// GLMNEXT-85 B1: "1" the _img_v1 entry and the v2 pair it builds on, "0" otherwise (absent is never an open error).
inline const char* fast_dll_img_v1_export(const FastPrefillApi& a) { return a.has_img_v1() ? "1" : "0"; }

/// Phase 2A/2B: "1" when p2_prefix_has_chunk_iq() == 1 with the v2 pair, "0" otherwise (absent is never an open error).
inline const char* fast_dll_chunk_iq_export(const FastPrefillApi& a) { return a.has_chunk_iq() ? "1" : "0"; }

/// R7.4 Phase 2C: "1" when p2_prefix_has_kv_in_place() == 1 with v2/v3/img_v2, "0" otherwise (absent is never an open error).
inline const char* fast_dll_kv_in_place_export(const FastPrefillApi& a) { return a.has_kv_in_place() ? "1" : "0"; }

/// Returns the probed kv_in_place capability bitmask when the optional caps export is present and kv_in_place is active, else 0.
inline uint32_t fast_dll_kv_in_place_caps(const FastPrefillApi& a) noexcept {
    return (a.has_kv_in_place() && a.has_kv_in_place_caps_export) ? a.kv_in_place_caps : 0u;
}

/// The open line's capability keys after dll_thread=1, written into out (the engine's char[kFastOpenKeysCap]):
/// " chunk_iq=.. kv_in_place=.." only when the DLL has either (an old DLL's line stays as it was), else "".  A fixed
/// buffer and snprintf, as the line was always formatted: no allocation on the open path.
inline constexpr size_t kFastOpenKeysCap = 64;
inline const char* fast_open_cap_keys(const FastPrefillApi& a, char* out, size_t cap) noexcept {
    if (!out || cap == 0) return "";
    out[0] = '\0';
    if (a.has_chunk_iq() || a.has_kv_in_place())
        (void) std::snprintf(out, cap, " chunk_iq=%s kv_in_place=%s", fast_dll_chunk_iq_export(a),
                             fast_dll_kv_in_place_export(a));
    return out;
}

/// The open line's tail after dll=<path>, written into out (char[kFastOpenKeysCap]): " kv_in_place_caps=0x.." when the
/// caps export is present and kv_in_place is usable, then " kv_in_place_quant=<mode>" when kv_in_place is active for a
/// quantized KV cache; "" otherwise.  The same fixed buffer and the same snprintf steps as before (no allocation).
inline const char* fast_open_tail_keys(const FastPrefillApi& a, bool kv_in_place_active, int kvq_mode, char* out,
                                       size_t cap) noexcept {
    if (!out || cap == 0) return "";
    out[0] = '\0';
    size_t len = 0;
    if (a.has_kv_in_place_caps_export && a.has_kv_in_place()) {
        const int n = std::snprintf(out + len, cap - len, " kv_in_place_caps=0x%x", a.kv_in_place_caps);
        if (n > 0 && size_t(n) < cap - len) len += size_t(n);
    }
    if (kv_in_place_active && kvq_mode != 0) (void) std::snprintf(out + len, cap - len, " kv_in_place_quant=%d", kvq_mode);
    return out;
}

/// The v3.3 line printed after the open line, only when the DLL has v3.3 or the v3.3 request is not 0 (otherwise
/// nothing is printed), written into out (char[kFastOpenV33LineCap]): the version word, the usable / requested /
/// effective feature bits, why WEIGHTS is off ("on" when it is on) and the IQ ring's slot count (0 when IQ_RING is off).
inline constexpr size_t kFastOpenV33LineCap = 256;
inline const char* fast_open_v33_line(const FastPrefillApi& a, uint32_t requested, uint32_t effective,
                                      const char* weights_off, int slots, char* out, size_t cap) noexcept {
    if (!out || cap == 0) return "";
    (void) std::snprintf(out, cap,
                         "INFO fast_prefill_v33 abi=0x%016llx usable=0x%x requested=0x%x flags=0x%x weights=%s slots=%d",
                         (unsigned long long) a.abi_v33, a.v33_usable(), requested, effective,
                         (!weights_off || !*weights_off) ? "on" : weights_off, slots);
    return out;
}

/// "1" both v2 exports, "0" none, "partial" one of them (reported, used only by api 2 which refuses it).
inline const char* fast_dll_v2_exports(const FastPrefillApi& a) {
    return a.has_v2() ? "1" : (a.run_borrowed_v2 || a.lease_guard_v2) ? "partial" : "0";
}

/// The guard's deadline in unix seconds (borrow.h compares std::time(nullptr) with it).
inline int64_t fast_unix_now() { return int64_t(std::time(nullptr)); }

/// One thread for every DLL call.  call() is serialized by the caller (the Engine's public calls are); the destructor
/// joins the thread and must not race a call().
class FastPrefillWorker {
public:
    FastPrefillWorker() : th_([this] { loop(); }) {}
    ~FastPrefillWorker() {
        {
            std::lock_guard<std::mutex> g(m_);
            quit_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    FastPrefillWorker(const FastPrefillWorker&) = delete;
    FastPrefillWorker& operator=(const FastPrefillWorker&) = delete;

    /// Runs job on the worker thread and returns once it finished.  Until then tick() runs on the calling thread every
    /// tick_ms (Windows timers may stretch that to the system tick); never after the job finished.  An exception from
    /// job is swallowed on the worker (jobs report through what they capture).
    void call(const std::function<void()>& job, const std::function<void()>& tick = {}, int tick_ms = 2) {
        std::unique_lock<std::mutex> g(m_);
        job_ = &job;
        state_ = 1;
        cv_.notify_all();
        for (;;) {
            if (tick) cv_.wait_for(g, std::chrono::milliseconds(tick_ms), [this] { return state_ == 2; });
            else cv_.wait(g, [this] { return state_ == 2; });
            if (state_ == 2) break;
            g.unlock();
            tick();
            g.lock();
        }
        state_ = 0;
        job_ = nullptr;
        ++calls_;
    }
    std::thread::id thread_id() const noexcept { return th_.get_id(); }
    uint64_t calls() const noexcept { return calls_; }

private:
    void loop() {
        std::unique_lock<std::mutex> g(m_);
        for (;;) {
            cv_.wait(g, [this] { return quit_ || state_ == 1; });
            if (state_ == 1) {
                const std::function<void()>* job = job_;
                g.unlock();
                try { (*job)(); } catch (...) {}
                g.lock();
                state_ = 2;
                cv_.notify_all();
                continue;
            }
            if (quit_) return;
        }
    }
    std::mutex m_;
    std::condition_variable cv_;
    const std::function<void()>* job_ = nullptr;
    int state_ = 0;                                       // 0 idle, 1 posted, 2 finished
    bool quit_ = false;
    uint64_t calls_ = 0;
    std::thread th_;                                      // last: it starts once the members above exist
};

}  // namespace strata::glm
