// GLMNEXT-26 W27-IMGPREFIX2: host test of --image-prefix-reuse (Sequence + image_signature.hpp).  No CUDA, no model.
// The fake engine folds every prompt position into a running state: a token id, or at an image position a digest of
// the image row it was given.  So a state reused for the wrong image (or the wrong prefix) changes every later token,
// and each scenario compares the ON run's tokens with a fresh full prefill of the same request (the OFF behaviour).
#include "serve_protocol.hpp"
#include <cstdio>
#include <iostream>
#include <map>

using namespace strata::glm::serve;
static int checks = 0;
void check(bool ok, const char* what) { ++checks; if (!ok) throw std::runtime_error(what); }
struct Stats { int expert_hits = 0, expert_v100 = 0, expert_loads = 0, expert_cpu = 0; };

constexpr size_t W = 4096;     // the real row width
constexpr int32_t IMG = 7;     // the placeholder id (<|image|>)
struct Fixture { std::vector<int32_t> positions; std::vector<float> rows; };
std::map<std::string, Fixture> files;   // vision_path -> rows (the GPI1 stand-in)

std::vector<float> image_rows(int count, int seed, int poke = -1) {
    std::vector<float> r(size_t(count) * W);
    uint32_t x = 2463534242u ^ uint32_t(seed * 7919);
    for (auto& v : r) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; v = float(x % 20001) / 1000.0f - 10.0f; }
    if (poke >= 0) { uint32_t bits; std::memcpy(&bits, &r[size_t(poke)], 4); bits ^= 1u; std::memcpy(&r[size_t(poke)], &bits, 4); }
    return r;
}
uint64_t row_digest(const float* row) {
    uint64_t h = 1469598103934665603ull;
    const auto* b = reinterpret_cast<const uint8_t*>(row);
    for (size_t i = 0; i < W * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

struct Fake {
    std::vector<int32_t> fed;
    uint64_t state = 0;
    bool vision = false;
    int resets = 0;
    int64_t position() const { return int64_t(fed.size()); }
    void reset() { fed.clear(); state = 0; vision = false; ++resets; }
    void mix(uint64_t v) { state = state * 1000003ull + v + 1; }
    void logits_out(std::vector<float>& logits) const { logits.assign(16, -10); logits[size_t(state % 16)] = 10; }
    bool forward(const int32_t* ids, int n, std::vector<float>& logits, Stats* st, std::string&) {
        for (int i = 0; i < n; ++i) { fed.push_back(ids[i]); mix(uint64_t(ids[i])); }
        logits_out(logits); st->expert_hits = n; return true;
    }
    // W28 F2: the serve's prompt callback as serve.cpp does it (begin == 0: all rows, prefill_images; begin > 0: the
    // rows from image_suffix, prefill_images_from) and the engine's validation and lookup as engine.cu does it
    // (positions inside [begin, begin + n); chunks of Tm; row at prompt_base + prompt_offset + t by lower_bound).
    // The lookup is a copy of embed_rows' formula, not the engine itself (the engine needs CUDA).
    int Tm = 5;
    bool fail_next = false, stop_next = false;
    bool prompt(const Request& r, size_t begin, std::vector<float>& logits, std::string& err, const std::atomic<bool>& stop) {
        if (fail_next) { fail_next = false; err = "injected prompt failure"; return false; }
        if (stop.load()) { err = "prompt canceled"; return false; }
        if (begin != fed.size()) { err = "fake: begin != position"; return false; }
        Fixture images;
        int base = 0;
        if (!r.vision_path.empty()) {
            auto it = files.find(r.vision_path);
            if (it == files.end()) { err = "fake: no image file"; return false; }
            if (begin == 0) images = it->second;
            else { images = image_suffix(it->second, begin, W); base = int(begin); }
            int64_t prev = int64_t(begin) - 1;
            for (int p : images.positions) {
                if (p <= prev || size_t(p) >= r.ids.size()) { err = "image positions must be sorted, unique and inside the suffix"; return false; }
                prev = p;
            }
            vision = true;
        }
        const int32_t* tokens = r.ids.data() + begin;
        const int n = int(r.ids.size() - begin);
        for (int off = 0; off < n; off += Tm)
            for (int t = 0; t < std::min(Tm, n - off); ++t) {
                const int key = base + off + t;               // prompt_base + prompt_offset + t
                auto itp = std::lower_bound(images.positions.begin(), images.positions.end(), key);
                fed.push_back(tokens[off + t]);
                if (itp != images.positions.end() && *itp == key)
                    mix(row_digest(images.rows.data() + size_t(itp - images.positions.begin()) * W) | 1ull << 63);
                else mix(uint64_t(tokens[off + t]));
            }
        logits_out(logits); return true;
    }
};
using Seq = Sequence<Fake, Stats>;

struct Rig {
    Fake f;
    std::vector<int32_t> saved_fed; uint64_t saved_state = 0; bool saved_vision = false, valid = false;
    int spans_calls = 0; bool spans_throw = false;
    std::atomic<bool> stop_flag{false};
    Seq q;
    Rig(bool on, bool snapshots = true) : q(f, 4096, 64, {}, {}, [this](const Request& r, size_t b, std::vector<float>& l, Stats&, std::string& e,
                                                                  const std::atomic<bool>&, const std::function<void(size_t, size_t)>& pp) {
        if (f.stop_next) { f.stop_next = false; stop_flag = true; e = "prompt canceled"; return false; }
        const bool ok = f.prompt(r, b, l, e, stop_flag); if (ok) pp(r.ids.size() - b, r.ids.size() - b); return ok; }) {
        q.short_max = 0;
        q.text_prompt_callback = true;
        if (snapshots) {
            q.prompt_snapshot_save = [this](std::string&) { saved_fed = f.fed; saved_state = f.state; saved_vision = f.vision; valid = true; return true; };
            q.prompt_snapshot_restore = [this](std::string& e) { if (!valid) { e = "none"; return false; } f.fed = saved_fed; f.state = saved_state; f.vision = saved_vision; return true; };
            q.prompt_snapshot_clear = [this] { valid = false; saved_fed.clear(); };
            q.prompt_snapshot_size = [] { return uint64_t(123); };
        }
        if (on) {
            q.image_prefix_reuse = true;
            q.image_spans_of = [this](const Request& r) {
                ++spans_calls;
                if (spans_throw) throw std::runtime_error("unreadable");
                const auto& fx = files.at(r.vision_path);
                return image_spans(fx.positions, fx.rows.data(), W);
            };
        }
    }
    Result run(const Request& r, std::vector<int32_t>* out = nullptr, bool prestop = false) {
        stop_flag = prestop;
        auto res = q.run(r, stop_flag, [](size_t, size_t) {}, [&](int32_t t) { if (out) out->push_back(t); });
        stop_flag = false;
        return res;
    }
};
// the full-prefill answer of `r` (a fresh OFF sequence)
std::vector<int32_t> reference(const Request& r) {
    Rig ref(false, false);
    std::vector<int32_t> out;
    ref.run(r, &out);
    return out;
}

// a request: ids, image file name ("" = text), image spans [(begin, count, seed, poke)]
struct Img { int begin, count, seed, poke = -1; };
Request make(const std::vector<int32_t>& ids, const std::string& name, const std::vector<Img>& imgs, int max_new = 4) {
    Request r; r.max_new = max_new; r.ids = ids;
    if (!imgs.empty()) {
        Fixture fx;
        for (const auto& im : imgs) {
            auto rows = image_rows(im.count, im.seed, im.poke);
            for (int i = 0; i < im.count; ++i) fx.positions.push_back(im.begin + i);
            fx.rows.insert(fx.rows.end(), rows.begin(), rows.end());
        }
        files[name] = fx; r.vision_path = name;
    }
    return r;
}
// ids helper: text tokens with IMG placeholders where the images are
std::vector<int32_t> ids_with(std::vector<int32_t> ids, const std::vector<Img>& imgs) {
    for (const auto& im : imgs) for (int i = 0; i < im.count; ++i) ids[size_t(im.begin + i)] = IMG;
    return ids;
}
std::vector<int32_t> seq_ids(int n, int salt) { std::vector<int32_t> v; for (int i = 0; i < n; ++i) v.push_back((i * 5 + salt) % 16 == IMG ? 3 : (i * 5 + salt) % 16); return v; }

void sha_vectors() {
    auto hexd = [](const std::string& s) { Sha256 h; h.update(s.data(), s.size()); auto d = h.finish(); return hex(d.data(), d.size()); };
    check(hexd("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
    check(hexd("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    check(hexd("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256 two blocks");
    std::string m(1000000, 'a');
    check(hexd(m) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "sha256 million a");
}
void span_rules() {
    const auto a = image_rows(3, 1), b = image_rows(3, 1, 5), c = image_rows(3, 2);
    auto sa = image_spans({10, 11, 12}, a.data(), W), sb = image_spans({10, 11, 12}, b.data(), W), sc = image_spans({10, 11, 12}, c.data(), W);
    check(sa.size() == 1 && sa[0].begin == 10 && sa[0].count == 3, "one span");
    check(sa[0] != sb[0], "1-bit change changes the digest");
    check(sa[0] != sc[0], "another image changes the digest");
    check(image_spans({10, 11, 12}, a.data(), W)[0] == sa[0], "digest is deterministic");
    auto shifted = image_spans({11, 12, 13}, a.data(), W);
    check(shifted[0] != sa[0], "same rows at another position: different span");
    std::vector<float> two(a); two.insert(two.end(), c.begin(), c.end());
    auto s2 = image_spans({10, 11, 12, 20, 21, 22}, two.data(), W);
    check(s2.size() == 2 && s2[1].begin == 20, "two spans");
    check(image_prefix_matches(sa, s2, 15), "cached image kept, new image after the boundary");
    check(!image_prefix_matches(sa, s2, 21), "a current image cut by the boundary refuses");
    check(!image_prefix_matches(s2, s2, 21), "a boundary inside an image refuses even when the spans agree");
    check(!image_prefix_matches(s2, sa, 30), "a cached image missing from the request refuses");
    check(!image_prefix_matches({}, sa, 15), "an extra image inside the prefix refuses");
    check(image_prefix_matches({}, {}, 15), "text and text");
    check(!image_prefix_matches(sa, sb, 15), "different rows refuse");
    check(!image_prefix_matches(sa, {}, 15), "image state, text request refuses");
    bool threw = false;
    try { image_spans({3, 2}, a.data(), W); } catch (const std::exception&) { threw = true; }
    check(threw, "unsorted positions rejected");
    check(image_set_id(sa).size() == 12 && image_set_id({}) == "none", "set id");
}

// One conversation: turn 1 with an image, turn 2 = turn 1 prompt (thinking dropped) + new text.
void scenarios() {
    const std::vector<Img> one{{4, 6, 11}};
    const auto p1 = ids_with(seq_ids(24, 1), one);
    auto turn1 = make(p1, "t1", one);
    // the appended text starts with a token other than turn 1's first answer token, so turn 2 can only use the
    // prompt-end snapshot (not the fed prefix): it models the client dropping the answer's thinking
    const auto first = reference(turn1);
    auto ext = p1;
    ext.push_back(first[0] == 1 ? 2 : 1);
    for (int i = 1; i < 9; ++i) ext.push_back((i * 3 + 2) % 16 == IMG ? 1 : (i * 3 + 2) % 16);

    // (a) same image: restored at P, tokens equal the full prefill
    {
        Rig rig(true);
        auto a = rig.run(turn1);
        check(a.prompt_snapshot_saved && a.image_spans == 1 && a.image_id != "none", "image prompt snapshot saved (ON)");
        auto t2 = make(ext, "t2", one);
        std::vector<int32_t> out;
        auto b = rig.run(t2, &out);
        check(b.prompt_reuse_reason == "restored" && b.reused == p1.size() && b.image_reused_spans == 1, "same image restores P");
        check(out == reference(t2), "same image: tokens equal full prefill");
        // (b) full prefix: next request extends everything fed so far
        auto full = rig.f.fed; full.push_back(5); full.push_back(9);
        auto t3 = make(full, "t3", one);
        std::vector<int32_t> o3;
        auto c = rig.run(t3, &o3);
        check(c.prompt_reuse_reason == "full_prefix" && c.reused == full.size() - 2, "same image continues the fed prefix");
        check(o3 == reference(t3), "full prefix: tokens equal full prefill");
    }
    // (c) one bit of one row differs, same ids: never reused, tokens equal the full prefill of the new image
    for (int poke : {0, 4095, 6 * 4096 - 1}) {
        Rig rig(true);
        rig.run(turn1);
        auto t2 = make(ext, "t2p", {{4, 6, 11, poke}});
        std::vector<int32_t> out;
        auto b = rig.run(t2, &out);
        check(b.reused == 0 && b.prompt_reuse_reason == "image_mismatch", "1-bit different image refuses");
        check(out == reference(t2), "1-bit different image: tokens equal full prefill");
    }
    // (d) another image of the same size
    {
        Rig rig(true); rig.run(turn1);
        auto t2 = make(ext, "t2o", {{4, 6, 12}});
        std::vector<int32_t> out;
        auto b = rig.run(t2, &out);
        check(b.reused == 0 && b.prompt_reuse_reason == "image_mismatch" && out == reference(t2), "same-size other image refuses");
    }
    // (e) two images, order swapped (same sizes)
    {
        const std::vector<Img> two{{2, 4, 21}, {10, 4, 22}}, swapped{{2, 4, 22}, {10, 4, 21}};
        const auto q1 = ids_with(seq_ids(20, 2), two);
        Rig rig(true); rig.run(make(q1, "e1", two));
        auto e2 = q1; e2.push_back(4); e2.push_back(6);
        auto t2 = make(e2, "e2", swapped);
        std::vector<int32_t> out;
        auto b = rig.run(t2, &out);
        check(b.reused == 0 && b.prompt_reuse_reason == "image_mismatch" && out == reference(t2), "swapped images refuse");
        // the same two images in the same order still reuse
        Rig ok(true); ok.run(make(q1, "e1b", two));
        auto t2b = make(e2, "e2b", two);
        std::vector<int32_t> o2;
        auto c = ok.run(t2b, &o2);
        check(c.reused == q1.size() && c.image_reused_spans == 2 && o2 == reference(t2b), "same two images reuse");
    }
    // (f) a new image in the suffix: reuse P, prefill the new image
    {
        Rig rig(true); rig.run(turn1);
        auto e = ext; for (int i = 0; i < 5; ++i) e.push_back(IMG); e.push_back(2);
        const std::vector<Img> more{{4, 6, 11}, {int(ext.size()), 5, 31}};
        auto t2 = make(e, "f2", more);
        std::vector<int32_t> out;
        auto b = rig.run(t2, &out);
        check(b.reused == p1.size() && b.image_spans == 2 && b.image_reused_spans == 1, "new image in the suffix keeps the prefix");
        check(out == reference(t2), "new image in the suffix: tokens equal full prefill");
    }
    // (g) fewer images: the same ids, but the request no longer carries the earlier image (placeholders as text)
    {
        const std::vector<Img> two{{2, 4, 21}, {10, 4, 22}};
        const auto q1 = ids_with(seq_ids(20, 2), two);
        Rig rig(true); rig.run(make(q1, "g1", two));
        auto e2 = q1; e2.push_back(4);
        auto t2 = make(e2, "g2", {{10, 4, 22}});
        std::vector<int32_t> out;
        auto b = rig.run(t2, &out);
        check(b.reused == 0 && out == reference(t2), "an image dropped from the request refuses");
        // and more images inside the old prefix (placeholders that were text before) refuse too
        Rig rig2(true); rig2.run(make(q1, "g3", {{10, 4, 22}}));
        auto t3 = make(e2, "g4", two);
        std::vector<int32_t> o3;
        auto c = rig2.run(t3, &o3);
        check(c.reused == 0 && o3 == reference(t3), "an image added inside the old prefix refuses");
    }
    // (h) middle turn: three turns, the image of turn 2 replaced in turn 3
    {
        Rig rig(true); rig.run(turn1);
        auto e = ext; for (int i = 0; i < 3; ++i) e.push_back(IMG); e.push_back(8);
        const std::vector<Img> t2imgs{{4, 6, 11}, {int(ext.size()), 3, 41}};
        auto t2 = make(e, "h2", t2imgs);
        auto b = rig.run(t2);
        check(b.reused == p1.size(), "turn 2 reuses turn 1");
        auto e3 = e; e3.push_back(9); e3.push_back(10);
        auto t3 = make(e3, "h3", {{4, 6, 11}, {int(ext.size()), 3, 42}});
        std::vector<int32_t> out;
        auto c = rig.run(t3, &out);
        check(c.reused == 0 && c.prompt_reuse_reason == "image_mismatch" && out == reference(t3), "replaced middle-turn image refuses");
    }
    // (i) text after an image state, with the same ids (placeholders as text): refuse
    {
        Rig rig(true); rig.run(turn1);
        Request text; text.max_new = 4; text.ids = ext;
        std::vector<int32_t> out;
        auto b = rig.run(text, &out);
        check(b.reused == 0 && out == reference(text), "text request never reuses an image state");
    }
    // (j) image request on a text state (first image in the suffix): refused (kind differs; see serve_protocol.hpp)
    {
        Rig rig(true);
        auto pt = seq_ids(16, 3);
        Request text; text.max_new = 3; text.ids = pt;
        rig.run(text);
        auto e = pt; for (int i = 0; i < 4; ++i) e.push_back(IMG); e.push_back(2);
        auto t2 = make(e, "j2", {{16, 4, 51}});
        std::vector<int32_t> out;
        auto b = rig.run(t2, &out);
        check(b.reused == 0 && out == reference(t2), "image on a text state refuses");
        // also when the image request extends everything fed (the fed-prefix path, not the snapshot)
        Rig rig2(true);
        rig2.run(text);
        auto f2 = rig2.f.fed; const int at = int(f2.size()); for (int i = 0; i < 4; ++i) f2.push_back(IMG); f2.push_back(2);
        auto t3 = make(f2, "j3", {{at, 4, 52}});
        std::vector<int32_t> o3;
        auto c = rig2.run(t3, &o3);
        check(c.reused == 0 && o3 == reference(t3), "image on a text fed prefix refuses");
    }
    // (k) rows that cannot be read: no reuse, no snapshot, and the state is poisoned for the next request
    {
        Rig rig(true); rig.run(turn1);
        rig.spans_throw = true;
        auto t2 = make(ext, "k2", one);
        bool threw = false;
        try { rig.run(t2); } catch (const std::exception&) { threw = true; }
        // the fake prompt step reads its own fixture, so the request itself succeeds; it must not reuse or save
        if (!threw) {
            check(!rig.valid, "unverified image request publishes no snapshot");
        }
        rig.spans_throw = false;
        auto t3 = make(ext, "k3", one);
        std::vector<int32_t> out;
        auto c = rig.run(t3, &out);
        check(c.prompt_reuse_reason != "full_prefix" && c.prompt_reuse_reason != "restored" && out == reference(t3),
              "nothing reuses an unverified state");
        // a text request extending the unverified image state's fed ids must not reuse it either
        Rig rig2(true); rig2.run(turn1);
        rig2.spans_throw = true;
        rig2.run(make(ext, "k4", one));
        rig2.spans_throw = false;
        Request text; text.max_new = 3; text.ids = rig2.f.fed; text.ids.push_back(2);
        std::vector<int32_t> o4;
        auto d = rig2.run(text, &o4);
        check(d.reused == 0 && o4 == reference(text), "text never reuses an unverified image state");
    }
    // (l) OFF: image requests keep the old behaviour (reason image, no reuse, no snapshot, spans never read)
    {
        Rig rig(false); rig.run(turn1);
        auto t2 = make(ext, "l2", one);
        std::vector<int32_t> out;
        auto b = rig.run(t2, &out);
        check(b.reused == 0 && b.prompt_reuse_reason == "image" && !rig.valid && rig.spans_calls == 0 && b.image_id == "none",
              "OFF: image requests unchanged");
        check(out == reference(t2), "OFF tokens");
    }
    // (m) text-only conversations: ON == OFF (reasons, reuse lengths, tokens), with and without snapshots
    for (bool snaps : {true, false}) {
        Rig on(true, snaps), off(false, snaps);
        std::vector<std::vector<int32_t>> turns;
        auto a = seq_ids(12, 4); turns.push_back(a);
        auto b = a; b.push_back(5); b.push_back(6); turns.push_back(b);           // restored (P prefix)
        auto c = b; c[3] = 2; turns.push_back(c);                                 // mismatch
        for (int k = 0; k < 3; ++k) {
            Request r; r.max_new = 3; r.ids = turns[size_t(k)];
            std::vector<int32_t> o1, o2;
            auto x = on.run(r, &o1); auto y = off.run(r, &o2);
            check(x.reused == y.reused && x.prompt_reuse_reason == y.prompt_reuse_reason && o1 == o2 &&
                  x.prompt_snapshot_saved == y.prompt_snapshot_saved, "text-only: ON equals OFF");
        }
        // full fed prefix
        Request r; r.max_new = 2; r.ids = on.f.fed; r.ids.push_back(1);
        Request r2 = r; r2.ids = off.f.fed; r2.ids.push_back(1);
        std::vector<int32_t> o1, o2;
        auto x = on.run(r, &o1); auto y = off.run(r2, &o2);
        check(x.reused == y.reused && x.prompt_reuse_reason == y.prompt_reuse_reason && o1 == o2, "text-only full prefix: ON equals OFF");
    }
    // (p) W28 F2: new images in the suffix go through image_suffix and the absolute lookup; the suffix holds two new
    // images, and a conversation with two images in the prefix gets a third in the suffix
    {
        Rig rig(true); rig.run(turn1);
        auto e = ext; const int a = int(e.size());
        for (int i = 0; i < 3; ++i) e.push_back(IMG);
        e.push_back(2); const int b = int(e.size());
        for (int i = 0; i < 7; ++i) e.push_back(IMG);
        e.push_back(4);
        auto t2 = make(e, "p2", {{4, 6, 11}, {a, 3, 61}, {b, 7, 62}});
        std::vector<int32_t> out;
        auto r2 = rig.run(t2, &out);
        check(r2.reused == p1.size() && r2.image_spans == 3 && r2.image_reused_spans == 1 && out == reference(t2),
              "two new images in the suffix: absolute rows, tokens equal full prefill");
        auto e3 = e; e3.push_back(3); const int c = int(e3.size());
        for (int i = 0; i < 2; ++i) e3.push_back(IMG);
        e3.push_back(5);
        auto t3 = make(e3, "p3", {{4, 6, 11}, {a, 3, 61}, {b, 7, 62}, {c, 2, 63}});
        std::vector<int32_t> o3;
        auto r3 = rig.run(t3, &o3);
        check(r3.reused == e.size() && r3.image_reused_spans == 3 && o3 == reference(t3), "third image after two reused ones");
        // the same suffix image with one bit changed in the next turn's prefix: refused
        auto t3b = make(e3, "p3b", {{4, 6, 11}, {a, 3, 61, 9}, {b, 7, 62}, {c, 2, 63}});
        std::vector<int32_t> o4;
        auto r4 = rig.run(t3b, &o4);
        check(r4.reused == 0 && o4 == reference(t3b), "a suffix image changed later is refused");
        // image_suffix itself: absolute positions kept, rows in order, nothing before begin
        Fixture all = files.at("p2");
        auto s = image_suffix(all, size_t(a), W);
        check(s.positions.size() == 10 && s.positions.front() == a && s.rows.size() == 10 * W &&
              std::equal(s.rows.begin(), s.rows.end(), all.rows.begin() + std::ptrdiff_t(6 * W)), "image_suffix slices absolute rows");
        check(image_suffix(all, size_t(e.size()), W).positions.empty(), "image_suffix after the last image is empty");
    }
    // (o) W28 F7: cancel before / during the prompt, a failing prompt callback, the same prompt again, vision restore
    {
        auto t2 = make(ext, "o2", one);
        const auto expect = reference(t2);
        // cancel before the prompt is read: the restored prefix stays, the unread image span is not trusted later
        Rig rig(true); rig.run(turn1);
        auto c1 = rig.run(t2, nullptr, true);
        check(c1.generated == 0, "pre-cancelled request generates nothing");
        std::vector<int32_t> out;
        rig.run(t2, &out);
        check(out == expect, "after a cancel before the prompt: tokens equal full prefill");
        // W28 (info): cancel before the prompt of a request with a NEW image in its suffix. fed keeps the restored
        // prefix P1 but the request's spans include the unread suffix image: that state must not serve a later
        // request by the fed path (cached span beyond fed's end), only the untouched P1 snapshot may be restored.
        {
            Rig rc(true); rc.run(turn1);
            auto e = ext; const int at = int(e.size());
            for (int i = 0; i < 4; ++i) e.push_back(IMG);
            e.push_back(6);
            auto ts = make(e, "o5", {{4, 6, 11}, {at, 4, 71}});
            const auto ref_ts = reference(ts);
            auto pc = rc.run(ts, nullptr, true);
            check(pc.generated == 0 && rc.f.position() == int64_t(p1.size()), "pre-cancel keeps only the restored prefix");
            auto longer = e; longer.push_back(2);
            auto tl = make(longer, "o6", {{4, 6, 11}, {at, 4, 71}});
            std::vector<int32_t> ol;
            auto rl = rc.run(tl, &ol);
            check(rl.reused <= p1.size() && ol == reference(tl), "after a pre-cancel with a suffix image: no reuse past P1, same tokens");
            std::vector<int32_t> os;
            rc.run(ts, &os);
            check(os == ref_ts, "the cancelled request itself, sent again: same tokens");
        }
        // cancel inside the prompt callback: reset, then a clean full prefill
        Rig rig2(true); rig2.run(turn1);
        rig2.f.stop_next = true;
        rig2.stop_flag = false;
        auto c2 = rig2.q.run(t2, rig2.stop_flag, [](size_t, size_t) {}, [](int32_t) {});
        check(c2.finish == "cancel" && !rig2.valid && rig2.f.position() == 0, "cancel inside the prompt resets");
        std::vector<int32_t> o2;
        auto n2 = rig2.run(t2, &o2);
        check(o2 == expect && n2.reused == 0, "after a cancel inside the prompt: full prefill, same tokens");
        // a failing prompt callback (an error, not a cancel): the request throws, the next one starts clean
        Rig rig3(true); rig3.run(turn1);
        rig3.f.fail_next = true;
        bool threw = false;
        try { rig3.run(t2); } catch (const std::exception&) { threw = true; }
        check(threw && !rig3.valid && rig3.f.position() == 0, "prompt failure resets the sequence and the snapshot");
        std::vector<int32_t> o3;
        auto n3 = rig3.run(t2, &o3);
        check(n3.reused == 0 && o3 == expect, "after a prompt failure: full prefill");
        // the same prompt again (regenerate): restored to the full length, no prefill, vision restored, same tokens
        Rig rig4(true); rig4.run(turn1);
        std::vector<int32_t> first4, again4;
        rig4.run(t2, &first4);
        rig4.f.vision = false;                                         // what the engine's reset_sequence(false) does
        auto g = rig4.run(t2, &again4);
        check(g.prompt_reuse_reason == "restored" && g.reused == t2.ids.size() && rig4.f.vision && again4 == first4 &&
              again4 == expect, "regenerate: full-length restore, vision restored, same tokens");
    }
    // (n) without prompt-end snapshots (--prompt-end-reuse 0) the fed prefix of an image state is still reusable
    {
        Rig rig(true, false);
        std::vector<int32_t> o1;
        rig.run(turn1, &o1);
        auto full = rig.f.fed; full.push_back(3);
        auto t2 = make(full, "n2", one);
        auto b = rig.run(t2);
        check(b.reused == full.size() - 1, "fed prefix reuse without snapshots");
        auto t3 = make(full, "n3", {{4, 6, 11, 17}});
        Rig rig2(true, false); rig2.run(turn1);
        auto c = rig2.run(t3);
        check(c.reused == 0, "fed prefix refuses a different image without snapshots");
    }
}

int main() {
    try {
        sha_vectors();
        span_rules();
        scenarios();
        std::printf("image prefix reuse host test: %d checks OK\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL after %d checks: %s\n", checks, e.what());
        return 1;
    }
}
