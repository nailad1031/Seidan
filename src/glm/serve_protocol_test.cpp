// Host only: no CUDA headers, libraries, contexts, model weights or arena.
#include "serve_protocol.hpp"
#include <cstdlib>
#include <iostream>
#include <filesystem>
#include <fstream>

using namespace strata::glm::serve;
void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
template<class F> void rejects(F f) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    check(threw, "expected rejection");
}
struct Stats { int expert_hits = 0, expert_v100 = 0, expert_loads = 0, expert_cpu = 0; };
struct Fake {
    std::vector<int32_t> fed;
    std::vector<int> batches;
    int calls = 0;                                          // GLM53FLASH-82: prompt_step invocations
    int resets = 0;
    bool fail = false;
    int64_t position() const { return int64_t(fed.size()); }
    void reset() { fed.clear(); ++resets; }
    bool forward(const int32_t* ids, int n, std::vector<float>& logits, Stats* st, std::string& err) {
        if (fail) { err = "injected failure"; return false; }
        fed.insert(fed.end(), ids, ids + n);
        batches.push_back(n);
        logits.assign(16, -10);
        logits[size_t((ids[n - 1] + 1) % 16)] = 10;
        st->expert_hits = 2 * n; st->expert_v100 = st->expert_loads = st->expert_cpu = n;
        return true;
    }
};
struct CounterStats : Stats { int drafted=0,accepted=0; };
struct CounterFake : Fake {
    int drafted=0,accepted=0;
    void reset() { Fake::reset();drafted=accepted=0; }
    bool forward(const int32_t* ids,int n,std::vector<float>& logits,CounterStats* st,std::string& err) {
        return Fake::forward(ids,n,logits,st,err);
    }
};
// A cumulative recurrence makes a missing rewind observable, unlike last-token-only logits.
struct RecurrentFake : Fake {
    uint64_t state=0;
    void reset() { Fake::reset();state=0; }
    bool forward(const int32_t* ids,int n,std::vector<float>& logits,Stats* st,std::string& err) {
        if(!Fake::forward(ids,n,logits,st,err))return false;
        for(int i=0;i<n;++i)state=state*17+uint64_t(ids[i]+1);
        logits.assign(16,-10);logits[size_t(state%16)]=10;return true;
    }
};
// GLMNEXT-52: --image-mtp. OFF: an image request never calls the MTP step (plain decode, as before) and its tokens
// equal a plain run's. ON: the image request decodes through the MTP step; text requests are unchanged either way.
void image_mtp_tests() {
    using Seq=Sequence<Fake,Stats>;
    const auto progress=[](size_t,size_t){};
    std::atomic<bool> stop{false};
    for(bool on:{false,true}) {
        Fake f;int mtp_calls=0;
        Seq::MtpStep step=[&](int32_t token,std::vector<int32_t>& em,std::vector<float>& logits,Stats& st,std::string& err,int){
            ++mtp_calls;
            if(!f.forward(&token,1,logits,&st,err))return false;   // a draft that always misses: one token a round
            em={int32_t((token+1)%16)};return true;
        };
        Seq::PromptStep prompt=[&](const Request& r,size_t b,std::vector<float>& l,Stats& st,std::string& err,
                                   const std::atomic<bool>&,const std::function<void(size_t,size_t)>&){
            return f.forward(r.ids.data()+b,int(r.ids.size()-b),l,&st,err);};
        Seq q(f,64,8,{},step,prompt);
        q.image_mtp=on;
        auto image=parse("GEN 6 1,2,3,4,5",16);image.vision_path="fixture";
        std::vector<int32_t> out;
        auto r=q.run(image,stop,progress,[&](int32_t t){out.push_back(t);});
        check(r.generated==6 && out.size()==6,"image request generates");
        check(on ? mtp_calls>0 : mtp_calls==0,on ? "image MTP ON uses the MTP step" : "image MTP OFF never calls the MTP step");
        // Same greedy fake: the token sequence is the same with and without the MTP step.
        const std::vector<int32_t> expect{6,7,8,9,10,11};
        check(out==expect,"image tokens equal plain decode");
        // A following text request (no image) behaves as before: reset (no prefix reuse after an image), MTP.
        const int before=mtp_calls;
        auto text=parse("GEN 3 1,2,3",16);
        auto t=q.run(text,stop,progress,[](int32_t){});
        check(t.reused==0 && t.generated==3 && mtp_calls>before,"text after image resets and keeps MTP");
        // Sampling (temperature > 0) on an image request: the speculative sampler only when ON.
        int sampling_calls=0;
        q.sampling_mtp=[&](int32_t token,std::vector<int32_t>& em,std::vector<float>& logits,Stats& st,std::string& err,int,
                           const Sampling&,uint64_t&){++sampling_calls;if(!f.forward(&token,1,logits,&st,err))return false;em={1};return true;};
        auto sampled=parse("GEN 4 temperature=0.7 top_k=1 seed=5 1,2,3,4,5",16);sampled.vision_path="fixture";
        q.run(sampled,stop,progress,[](int32_t){});
        check(on ? sampling_calls>0 : sampling_calls==0,"image sampling MTP follows the switch");
    }
}
void prompt_snapshot_tests() {
    using Seq=Sequence<RecurrentFake,Stats>;
    const auto progress=[](size_t,size_t){};
    for(bool grouped:{false,true}) {
        RecurrentFake f,ref;
        std::atomic<bool> stop{false};
        std::vector<int32_t> saved_fed;
        uint64_t saved_state=0;
        bool valid=false;int captures=0,restores=0,clears=0;
        Seq::PromptStep prompt=[&](const Request& r,size_t begin,std::vector<float>& l,Stats& st,std::string& err,
                                  const std::atomic<bool>&,const std::function<void(size_t,size_t)>& pp) {
            const bool ok=f.forward(r.ids.data()+begin,int(r.ids.size()-begin),l,&st,err);
            pp(r.ids.size()-begin,r.ids.size()-begin);return ok;
        };
        {
            Seq q(f,64,2,{}, {},prompt);
            q.short_max=0;
            q.text_prompt_callback=grouped;
            // Both reference and snapshot use the same [0,P) prefill partition.
            Seq::PromptStep refprompt=[&](const Request& r,size_t b,std::vector<float>& l,Stats& st,std::string& e,
                const std::atomic<bool>&,const std::function<void(size_t,size_t)>& pp){
                bool ok=ref.forward(r.ids.data()+b,int(r.ids.size()-b),l,&st,e);pp(r.ids.size()-b,r.ids.size()-b);return ok;};
            Seq reference(ref,64,2,{}, {},refprompt);reference.allow_prefill_only=true;reference.short_max=0;reference.text_prompt_callback=grouped;
            q.prompt_snapshot_save=[&](std::string&){if(valid)++clears;saved_fed=f.fed;saved_state=f.state;valid=true;++captures;return true;};
            q.prompt_snapshot_restore=[&](std::string&){check(valid,"restore live slot");f.fed=saved_fed;f.state=saved_state;++restores;return true;};
            q.prompt_snapshot_clear=[&]{if(valid)++clears;valid=false;saved_fed.clear();};
            q.prompt_snapshot_size=[] {return uint64_t(123);};
            auto initial=parse("GEN 5 seed=53 1,2,3,4,5",16);
            auto continuation=parse("GEN 4 seed=53 1,2,3,4,5,12,13",16);
            auto a=q.run(initial,stop,progress,[](int32_t){});
            check(a.prompt_snapshot_saved && valid && f.fed.size()>initial.ids.size(),"snapshot before generated thinking");
            auto warm=initial;warm.max_new=0;
            auto w=reference.run(warm,stop,progress,[](int32_t){throw std::runtime_error("prefill emitted");});
            check(w.generated==0 && ref.fed==initial.ids,"max_new zero prefill-only");
            std::vector<int32_t> actual,expected;
            auto& digest=logits_digest();digest.enabled=true;digest.reset();
            auto b=q.run(continuation,stop,progress,[&](int32_t t){actual.push_back(t);digest.token(t);});
            const auto hash=digest.hash,rows=digest.rows;digest.reset();
            auto r=reference.run(continuation,stop,progress,[&](int32_t t){expected.push_back(t);digest.token(t);});
            check(b.prompt_snapshot_used && b.reused==5 && restores==1 && b.prompt_snapshot_bytes==123,"dropped thinking restores P");
            check(r.reused==5 && !r.prompt_snapshot_used && actual==expected && digest.hash==hash && digest.rows==rows,
                  "snapshot matches prefill-only reference tokens and logits digest");
            digest.enabled=false;
            auto exact=continuation;exact.ids=f.fed;exact.ids.push_back(9);exact.max_new=1;
            auto c=q.run(exact,stop,progress,[](int32_t){});
            check(c.reused>5 && !c.prompt_snapshot_used && c.prompt_reuse_reason=="full_prefix","full fed reuse takes priority");
            auto mismatch=initial;mismatch.ids[1]=9;
            auto d=q.run(mismatch,stop,progress,[](int32_t){});
            check(d.reused==0 && d.prompt_reuse_reason=="prompt_mismatch","mismatch before P resets");
            auto shorter=initial;shorter.ids={1};
            check(q.run(shorter,stop,progress,[](int32_t){}).reused==0,"shorter than snapshot resets");
            // Cancel after generation retains a completed prompt snapshot.
            int cancel_tokens=0;
            q.run(initial,stop,progress,[&](int32_t){if(++cancel_tokens==3)stop.store(true);});stop=false;
            check(q.run(continuation,stop,progress,[](int32_t){}).prompt_snapshot_used,"decode cancel can restore completed prompt");
            // Partial chunk prefill never publishes a new snapshot. Existing partial-fed reuse still works.
            auto partial=initial;partial.ids={8,7,6,5,4};
            q.text_prompt_callback=false;
            auto cancelled=q.run(partial,stop,[&](size_t,size_t){stop=true;},[](int32_t){});
            check(cancelled.finish=="cancel" && !valid && !cancelled.prompt_snapshot_saved,"partial cancel invalidates snapshot");
            stop=false;
            check(!q.run(initial,stop,progress,[](int32_t){}).prompt_snapshot_used,"no stale snapshot after partial cancel");
            auto image=initial;image.vision_path="fixture";
            auto im=q.run(image,stop,progress,[](int32_t){});
            check(im.reused==0 && !valid && im.prompt_reuse_reason=="image","image releases snapshot");
            check(q.run(initial,stop,progress,[](int32_t){}).reused==0,"text after image resets");
            // Failure while restoring clears host ownership and the engine.
            q.prompt_snapshot_restore=[](std::string& err){err="injected restore failure";return false;};
            rejects([&]{q.run(continuation,stop,progress,[](int32_t){});});
            check(!valid && f.position()==0,"restore failure clears all state");
            q.run(initial,stop,progress,[](int32_t){});
            check(valid && captures>1,"recapture after reset");
        }
        check(!valid && clears==captures,"single snapshot freed on replace/reset/destruction");
        RecurrentFake off;Seq disabled(off,64,2,{});
        disabled.run(parse("GEN 5 seed=53 1,2,3,4,5",16),stop,progress,[](int32_t){});
        auto legacy=disabled.run(parse("GEN 1 seed=53 1,2,3,4,5,12,13",16),stop,progress,[](int32_t){});
        check(legacy.reused==0 && legacy.prompt_reuse_reason=="off" && !legacy.prompt_snapshot_saved,"OFF keeps legacy reset path");
        auto zero=parse("GEN 0 1,2,3",16,true);
        rejects([&]{disabled.run(zero,stop,progress,[](int32_t){});});
    }
    // Restoring native cumulative counters must also restore Sequence's observed watermark.
    {
        CounterFake f;std::atomic<bool> stop{false};std::vector<int32_t> saved;
        int drafted=0,accepted=0;
        auto mtp=[&](int32_t token,std::vector<int32_t>& em,std::vector<float>& logits,CounterStats& st,std::string& err,int max_emit){
            if(!f.forward(&token,1,logits,&st,err))return false;
            st.drafted=++f.drafted;st.accepted=f.accepted;em={(token+1)%16};(void)max_emit;return true;};
        Sequence<CounterFake,CounterStats> q(f,64,2,{},mtp);
        q.prompt_snapshot_save=[&](std::string&){saved=f.fed;drafted=f.drafted;accepted=f.accepted;return true;};
        q.prompt_snapshot_restore=[&](std::string&){f.fed=saved;f.drafted=drafted;f.accepted=accepted;return true;};
        q.prompt_snapshot_clear=[&]{saved.clear();};
        auto a=q.run(parse("GEN 5 1,2,3",16),stop,progress,[](int32_t){});
        auto b=q.run(parse("GEN 3 1,2,3,12",16),stop,progress,[](int32_t){});
        check(a.mtp_offered==4 && b.prompt_snapshot_used && b.mtp_offered==2,"MTP snapshot rewinds observer with native counters");
        auto next=parse("GEN 3 1,2,3,12",16);
        for(int turn=0;turn<3;++turn) {
            next.ids.push_back((next.ids.back()+2)%16);
            const auto chained=q.run(next,stop,progress,[](int32_t){});
            check(chained.prompt_snapshot_used && chained.prompt_snapshot_saved && chained.mtp_offered==2,
                  "T5 chained MTP snapshots keep native and observer watermarks paired");
        }
    }
    // Auto ON provenance follows the restored prompt, even when its new suffix takes G0.
    {
        Fake f;std::atomic<bool> stop{false};std::vector<int32_t> saved;
        Sequence<Fake,Stats>::PromptStep prompt=[&](const Request& r,size_t b,std::vector<float>& l,Stats& st,std::string& err,
            const std::atomic<bool>&,const std::function<void(size_t,size_t)>&){return f.forward(r.ids.data()+b,int(r.ids.size()-b),l,&st,err);};
        Sequence<Fake,Stats> q(f,64,2,{}, {},prompt);q.short_max=0;
        bool inherited=false;
        q.text_prompt_policy=[&](const Request& r,size_t reused,bool approximate){
            inherited=reused>0 && approximate;const bool on=r.ids.size()-reused>=5;return TextPromptRoute{on,on};};
        q.prompt_snapshot_save=[&](std::string&){saved=f.fed;return true;};
        q.prompt_snapshot_restore=[&](std::string&){f.fed=saved;return true;};
        q.prompt_snapshot_clear=[&]{saved.clear();};
        q.run(parse("GEN 4 1,2,3,4,5",16),stop,progress,[](int32_t){});
        auto b=q.run(parse("GEN 1 1,2,3,4,5,12",16),stop,progress,[](int32_t){});
        check(b.prompt_snapshot_used && inherited,"snapshot restores inherited ON provenance before policy");
    }
}
void prompt_snapshot_review_tests() {
    using Seq=Sequence<RecurrentFake,Stats>;
    RecurrentFake f,ref;std::atomic<bool> stop{false};
    Seq q(f,128,2,{}),reference(ref,128,2,{});reference.allow_prefill_only=true;
    std::vector<int32_t> saved;uint64_t saved_state=0;bool valid=false,save_fail=false,metadata_fail=false,restore_fail=false;
    int restores=0;const char* error="none";
    q.prompt_snapshot_save=[&](std::string& err){
        valid=false;
        if(metadata_fail)throw std::bad_alloc();
        if(save_fail){error="injected";err=error;return false;}
        saved=f.fed;saved_state=f.state;valid=true;error="none";return true;};
    q.prompt_snapshot_restore=[&](std::string& err){
        if(!valid){err="unavailable";return false;}
        if(restore_fail){error="host_alloc";err=error;return false;}
        f.fed=saved;f.state=saved_state;++restores;return true;};
    q.prompt_snapshot_clear=[&]{valid=false;};
    q.prompt_snapshot_size=[&]{return valid?uint64_t(123):0;};
    q.prompt_snapshot_error=[&]{return error;};q.prompt_snapshot_fatal=[] {return false;};
    const auto progress=[](size_t,size_t){};
    auto initial=parse("GEN 5 seed=53 1,2,3,4,5",16);
    std::vector<int32_t> first,again;
    q.run(initial,stop,progress,[&](int32_t t){first.push_back(t);});
    auto regenerate=initial;regenerate.max_new=1;
    const auto batches=f.batches.size();int prefill_calls=0;
    auto same=q.run(regenerate,stop,[&](size_t,size_t){++prefill_calls;},[&](int32_t t){again.push_back(t);});
    check(same.prompt_snapshot_used && same.reused==5 && same.prompt_snapshot_saved &&
          f.batches.size()==batches && prefill_calls==0 && again[0]==first[0],"T4 restore same prompt, todo=0, retained logits and resave");
    q.run(initial,stop,progress,[](int32_t){}); // leave generated thinking beyond the retained boundary again
    // Repeated rewind -> append -> save, with all four prompt boundary remainders.
    auto turn=initial;
    for(int length:{8,10,11,14}) {
        const auto boundary_token=int32_t(saved_state%16);
        turn.ids.push_back((boundary_token+1)%16);while(turn.ids.size()<size_t(length))turn.ids.push_back(9);
        std::vector<int32_t> actual,expected;
        auto result=q.run(turn,stop,progress,[&](int32_t t){actual.push_back(t);});
        auto warm=turn;warm.max_new=0;reference.run(warm,stop,progress,[](int32_t){});
        reference.run(turn,stop,progress,[&](int32_t t){expected.push_back(t);});
        check(result.prompt_snapshot_used && result.prompt_snapshot_saved && actual==expected,"T5 5-turn recurrence agrees with prefill-only reference");
    }
    check(restores==5,"T4 plus four chained restores");
    // Engine-only reset/knob invalidation: unavailable slot falls back before restore, without ERR.
    q.run(initial,stop,progress,[](int32_t){});
    valid=false;auto unavailable=q.run(initial,stop,progress,[](int32_t){});
    check(!unavailable.prompt_snapshot_used && unavailable.reused==0 && unavailable.prompt_snapshot_saved,"Low1 missing engine slot recomputes");
    // A missing slot discovered by restore itself also falls back safely (no fatal engine flag).
    q.prompt_snapshot_size={};valid=false;
    q.run(initial,stop,progress,[](int32_t){});valid=false;
    auto restore_unavailable=q.run(initial,stop,progress,[](int32_t){});
    check(restore_unavailable.reused==0,"Low1 restore unavailable is optional");
    check(restore_unavailable.prompt_reuse_reason=="restore_failed","review Low-1 unavailable restore reports restore_failed");
    save_fail=true;int emitted=0;
    auto fallback=q.run(turn,stop,progress,[&](int32_t){++emitted;});
    check(!fallback.prompt_snapshot_saved && fallback.prompt_snapshot_error=="injected" && emitted==5 && !valid,"T1 save failure continues generation");
    const auto resets=f.resets;
    auto exact=turn;exact.ids=f.fed;exact.ids.push_back(7);
    auto next=q.run(exact,stop,progress,[](int32_t){});
    check(next.reused>0 && f.resets==resets && next.generated==5,"T1 next request succeeds without expert-invalidating reset");
    save_fail=false;metadata_fail=true;
    check(q.run(turn,stop,progress,[](int32_t){}).prompt_snapshot_error=="host_alloc","Low2 host bad_alloc is optional");
    metadata_fail=false;
    q.run(initial,stop,progress,[](int32_t){});
    auto longer=initial;longer.ids.push_back((int32_t(saved_state%16)+1)%16);longer.ids.insert(longer.ids.end(),{9,9,9,9});
    auto cancelled=q.run(longer,stop,[&](size_t,size_t){stop=true;},[](int32_t){});
    check(cancelled.finish=="cancel" && valid && !cancelled.prompt_snapshot_saved,"Low4 partial continuation retains old boundary");
    stop=false;
    check(q.run(initial,stop,progress,[](int32_t){}).prompt_snapshot_used,"Low4 resend restores old boundary after chunk cancel");
    // Review Low-1: a matched boundary whose restore fails (non-fatal) recomputes and reports restore_failed, not off/no_snapshot.
    q.run(initial,stop,progress,[](int32_t){});
    restore_fail=true;std::vector<int32_t> recomputed;const auto resets_before=f.resets;
    auto failed=q.run(initial,stop,progress,[&](int32_t t){recomputed.push_back(t);});
    restore_fail=false;
    check(!failed.prompt_snapshot_used && failed.reused==0 && f.resets>resets_before,"review Low-1 restore failure falls back to full prefill");
    check(failed.prompt_reuse_reason=="restore_failed" && failed.prompt_snapshot_error=="host_alloc","review Low-1 restore failure reason is restore_failed");
    check(recomputed==first && failed.prompt_snapshot_saved,"review Low-1 fallback output matches first run and resaves");
    check(q.run(initial,stop,progress,[](int32_t){}).prompt_reuse_reason=="restored","review Low-1 next request restores again");
}

// GLMNEXT-26 W229 (W215 Part B): the CPU counters behind serve's opt-in INFO decode_summary
struct MissFake : Fake {
    uint64_t misses = 0;
    uint64_t mtp_cache_misses() const { return misses; }
};
void decode_summary_tests() {
    const auto progress=[](size_t,size_t){};
    std::atomic<bool> stop{false};
    {   // MTP rounds emitting 1, 2, 3, 1, 2, (3 cut to 2 by the budget) tokens
        MissFake f;int round=0;
        Sequence<MissFake,Stats>::MtpStep step=[&](int32_t token,std::vector<int32_t>& em,std::vector<float>& logits,
                                                   Stats& st,std::string& err,int max_emit){
            if(!f.forward(&token,1,logits,&st,err))return false;
            const int k=std::min(1+round%3,max_emit);++round;
            f.misses+=2;
            em.clear();
            for(int i=0;i<k;++i)em.push_back(int32_t((token+1+i)%16));
            for(int i=0;i+1<k;++i)f.fed.push_back(em[size_t(i)]);   // the engine feeds the kept drafts too
            return true;
        };
        Sequence<MissFake,Stats> q(f,64,8,{},step);
        f.misses=5;                                       // before the request: not this decode's
        const auto r=q.run(parse("GEN 12 1,2,3",16),stop,progress,[](int32_t){});
        check(r.generated==12 && r.decode_passes==6,"W229 MTP: 12 tokens in 6 rounds");
        check(r.mtp_acc_t1==2 && r.mtp_acc_t2==3 && r.mtp_acc_t3==1,"W229 MTP: rounds by emitted tokens");
        check(r.mtp_acc_t1+r.mtp_acc_t2+r.mtp_acc_t3==r.decode_passes,"W229 MTP: every round counted once");
        check(r.prompt_x_hits==6 && r.prompt_x_v100==3 && r.prompt_x_loads==3 && r.prompt_x_cpu==3,"W229 prefill snapshot");
        check(r.x_hits-r.prompt_x_hits==12 && r.x_v100-r.prompt_x_v100==6 &&
              (r.x_loads-r.prompt_x_loads)+(r.x_cpu-r.prompt_x_cpu)==12,"W229 decode-only expert counts");
        check(r.nextn_miss==12,"W229 decode-only NextN misses");
        check(r.kv_len==f.position() && r.kv_len==14,"W229 kv_len at the end");
    }
    {   // plain decode, an engine without mtp_cache_misses(): no MTP counts, nextn_miss 0
        Fake f;
        Sequence<Fake,Stats> q(f,64,8,{});
        const auto r=q.run(parse("GEN 4 1,2,3",16),stop,progress,[](int32_t){});
        check(r.generated==4 && r.decode_passes==3,"W229 plain: 4 tokens, 3 passes");
        check(r.mtp_acc_t1==0 && r.mtp_acc_t2==0 && r.mtp_acc_t3==0 && r.nextn_miss==0,"W229 plain: no MTP / NextN counts");
        check(r.x_hits-r.prompt_x_hits==6 && r.kv_len==6 && r.kv_len==f.position(),"W229 plain: decode counts, kv_len");
    }
    {   // a cancel during the fast prefill hook: kv_len before the reset, no decode counts
        MissFake f;
        Sequence<MissFake,Stats> q(f,4096,16,{});
        q.short_max=0;
        q.fast_prompt_decide=[](const Request&,size_t){return 1;};
        q.fast_prompt=[&](const Request& req,std::vector<float>& lg,Stats& st,std::string& err,const std::atomic<bool>&,
                          const std::function<void(size_t,size_t)>&){
            f.forward(req.ids.data(),int(req.ids.size()),lg,&st,err);   // a state written before the cancel
            f.misses+=7;
            return 2;
        };
        const auto r=q.run(parse("GEN 5 1,2,3,4,5,6,7,8",16),stop,progress,[](int32_t){});
        check(r.finish=="cancel" && r.generated==0 && f.position()==0,"W229 prefill cancel: reset, no tokens");
        check(r.kv_len==8,"W229 prefill cancel: kv_len before the reset");
        check(r.x_hits==r.prompt_x_hits && r.decode_passes==0 && r.nextn_miss==0,"W229 prefill cancel: no decode counts");
    }
    {   // the accessor fallback itself
        const MissFake m{};const Fake p{};
        check(read_mtp_cache_misses(m,0)==0 && read_mtp_cache_misses(p,0)==0,"W229 read_mtp_cache_misses");
    }
}

// GLMNEXT-26 W234 Part 3a (W233 M3): serve calls Engine::reset_heat_new_prompt() once, after a new prompt (nothing
// reused before R2, not a failed restore of a matched snapshot) was read in full; never on a continuation, a restored
// snapshot, an R2 fast restart, a failed restore or a cancelled prefill.
struct HeatFake : Fake {
    int heat_resets = 0;
    std::vector<int64_t> at;                              // engine position at each call
    bool reset_heat_new_prompt() { ++heat_resets; at.push_back(position()); return true; }
};
void heat_reset_tests() {
    const auto progress=[](size_t,size_t){};
    std::atomic<bool> stop{false};
    int paths=0;
    {   // path 1: a new prompt in chunks of 2 -> one call at the full position; a continuation -> none; a new one -> one
        HeatFake f;Sequence<HeatFake,Stats> q(f,64,2,{});
        const auto a=q.run(parse("GEN 2 1,2,3,4,5,6,7",16),stop,progress,[](int32_t){});
        check(a.reused==0 && a.aged_heat_reset && f.heat_resets==1 && f.at[0]==7,"W234 3a new prompt: one call after the read");
        check(f.batches.size()>=4,"W234 3a new prompt: several prompt chunks, still one call");
        auto c=parse("GEN 2 1",16);c.ids=f.fed;c.ids.push_back(9);c.ids.push_back(10);
        const auto b=q.run(c,stop,progress,[](int32_t){});
        check(b.reused>0 && !b.aged_heat_reset && f.heat_resets==1,"W234 3a continuation (full_prefix): no call");
        const auto d=q.run(parse("GEN 1 5,4,3",16),stop,progress,[](int32_t){});
        check(d.reused==0 && d.aged_heat_reset && f.heat_resets==2 && f.at[1]==3,"W234 3a another new prompt: one call");
        ++paths;
    }
    {   // path 2: prompt_snapshot_used (restored) -> no call
        HeatFake f;std::vector<int32_t> saved;
        Sequence<HeatFake,Stats> q(f,64,2,{});
        q.prompt_snapshot_save=[&](std::string&){saved=f.fed;return true;};
        q.prompt_snapshot_restore=[&](std::string&){f.fed=saved;return true;};
        q.prompt_snapshot_clear=[&]{saved.clear();};
        const auto a=q.run(parse("GEN 5 1,2,3",16),stop,progress,[](int32_t){});
        check(a.aged_heat_reset && f.heat_resets==1,"W234 3a snapshot: the first prompt resets");
        const auto b=q.run(parse("GEN 3 1,2,3,12",16),stop,progress,[](int32_t){});
        check(b.prompt_snapshot_used && b.prompt_reuse_reason=="restored" && !b.aged_heat_reset && f.heat_resets==1,
              "W234 3a prompt_snapshot_used: no call");
        ++paths;
    }
    {   // path 3: R2 fast restart of a continuation -> no call (the first, really new prompt through the fast path: one)
        HeatFake f;int fast_calls=0;size_t decided_reused=0;
        Sequence<HeatFake,Stats> q(f,4096,16,{});
        q.short_max=0;
        q.fast_prompt_decide=[&](const Request&,size_t reused){decided_reused=reused;return 2;};
        q.fast_prompt=[&](const Request& req,std::vector<float>& lg,Stats& st,std::string& err,const std::atomic<bool>&,
                          const std::function<void(size_t,size_t)>&){
            ++fast_calls;
            return f.forward(req.ids.data(),int(req.ids.size()),lg,&st,err) ? 0 : 1;
        };
        const auto a=q.run(parse("GEN 2 1,2,3,4,5,6,7,8",16),stop,progress,[](int32_t){});
        check(fast_calls==1 && a.reused==0 && a.aged_heat_reset && f.heat_resets==1 && f.at[0]==8,
              "W234 3a new prompt through the fast path: one call");
        auto c=parse("GEN 2 1",16);c.ids=f.fed;for(int32_t t:{9,10,11})c.ids.push_back(t);
        const int resets_before=f.resets;
        const auto b=q.run(c,stop,progress,[](int32_t){});
        check(fast_calls==2 && decided_reused==c.ids.size()-3 && b.reused==0 && f.resets>resets_before && f.fed.size()>=c.ids.size(),
              "W234 3a R2: the continuation was read again from 0");
        check(!b.aged_heat_reset && f.heat_resets==1,"W234 3a R2 fast_restart: no call");
        ++paths;
    }
    {   // path 3b: R2 with the snapshot reason recorded (snapshots installed)
        HeatFake f;std::vector<int32_t> saved;
        Sequence<HeatFake,Stats> q(f,4096,16,{});
        q.short_max=0;
        q.prompt_snapshot_save=[&](std::string&){saved=f.fed;return true;};
        q.prompt_snapshot_restore=[&](std::string&){f.fed=saved;return true;};
        q.prompt_snapshot_clear=[&]{saved.clear();};
        q.fast_prompt_decide=[](const Request&,size_t){return 2;};
        q.fast_prompt=[&](const Request& req,std::vector<float>& lg,Stats& st,std::string& err,const std::atomic<bool>&,
                          const std::function<void(size_t,size_t)>&){
            return f.forward(req.ids.data(),int(req.ids.size()),lg,&st,err) ? 0 : 1;
        };
        q.run(parse("GEN 2 1,2,3,4,5,6,7,8",16),stop,progress,[](int32_t){});
        check(f.heat_resets==1,"W234 3a R2 (snapshots): the first prompt resets");
        const auto b=q.run(parse("GEN 2 1,2,3,4,5,6,7,8,12,13",16),stop,progress,[](int32_t){});
        check(b.prompt_reuse_reason=="fast_restart" && !b.prompt_snapshot_used && b.reused==0,"W234 3a R2 reason fast_restart");
        check(!b.aged_heat_reset && f.heat_resets==1,"W234 3a R2 (snapshots): no call");
    }
    {   // path 4: restore_failed (a matched snapshot whose optional restore fails -> full prefill) -> no call
        HeatFake f;std::vector<int32_t> saved;bool fail=false;
        Sequence<HeatFake,Stats> q(f,64,2,{});
        q.prompt_snapshot_save=[&](std::string&){saved=f.fed;return true;};
        q.prompt_snapshot_restore=[&](std::string& err){if(fail){err="injected";return false;}f.fed=saved;return true;};
        q.prompt_snapshot_clear=[&]{saved.clear();};
        q.prompt_snapshot_fatal=[]{return false;};
        q.run(parse("GEN 5 1,2,3",16),stop,progress,[](int32_t){});
        check(f.heat_resets==1,"W234 3a restore_failed: the first prompt resets");
        fail=true;
        const auto b=q.run(parse("GEN 3 1,2,3,12",16),stop,progress,[](int32_t){});
        check(b.prompt_reuse_reason=="restore_failed" && b.reused==0 && f.position()>=4,"W234 3a restore_failed: full prefill");
        check(!b.aged_heat_reset && f.heat_resets==1,"W234 3a restore_failed: no call");
        ++paths;
    }
    {   // path 5: prefill cancel (chunk loop, fast hook, prompt step) -> no call; the prompt step's success -> one call
        HeatFake f;
        Sequence<HeatFake,Stats> q(f,64,2,{});
        const auto a=q.run(parse("GEN 3 1,2,3,4,5,6,7",16),stop,[&](size_t,size_t){stop=true;},[](int32_t){});
        stop=false;
        check(a.finish=="cancel" && !a.aged_heat_reset && f.heat_resets==0,"W234 3a chunk prefill cancel: no call");
        Sequence<HeatFake,Stats> fq(f,4096,16,{});
        fq.short_max=0;
        fq.fast_prompt_decide=[](const Request&,size_t){return 1;};
        fq.fast_prompt=[&](const Request& req,std::vector<float>& lg,Stats& st,std::string& err,const std::atomic<bool>&,
                           const std::function<void(size_t,size_t)>&){
            f.forward(req.ids.data(),int(req.ids.size()),lg,&st,err);
            return 2;
        };
        const auto b=fq.run(parse("GEN 3 3,4,5,6,7,8",16),stop,progress,[](int32_t){});
        check(b.finish=="cancel" && !b.aged_heat_reset && f.heat_resets==0,"W234 3a fast prefill cancel: no call");
        bool cancel_step=true;
        Sequence<HeatFake,Stats>::PromptStep step=[&](const Request& r,size_t from,std::vector<float>& l,Stats& st,
                                                       std::string& err,const std::atomic<bool>& stp,
                                                       const std::function<void(size_t,size_t)>&){
            if(cancel_step){const_cast<std::atomic<bool>&>(stp).store(true);return false;}
            return f.forward(r.ids.data()+from,int(r.ids.size()-from),l,&st,err);
        };
        Sequence<HeatFake,Stats> pq(f,64,32,{},{},step);
        pq.text_prompt_callback=true;pq.short_max=0;
        const auto c=pq.run(parse("GEN 3 2,3,4,5,6",16),stop,progress,[](int32_t){});
        stop=false;
        check(c.finish=="cancel" && !c.aged_heat_reset && f.heat_resets==0,"W234 3a prompt step cancel: no call");
        cancel_step=false;
        const auto d=pq.run(parse("GEN 1 2,3,4,5,6",16),stop,progress,[](int32_t){});
        check(d.aged_heat_reset && f.heat_resets==1 && f.at[0]==5,"W234 3a prompt step success: one call");
        ++paths;
    }
    {   // an engine without the method (SFINAE): nothing called, aged_heat_reset false
        Fake f;Sequence<Fake,Stats> q(f,64,2,{});
        check(!q.run(parse("GEN 1 1,2,3",16),stop,progress,[](int32_t){}).aged_heat_reset,"W234 3a SFINAE fallback");
        check(!call_reset_heat_new_prompt(f,0),"W234 3a call_reset_heat_new_prompt fallback");
    }
    check(paths==5,"W234 3a five paths");
    std::cout << "W234 Part 3a heat reset: 5 paths (new prompt 1 call / snapshot used 0 / R2 fast_restart 0 / "
                 "restore_failed 0 / prefill cancel 0) + R2 reason + prompt step + SFINAE: PASS\n";
}

int main() {
    try {
        heat_reset_tests();
        decode_summary_tests();
        prompt_snapshot_tests();
        prompt_snapshot_review_tests();
        image_mtp_tests();
        auto req = parse("GEN 3 cvec=garbage pcie_frac=0.5 temperature=0 top_k=2 penalty_last_n=8 seed=53 1,2,3", 16);
        check(req.max_new == 3 && req.ids.size() == 3 && req.sampling.seed == 53, "request parsing");
        rejects([&]{parse("GEN 0 1",16);});
        check(parse("GEN 0 1",16,true).max_new==0,"ON-only prefill-only request");
        for (auto text : {"", "GEN -1 1", "GEN 1 1,", "GEN 1 1,,2", "GEN 1 -1", "GEN 1 16", "GEN 1 1 junk",
                          "GEN 1 temperature=nan 1", "GEN 1 top_p=0 1", "GEN 1 seed=-1 1", "GEN 1 penalty_repeat=0 1"})
            rejects([&] { parse(text, 16); });
        // Cumulative native MTP totals become request-local deltas across reuse and resets.
        {
            CounterFake f;std::atomic<bool> stopped{false};std::vector<int32_t> emitted;bool callback_fail=false;
            auto mtp=[&](int32_t token,std::vector<int32_t>& em,std::vector<float>& logits,CounterStats& st,std::string& err,int max_emit) {
                if(max_emit<2){
                    if(!f.forward(&token,1,logits,&st,err))return false;
                    st.drafted=f.drafted;st.accepted=f.accepted;
                    em={(token+1)%16};return true;
                }
                int32_t ids[2]={token,(token+1)%16};
                if(!f.forward(ids,2,logits,&st,err))return false;
                st.drafted=++f.drafted;st.accepted=++f.accepted;
                if(callback_fail){err="injected MTP callback failure after work";return false;}
                em={ids[1],(ids[1]+1)%16};return true;
            };
            Sequence<CounterFake,CounterStats> q(f,64,2,{15},mtp);
            auto initial=parse("GEN 5 temperature=0 seed=1 1",16);
            auto pp=[](size_t,size_t){};auto emit=[&](int32_t token){emitted.push_back(token);};
            auto a=q.run(initial,stopped,pp,emit);
            check(a.mtp_offered==2 && a.mtp_accepted==2,"request MTP cumulative delta");
            auto continuation=initial;continuation.max_new=3;
            continuation.ids.insert(continuation.ids.end(),emitted.begin(),emitted.end());emitted.clear();
            auto b=q.run(continuation,stopped,pp,emit);
            check(b.reused>0 && b.mtp_offered==1 && b.mtp_accepted==1,"MTP reuse excludes prior request");
            emitted.clear();auto c=q.run(initial,stopped,pp,emit);
            check(c.reused==0 && c.mtp_offered==2 && c.mtp_accepted==2,"MTP reset watermark");
            f.fail=true;rejects([&]{q.run(continuation,stopped,pp,emit);});f.fail=false;
            auto recovered=q.run(initial,stopped,pp,emit);
            check(recovered.mtp_offered==2 && recovered.mtp_accepted==2,"MTP failure recovery watermark");
            // Work performed by a failing MTP callback must not leak into the next request.
            callback_fail=true;rejects([&]{q.run(initial,stopped,pp,emit);});callback_fail=false;
            auto callback_recovered=q.run(initial,stopped,pp,emit);
            check(callback_recovered.mtp_offered==2 && callback_recovered.mtp_accepted==2,"MTP callback failure clears watermark");
            // Cancellation after one successful callback keeps its observed cumulative watermark.
            emitted.clear();
            auto cancelled=q.run(initial,stopped,pp,[&](int32_t token){emitted.push_back(token);if(emitted.size()==2)stopped.store(true);});
            check(cancelled.finish=="cancel" && cancelled.mtp_offered==1 && cancelled.mtp_accepted==1,"MTP cancellation counts completed work");
            stopped.store(false);auto after_cancel=initial;after_cancel.max_new=3;
            after_cancel.ids.insert(after_cancel.ids.end(),emitted.begin(),emitted.end());emitted.clear();
            auto resumed=q.run(after_cancel,stopped,pp,emit);
            check(resumed.reused>0 && resumed.mtp_offered==1 && resumed.mtp_accepted==1,"MTP cancellation reuse excludes completed request");
            Result result;MtpCounters seen;CounterStats counts;counts.drafted=2;counts.accepted=1;
            observe_mtp_counts(result,seen,counts,0);counts.drafted=3;counts.accepted=2;
            observe_mtp_counts(result,seen,counts,0);
            check(result.mtp_offered==3 && result.mtp_accepted==2,"MTP observer no double count");
            counts.drafted=2;rejects([&]{observe_mtp_counts(result,seen,counts,0);});
            Stats absent;Result unknown;MtpCounters none;observe_mtp_counts(unknown,none,absent,0);
            check(unknown.mtp_offered==0 && unknown.mtp_accepted==0,"generic Stats remains compatible");
        }
        Fake fake;
        Sequence<Fake, Stats> seq(fake, 16, 2, {15});
        std::atomic<bool> stop{false};
        std::vector<int32_t> output;
        std::vector<size_t> progress;
        auto pp = [&](size_t read, size_t total) { check(total == req.ids.size(), "PP total"); progress.push_back(read); };
        auto emit = [&](int32_t t) { output.push_back(t); };
        auto r = seq.run(req, stop, pp, emit);
        check(progress == std::vector<size_t>({2, 3}) && output == std::vector<int32_t>({4, 5, 6}), "chunk / decode");
        check(fake.fed == std::vector<int32_t>({1, 2, 3, 4, 5}), "last sampled token must remain unfed");
        check(r.hits == 15 && r.lookups == 25 && r.finish == "length", "stats include all forwards");
        check(r.x_hits == 10 && r.x_v100 == 5 && r.x_loads == 5 && r.x_cpu == 5 && r.x_hits + r.x_v100 == r.hits &&
              r.x_hits + r.x_v100 + r.x_loads + r.x_cpu == r.lookups, "GLMNEXT-26 W7: expert split sums to hits / lookups");
        // Include the previous unfed token in the extended prompt: only it and its suffix are read.
        req = parse("GEN 1 1,2,3,4,5,6,7", 16); output.clear(); progress.clear();
        r = seq.run(req, stop, pp, emit);
        check(r.reused == 5 && progress == std::vector<size_t>({7}) && output[0] == 8, "extension reuse");
        const auto before = fake.batches.size();
        r = seq.run(req, stop, pp, emit);
        check(r.reused == 7 && fake.batches.size() == before, "exact prompt uses saved logits");
        // A shorter common prefix cannot truncate KDA state.
        req = parse("GEN 1 1,2", 16); progress.clear();
        r = seq.run(req, stop, pp, emit);
        check(r.reused == 0 && fake.fed == req.ids, "shorter prefix resets");
        req = parse("GEN 1 1,9", 16);
        r = seq.run(req, stop, pp, emit);
        check(r.reused == 0, "divergence resets");
        req = parse("GEN 8 14", 16); output.clear();
        r = seq.run(req, stop, pp, emit);
        check(r.generated == 1 && r.finish == "stop" && output[0] == 15 && fake.fed == req.ids, "EOG unfed");
        req = parse("GEN 8 1,2,3,4,5", 16);
        r = seq.run(req, stop, [&](size_t, size_t) { stop.store(true); }, emit);
        check(r.finish == "cancel" && r.generated == 0 && fake.fed.size() == 2, "STOP during prompt");
        stop.store(false);
        req.max_new = 1;
        r = seq.run(req, stop, pp, emit);
        check(r.reused == 2 && fake.fed == req.ids, "partial prompt resumes safely");
        req.max_new = 8;
        r = seq.run(req, stop, pp, [&](int32_t) { stop.store(true); });
        check(r.finish == "cancel" && r.generated == 1 && fake.fed == req.ids, "STOP after T");
        stop.store(false);
        fake.fail = true;
        req.ids = {0};
        rejects([&] { seq.run(req, stop, pp, emit); });
        check(fake.position() == 0, "failed forward invalidates state");
        fake.fail = false;
        req = parse("GEN 1 0", 16);
        r = seq.run(req, stop, pp, emit);
        check(r.reused == 0 && r.generated == 1, "recovers after ERR");
        Fake small;
        Sequence<Fake, Stats> limited(small, 4, 2, {});
        req = parse("GEN 10 1,2,3", 16);
        r = limited.run(req, stop, [](size_t, size_t) {}, emit);
        check(r.generated == 1 && r.finish == "length" && small.position() == 3, "context bounds output");
        req.ids.push_back(4);
        r = limited.run(req, stop, [](size_t, size_t) {}, emit);
        check(r.generated == 0 && small.position() == 4, "full prompt context");
        req.ids.push_back(5);
        rejects([&] { limited.run(req, stop, [](size_t, size_t) {}, emit); });

        // MTP rounds that keep everything (three tokens each) stop at the context, not one past it (Codex T-2)
        for (int prompt_len : {5, 6}) {
            Fake mf;
            Sequence<Fake, Stats>::MtpStep step = [&mf](int32_t token, std::vector<int32_t>& em, std::vector<float>&,
                                                        Stats&, std::string&, int) {
                em = {int32_t((token + 1) % 16), int32_t((token + 2) % 16), int32_t((token + 3) % 16)};
                mf.fed.push_back(token);                  // the engine feeds the token and the two kept drafts
                mf.fed.push_back(em[0]);
                mf.fed.push_back(em[1]);
                return true;
            };
            Sequence<Fake, Stats> mseq(mf, 8, 8, {}, step);
            std::vector<int32_t> out;
            auto mreq = parse("GEN 10 1,2,3,4,5", 16);
            if (prompt_len == 6) mreq.ids.push_back(6);
            auto mr = mseq.run(mreq, stop, [](size_t, size_t) {}, [&](int32_t t) { out.push_back(t); });
            check(mr.generated == 8 - prompt_len && out.size() == size_t(8 - prompt_len), "MTP output within the context");
        }

        Sampling p;
        std::vector<float> full_vocab(154880, -10);
        full_vocab.back() = 1;
        check(sample(full_vocab, {}, p, 0) == 154879, "entire GLM vocabulary");
        full_vocab[1] = 1;
        check(sample(full_vocab, {}, p, 0) == 1, "greedy ties choose lowest id");
        std::vector<float> logits{4, 3, 2, -1};
        check(sample(logits, {}, p, 0) == 0, "greedy");
        p.penalty_last_n = 3; p.penalty_repeat = 2;
        check(sample(logits, {0}, p, 0) == 1, "repeat positive");
        p.penalty_repeat = 1; p.penalty_freq = 0.6f;
        check(sample(logits, {0, 0}, p, 0) == 1, "frequency counts occurrences");
        p.penalty_freq = 0; p.penalty_present = 2;
        check(sample(logits, {0}, p, 0) == 1, "presence");
        p.penalty_last_n = 1;
        check(sample(logits, {0, 3}, p, 0) == 0, "history window");
        p.penalty_repeat = 2; p.penalty_present = 0;
        check(sample({-1, -1.5f}, {0}, p, 0) == 1, "repeat multiplies negative logits");
        p = Sampling{}; p.temperature = 0.7f; p.top_k = 1; p.seed = 53;
        for (int i = 0; i < 100; ++i) check(sample(logits, {}, p, i) == 0, "top_k=1");
        p.top_k = 4; p.top_p = 0.01f;
        check(sample(logits, {}, p, 0) == 0, "top_p prefix");
        p.top_p = 1; p.min_p = 0.99f;
        check(sample(logits, {}, p, 0) == 0, "min_p prefix");
        // Order fixture from sampler_parity.cpp: top_p before min_p retains token 2.
        logits = {std::log(0.4f), std::log(0.3f), std::log(0.2f), std::log(0.1f)};
        p.temperature = 1; p.top_p = 0.75f; p.min_p = 0.3f;
        int saw_two = 0;
        for (int i = 0; i < 100; ++i) {
            const auto a = sample(logits, {}, p, i);
            check(a == sample(logits, {}, p, i) && a < 3, "seed repeatability / filters");
            saw_two += a == 2;
        }
        check(saw_two > 0, "top_p must precede min_p");

        // B-1 stage 1 (GLM53FLASH-82): a prompt callback (the layer-major prompt path) takes long prompts, and a
        // suffix of <= short_max tokens stays on the decode passes.  Without the callback the decode path is used
        // for everything, exactly as before.
        {
            std::atomic<bool> stopped{false};
            auto pp = [](size_t, size_t) {};
            std::vector<int32_t> out;
            auto emit = [&](int32_t t) { out.push_back(t); };
            // Engine::prefill's effect on the fake: the prompt's tokens are fed once and the logits are kept; unlike
            // Fake::forward it is not a decode pass, so it does not record a batch
            auto prompt_step = [](Fake& f) {
                return Sequence<Fake, Stats>::PromptStep(
                    [&f](const Request& req, size_t begin, std::vector<float>& logits, Stats& st, std::string& err,
                         const std::atomic<bool>&, const std::function<void(size_t, size_t)>&) {
                        const int n = int(req.ids.size() - begin);
                        if (f.fail) { err = "injected failure"; return false; }
                        f.fed.insert(f.fed.end(), req.ids.begin() + begin, req.ids.end());
                        ++f.calls;
                        logits.assign(16, -10);
                        logits[size_t((req.ids[req.ids.size() - 1] + 1) % 16)] = 10;
                        st.expert_hits = 2 * n; st.expert_v100 = st.expert_loads = st.expert_cpu = n;
                        return true;
                    });
            };
            const auto long_req = parse("GEN 1 temperature=0 seed=1 1,2,3,4,5,6,7,8,9,10,11,12", 16);
            const auto short_req = parse("GEN 1 temperature=0 seed=1 1,2,3", 16);
            {   // the default (no callback): every prompt goes through the decode passes, chunked by max_batch
                Fake f; Sequence<Fake, Stats> seq(f, 64, 2, {15}, {}, prompt_step(f));
                seq.short_max = 4; seq.text_prompt_callback = false;
                const auto r = seq.run(long_req, stopped, pp, emit);
                check(f.calls == 0 && f.batches == std::vector<int>({2, 2, 2, 2, 2, 2}) && r.generated == 1,
                      "no callback: decode passes only");
            }
            {   // the callback takes a prompt longer than short_max in one prompt pass
                Fake f; Sequence<Fake, Stats> seq(f, 64, 2, {15}, {}, prompt_step(f));
                seq.short_max = 4; seq.text_prompt_callback = true;
                const auto r = seq.run(long_req, stopped, pp, emit);
                check(f.calls == 1 && f.batches.empty() && f.fed.size() == 12 && r.generated == 1,
                      "callback: one prompt pass for a long prompt");
            }
            {   // a suffix at or below short_max stays on the 3-token decode passes
                Fake f; Sequence<Fake, Stats> seq(f, 64, 2, {15}, {}, prompt_step(f));
                seq.short_max = 4; seq.text_prompt_callback = true;
                const auto r = seq.run(short_req, stopped, pp, emit);
                check(f.calls == 0 && f.batches == std::vector<int>({2, 1}) && f.fed.size() == 3 && r.generated == 1,
                      "short suffix stays on the decode passes (GLM53FLASH-82)");
            }
            {   // --short-suffix 0: the callback takes every prompt, a 3-token one included
                Fake f; Sequence<Fake, Stats> seq(f, 64, 2, {15}, {}, prompt_step(f));
                seq.short_max = 0; seq.text_prompt_callback = true;
                const auto r = seq.run(short_req, stopped, pp, emit);
                check(f.calls == 1 && f.batches.empty() && r.generated == 1, "short_max=0: the callback takes it");
            }
            {   // a reused prefix: the short follow-up decodes, the long one prompts
                Fake f; Sequence<Fake, Stats> seq(f, 64, 2, {15}, {}, prompt_step(f));
                seq.short_max = 4; seq.text_prompt_callback = true;
                auto r = seq.run(long_req, stopped, pp, emit);
                check(f.calls == 1 && f.fed.size() == 12, "reuse: the first prompt prompts");
                auto follow = long_req;
                follow.ids.push_back(13); follow.ids.push_back(14);
                r = seq.run(follow, stopped, pp, emit);
                check(r.reused == 12 && f.calls == 1 && f.batches == std::vector<int>({2}) && f.fed.size() == 14,
                      "reuse: the 2-token suffix decodes");
                follow.ids.push_back(15); follow.ids.push_back(1); follow.ids.push_back(2); follow.ids.push_back(3);
                follow.ids.push_back(4); follow.ids.push_back(5);
                r = seq.run(follow, stopped, pp, emit);
                check(r.reused == 14 && f.calls == 2 && f.fed.size() == 20 && f.batches == std::vector<int>({2}),
                      "reuse: the 6-token suffix prompts");
            }
            {   // an image request uses the callback even when text_prompt_callback is off
                Fake f; Sequence<Fake, Stats> seq(f, 64, 2, {15}, {}, prompt_step(f));
                seq.text_prompt_callback = false; seq.short_max = 16;
                const auto vision = parse("GEN 1 temperature=0 seed=1 vision=6d6f64656c 1,2,3", 16);
                const auto r = seq.run(vision, stopped, pp, emit);
                check(f.calls == 1 && f.fed.size() == 3 && r.generated == 1, "vision always prompts");
            }
        }
        // GLM53FLASH-79: the identity digest repeats an identical run, separates different prompts and stays
        // inert when the switch is off (no value depends on it).
        {
            auto set_switch = [](const char* value) {
#ifdef _WIN32
                _putenv_s("STRATA_GLM_LOGITS_DIGEST", value);
#else
                setenv("STRATA_GLM_LOGITS_DIGEST", value, 1);
#endif
            };
            auto run = [](Fake& engine, const Request& request) {
                Sequence<Fake, Stats> seq(engine, 16, 2, {15});
                std::atomic<bool> running{false};
                std::vector<int32_t> out;
                seq.run(request, running, [](size_t, size_t) {},
                        [&](int32_t t) { out.push_back(t); logits_digest().token(t); });
                return out;
            };
            set_switch("1"); logits_digest().prime();
            auto first = parse("GEN 3 temperature=0 seed=1 1,2,3", 16);
            Fake a; logits_digest().reset(); auto out_a = run(a, first);
            const auto digest_a = logits_digest().hash;
            check(logits_digest().rows > 0 && logits_digest().tokens == out_a.size(), "digest covers rows and tokens");
            Fake b; logits_digest().reset(); auto out_b = run(b, first);
            check(out_b == out_a && logits_digest().hash == digest_a, "digest repeats an identical run");
            auto other = parse("GEN 3 temperature=0 seed=1 2,3,4", 16);
            Fake c; logits_digest().reset(); run(c, other);
            check(logits_digest().hash != digest_a, "different prompt changes the digest");
            set_switch("0"); logits_digest().prime();
            const auto silent = logits_digest().hash;
            logits_digest().row(std::vector<float>{1, 2, 3}); logits_digest().token(7);
            check(!logits_digest().enabled && logits_digest().hash == silent &&
                  logits_digest().rows == 0 && logits_digest().tokens == 0, "digest inert when unset");
        }
        // S5 raw public rows: preserve payload bits (including -0 and a NaN),
        // work independently of the old digest and stay inert when disabled.
        {
            const auto path = std::filesystem::temp_directory_path() /
                ("strata-s5-logits-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            auto set_path = [](const char* value) {
#ifdef _WIN32
                _putenv_s("STRATA_GLM_PUBLIC_LOGITS_BYTES", value);
#else
                setenv("STRATA_GLM_PUBLIC_LOGITS_BYTES", value, 1);
#endif
            };
            LogitsDigest d;
            set_path(""); d.prime();
            check(!d.bytes, "byte diagnostic disabled");
            d.row(std::vector<float>{1});
            set_path(path.string().c_str()); d.prime();
            const uint32_t bits[] = {0x80000000u, 0x7fc12345u, 0x3f800000u};
            std::vector<float> row(3); std::memcpy(row.data(), bits, sizeof bits);
            d.row(row); d.row(std::vector<float>{2});
            set_path(""); d.prime(); // close the stream before reading
            std::ifstream f(path, std::ios::binary);
            std::vector<char> data((std::istreambuf_iterator<char>(f)), {});
            check(data.size() == 8 + 8 + sizeof bits + 8 + sizeof(float), "byte row framing");
            check(std::memcmp(data.data(), "S5LOG001", 8) == 0, "byte file version");
            uint64_t n = 0; std::memcpy(&n, data.data() + 8, 8);
            check(n == 3 && std::memcmp(data.data() + 16, bits, sizeof bits) == 0, "exact public payload bits");
            std::memcpy(&n, data.data() + 16 + sizeof bits, 8);
            check(n == 1, "second public row");
            check(!d.enabled && !d.bytes, "byte diagnostic independent of digest");
            f.close(); std::filesystem::remove(path);
        }
        std::cout << "GLM serve protocol: host fake-engine, sampler and public byte checks passed (no GPU)\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
