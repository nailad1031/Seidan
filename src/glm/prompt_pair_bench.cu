// Public raw-i32 paired prompt candidate benchmark; run serially under design/tools/gpu_lock.sh.
#include "strata/glm/arena.hpp"
#include "strata/glm/engine.hpp"
#include <cuda_runtime.h>
#ifndef _WIN32
#error Windows RAM accounting is required.
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using namespace strata::glm;
namespace {
using Clock = std::chrono::steady_clock;
constexpr uint64_t MiB=1ull<<20, GiB=1ull<<30, FreeFloor=2304*MiB;
struct Error : std::runtime_error { int code; Error(int c,const std::string& s):std::runtime_error(s),code(c){} };
void require(bool b,const std::string& s,int c=2) { if(!b) throw Error(c,s); }
void ck(cudaError_t e,const char* s) { if(e!=cudaSuccess) throw Error(3,std::string(s)+": "+cudaGetErrorString(e)); }
std::string quote(const std::string& s) {
    std::ostringstream o; o<<'"';
    for(unsigned char c:s) {
        if(c=='"'||c=='\\') o<<'\\'<<char(c);
        else if(c<32) o<<"\\u00"<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c)<<std::dec;
        else o<<char(c);
    }
    o<<'"'; return o.str();
}
void emit(const char* type,const std::string& fields) { std::cout<<"PAIR_BENCH {\"type\":"<<quote(type)<<fields<<"}\n"; }
uint64_t number(const std::string& s,uint64_t lo,uint64_t hi) {
    uint64_t n=0; auto p=std::from_chars(s.data(),s.data()+s.size(),n);
    require(p.ec==std::errc()&&p.ptr==s.data()+s.size()&&n>=lo&&n<=hi,"invalid bounded integer: "+s); return n;
}
double decimal(const std::string& s,double hi) {
    int dots=0,digits=0;
    for(char c:s) { if(c=='.') ++dots; else { require(c>='0'&&c<='9',"invalid decimal"); ++digits; } }
    char* end=nullptr; double d=std::strtod(s.c_str(),&end);
    require(dots<=1&&digits&&end==s.c_str()+s.size()&&std::isfinite(d)&&d>=0&&d<=hi,"invalid bounded decimal"); return d;
}
struct Fixture { int n; std::string path; std::vector<int32_t> tokens; uint64_t hash=0; };
struct Options {
    std::string pack,profile,candidate="b1"; std::vector<Fixture> fixtures;
    double cache=11.5; int context=8256,batch=2048,generated=32,reps=2;
    bool first_on=false,validate_only=false;
};
void usage() {
    std::puts("strata-glm-prompt-pair-bench --pack DIR --profile MEH4.bin\n"
              "  [--prompt4096 PUBLIC.i32] [--prompt8192 PUBLIC.i32] [--prompt16384 PUBLIC.i32] (at least one)\n"
              "  [--cache-gib 11.5] [--context 8256] [--batch 2048]\n"
              "  [--generate 32] [--reps 2|3] [--first off|on] [--candidate b1|b1-overlap|b1-protected|mla|mla-exact|bf16-exact|exact|kda] [--validate-only]\n"
              "Exactly 4096/8192/16384 headerless little-endian int32 IDs per named file.\n"
              "For --prompt16384 and --generate 32, use --context 16448.\n"
              "Fixed: MTP/V100/CPU/prefetch/trace OFF, LRU ON; only selected candidate toggles.");
}
Options parse(int argc,char** argv) {
    Options o; std::set<std::string> seen;
    for(int i=1;i<argc;++i) {
        std::string k=argv[i]; require(seen.insert(k).second,"duplicate option: "+k);
        if(k=="--validate-only") { o.validate_only=true; continue; }
        require(i+1<argc,"missing value for "+k); std::string v=argv[++i]; require(!v.empty(),"empty value");
        if(k=="--pack") o.pack=v; else if(k=="--profile") o.profile=v;
        else if(k=="--prompt4096"||k=="--prompt8192"||k=="--prompt16384") o.fixtures.push_back({k=="--prompt4096"?4096:k=="--prompt8192"?8192:16384,v,{}});
        else if(k=="--cache-gib") { o.cache=decimal(v,24); require(o.cache>0,"cache must be positive"); }
        else if(k=="--context") o.context=int(number(v,4,131072));
        else if(k=="--batch") o.batch=int(number(v,2048,2048));
        else if(k=="--generate") o.generated=int(number(v,2,256));
        else if(k=="--reps") o.reps=int(number(v,2,3));
        else if(k=="--candidate") { require(v=="b1"||v=="b1-overlap"||v=="b1-protected"||v=="mla"||v=="mla-exact"||v=="bf16-exact"||v=="exact"||v=="kda","candidate must be b1, b1-overlap, b1-protected, mla or kda"); o.candidate=v; }
        else if(k=="--first") { require(v=="off"||v=="on","first must be off or on"); o.first_on=v=="on"; }
        else throw Error(2,"unknown option: "+k);
    }
    require(!o.pack.empty()&&!o.profile.empty()&&!o.fixtures.empty(),"pack/profile/public prompt required");
    require(o.context%4==0,"context must be a multiple of four");
    for(const auto& f:o.fixtures) require(f.n+o.generated+1<=o.context,"prompt/output exceeds context");
    std::sort(o.fixtures.begin(),o.fixtures.end(),[](const Fixture& a,const Fixture& b){return a.n<b.n;});
    for(const char* k:{"STRATA_GLM_NO_BATCH_PREFETCH","STRATA_GLM_NO_STAGING"})
        require(!std::getenv(k),std::string("unset presence-based flag ")+k+" (even value 0)");
    if(const char* p=std::getenv("STRATA_GLM_PIN_GIB")) {
        char* end=nullptr; const double pin=std::strtod(p,&end);
        require(end!=p&&*end=='\0'&&std::isfinite(pin)&&pin>0&&pin<double(UINT64_MAX)/double(GiB),
                "STRATA_GLM_PIN_GIB must be finite, positive, and representable in arena bytes");
    }
    return o;
}
std::vector<uint8_t> read_exact(const std::string& path,size_t size) {
    auto p=std::filesystem::u8path(path);
    require(std::filesystem::is_regular_file(p)&&std::filesystem::file_size(p)==size,"wrong file size/type: "+path);
    std::ifstream f(p,std::ios::binary); require(bool(f),"cannot open "+path); std::vector<uint8_t> b(size);
    f.read(reinterpret_cast<char*>(b.data()),std::streamsize(size));
    require(size_t(f.gcount())==size&&f.peek()==std::char_traits<char>::eof()&&!f.bad(),"short/changed file: "+path); return b;
}
uint32_t le32(const uint8_t* b) { return uint32_t(b[0])|(uint32_t(b[1])<<8)|(uint32_t(b[2])<<16)|(uint32_t(b[3])<<24); }
uint64_t hash(const std::vector<uint8_t>& b) { uint64_t h=14695981039346656037ull; for(auto x:b){h^=x;h*=1099511628211ull;} return h; }
struct Geometry { uint64_t arena=0,slot=0,slots=0,profile_hash=0; };
Geometry validate(Options& o,Model& m) {
    std::string err; if(!m.open(std::filesystem::u8path(o.pack),err)) throw Error(2,"model metadata: "+err);
    const auto& h=m.hparams;
    require(h.main_block_count==45&&h.embedding_length==kEmbd&&h.hyper_connection_count==kHc&&h.expert_count==kExperts
            &&h.expert_used_count==kExpertsUsed&&h.kda_head_dim==kKdaDim&&h.attention_kv_lora_rank==kLatent
            &&h.vocab_size==154880&&o.context<=h.context_length,"model/context geometry mismatch");
    if(o.candidate=="mla-exact" || o.candidate=="exact") {
        int nmla=0;
        for(int il=0;il<45;++il) {
            const auto* k=m.layer_tensor(il,"attn_k_b.weight");
            if(!k)continue;
            const auto* v=m.layer_tensor(il,"attn_v_b.weight");
            require(v && k->type==8 && v->type==8 &&
                k->ne[0]==256 && k->ne[1]==512 && k->ne[2]==64 &&
                v->ne[0]==512 && v->ne[1]==256 && v->ne[2]==64 &&
                k->bytes==64ull*512*8*34 && v->bytes==64ull*256*16*34,"exact MLA metadata geometry");
            ++nmla;
        }
        require(nmla>0,"no exact MLA layers");
    }
    for(auto& f:o.fixtures) {
        auto b=read_exact(f.path,size_t(f.n)*4); f.hash=hash(b); f.tokens.reserve(size_t(f.n));
        for(int i=0;i<f.n;++i) { uint32_t id=le32(b.data()+size_t(i)*4); require(id<uint64_t(h.vocab_size),"negative/out-of-vocabulary token in "+f.path); f.tokens.push_back(int32_t(id)); }
    }
    Geometry g; int moe=0;
    for(int il=0;il<h.main_block_count;++il) if(m.layers[size_t(il)].moe) {
        ++moe; uint64_t blob=0;
        for(Role r:{Role::gate,Role::up,Role::down}) { auto p=m.expert_role(il,r); require(p&&p->slice_bytes&&p->slice_bytes<=GiB,"invalid expert slice"); blob+=p->slice_bytes; }
        require(m.expert_role(il,Role::gate)->type==m.expert_role(il,Role::up)->type,"arena gate/up type mismatch");
        g.arena+=blob*kExperts; g.slot=std::max(g.slot,blob);
    }
    require(moe==42&&g.slot&&g.arena<=112*GiB,"expected bounded 42-layer trunk arena");
    g.slot=(g.slot+255)/256*256; g.slots=std::min(uint64_t(o.cache*double(GiB))/g.slot,uint64_t(moe)*kExperts);
    require(g.slots>=592,"cache has fewer than 592 slots; B1 would fall back");
    auto p=read_exact(o.profile,8+size_t(moe)*(4+size_t(kExperts)*4));
    require(le32(p.data())==0x3448454d&&le32(p.data()+4)==uint32_t(moe),"invalid MEH4 profile header");
    for(int i=0;i<moe;++i) require(le32(p.data()+8+size_t(i)*(4+size_t(kExperts)*4))==uint32_t(kExperts),"invalid profile layer size");
    g.profile_hash=hash(p); return g;
}
void host_guard(uint64_t extra,uint64_t reserve,const char* phase) {
    require(extra<=UINT64_MAX-reserve,"host admission byte sum overflows",4);
    MEMORYSTATUSEX m{}; m.dwLength=sizeof(m);
    const bool queried=GlobalMemoryStatusEx(&m)!=0;
    const auto query_error=queried?0ul:GetLastError();
    const uint64_t required=extra+reserve;
    const bool physical_ok=queried&&m.ullAvailPhys>=required;
    const bool commit_ok=queried&&m.ullAvailPageFile>=required;
    std::ostringstream fields;
    fields<<",\"phase\":"<<quote(phase)<<",\"query_ok\":"<<(queried?"true":"false")
          <<",\"query_error\":"<<query_error<<",\"extra_bytes\":"<<extra<<",\"reserve_bytes\":"<<reserve
          <<",\"required_bytes\":"<<required<<",\"windows_ullAvailPhys_bytes\":"<<m.ullAvailPhys
          <<",\"windows_ullAvailPageFile_bytes\":"<<m.ullAvailPageFile
          <<",\"physical_ok\":"<<(physical_ok?"true":"false")<<",\"commit_ok\":"<<(commit_ok?"true":"false");
    emit("host_admission",fields.str()); // Before timed work; preserve both original bounds.
    require(physical_ok&&commit_ok,"insufficient available physical RAM/commit for allocation and reserve",4);
}
struct Peaks { uint64_t samples=0,vram=0,free=UINT64_MAX,ws=0,priv=0,lifetime_ws=0,lifetime_commit=0; };
void sample(Peaks& p) {
    size_t fr=0,total=0; ck(cudaMemGetInfo(&fr,&total),"VRAM query");
    PROCESS_MEMORY_COUNTERS_EX m{}; m.cb=sizeof(m);
    require(GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&m),sizeof(m))!=0,"RAM query failed",4);
    ++p.samples; p.vram=std::max(p.vram,uint64_t(total-fr)); p.free=std::min(p.free,uint64_t(fr));
    p.ws=std::max(p.ws,uint64_t(m.WorkingSetSize)); p.priv=std::max(p.priv,uint64_t(m.PrivateUsage));
    p.lifetime_ws=m.PeakWorkingSetSize; p.lifetime_commit=m.PeakPagefileUsage;
    require(fr>=FreeFloor,"5090 free VRAM below 2304 MiB: observed "+std::to_string(fr/MiB)+" MiB; cease sweep",4);
}
// Small per-run observer; polling overhead is present identically in both arms. No extra model allocation.
struct Monitor {
    std::atomic<bool> quit{false},tripped{false},ready{false}; Peaks peak; std::string why; std::thread worker; bool finished=false;
    explicit Monitor(int device) {
        worker=std::thread([this,device] {
            try { ck(cudaSetDevice(device),"sampler device"); sample(peak); ready=true;
                while(!quit.load()) { Sleep(100); if(quit.load()) break; sample(peak); }
            } catch(const std::exception& e) { why=e.what(); tripped=true; ready=true; }
        });
        while(!ready.load()) Sleep(1); // thread/CUDA setup is excluded from the timed interval.
    }
    void finish() noexcept {
        if(finished) return; quit=true; if(worker.joinable()) worker.join();
        try { sample(peak); } catch(const std::exception& e) { if(!tripped.load()) why=e.what(); tripped=true; }
        finished=true; if(tripped.load()) std::fprintf(stderr,"resource guard: %s\n",why.c_str());
    }
    ~Monitor() { finish(); }
};
struct Counts {
    uint64_t mla_key=0,mla_value=0,bf16=0,bf16_multi=0;
    uint64_t loads=0,hits=0,prefetched=0,prefetch_used=0,h2d=0,d2h=0,cpu=0,v100=0,v100_bytes=0;
    void add(const StepStats& s) { mla_key+=s.mla_exact_key_calls;mla_value+=s.mla_exact_value_calls;bf16+=s.bf16_exact_calls;bf16_multi+=s.bf16_exact_multi_calls; loads+=s.expert_loads; hits+=s.expert_hits; prefetched+=s.prefetched; prefetch_used+=s.prefetch_used; h2d+=s.h2d_bytes; d2h+=s.d2h_bytes; cpu+=s.expert_cpu; v100+=s.expert_v100; v100_bytes+=s.v100_bytes; }
    std::string fields(const char* key) const {
        std::ostringstream o; o<<','<<quote(key)<<":{\"expert_loads\":"<<loads<<",\"expert_hits\":"<<hits<<",\"prefetched\":"<<prefetched
          <<",\"prefetch_used\":"<<prefetch_used<<",\"h2d_bytes\":"<<h2d<<",\"d2h_bytes\":"<<d2h<<",\"expert_cpu\":"<<cpu<<",\"expert_v100\":"<<v100<<",\"v100_bytes\":"<<v100_bytes<<",\"mla_exact_key_calls\":"<<mla_key<<",\"mla_exact_value_calls\":"<<mla_value<<",\"bf16_exact_calls\":"<<bf16<<",\"bf16_exact_multi_calls\":"<<bf16_multi<<'}'; return o.str();
    }
};
int32_t greedy(const std::vector<float>& v) {
    require(v.size()==154880,"wrong logits length",3); int32_t best=0;
    for(size_t i=0;i<v.size();++i) { if(!std::isfinite(v[i])) throw Error(3,"nonfinite logits"); if(v[i]>v[size_t(best)]) best=int32_t(i); } return best;
}
double elapsed(Clock::time_point a,Clock::time_point b) { return std::chrono::duration<double>(b-a).count(); }
bool layer_major_selected(const std::string& candidate,bool on) { return candidate=="b1-overlap" || (on && (candidate=="b1" || candidate=="b1-protected")); }
bool overlap_selected(const std::string& candidate,bool on) { return on && (candidate=="b1-overlap" || candidate=="b1-protected"); }
struct Run {
    bool on; std::string candidate; double prefill=0,ttft=0,decode=0,e2e=0; int32_t argmax=-1; int progress=0;
    Counts prompt_counts,decode_counts; Peaks peak; std::vector<float> logits; std::vector<int32_t> tokens; std::vector<double> itl;
};
Run run(const Options& o,const Fixture& f,const Model& model,ExpertArena& arena,int device,bool on) {
    Run r{}; r.on=on; r.candidate=o.candidate; EngineOptions opt; opt.device=device; opt.context=o.context; opt.arena=&arena;
    opt.vram_expert_bytes=uint64_t(o.cache*double(GiB)); opt.profile=o.profile; opt.max_batch=o.batch; opt.layer_major_prefill=layer_major_selected(o.candidate,on); opt.layer_major_overlap=overlap_selected(o.candidate,on);
    opt.byte_cache=false;opt.byte_cache_explicit=true;
    if(opt.layer_major_overlap){opt.graphs=false;opt.graphs_explicit=true;opt.router_doorbell=false;opt.router_doorbell_explicit=true;}
    opt.cpu_threads=0; opt.v100_experts=0; opt.mtp=false; opt.lru_cache=true; opt.prefetch=0;
    opt.stage_buffers=8; opt.prompt_host_budget=GiB; opt.mtp_prompt_cache_only=false; opt.mla_head_batch=on&&o.candidate=="mla"; opt.mla_head_exact_batch=on&&(o.candidate=="mla-exact"||o.candidate=="exact"); opt.bf16_gemv_exact_batch=on&&(o.candidate=="bf16-exact"||o.candidate=="exact"); opt.kda_value_split=on&&o.candidate=="kda"; opt.prompt_trace=false;
    Peaks admission; sample(admission); Engine eng; std::string err;
    if(!eng.open(model,opt,err)) throw Error(3,"engine open: "+err);
    eng.reset(); ck(cudaDeviceSynchronize(),"post-reset drain"); require(eng.position()==0,"reset position mismatch",3);
    host_guard(uint64_t(f.n)*kHc*kEmbd*sizeof(float)+uint64_t(o.batch)*kExpertsUsed*16+uint64_t(kExperts)*32,16*GiB,"prefill_work");
    r.logits.reserve(154880); std::vector<float> next; next.reserve(154880); r.tokens.reserve(o.generated); r.itl.reserve(o.generated-1);
    Monitor watch(device); require(!watch.tripped.load(),"initial sampler guard failed",4);
    sample(admission); require(!watch.tripped.load(),"guard before timed run",4); // >=2048 MiB +256, after all allocations.
    bool bad_progress=false;
    auto progress=[&](size_t done,size_t total) { ++r.progress; if(total!=size_t(f.n)||!done||done>total||(opt.layer_major_prefill&&done!=total)) bad_progress=true; };
    StepStats st; const auto start=Clock::now();
    if(!eng.prefill(f.tokens.data(),f.n,r.logits,&st,err,&watch.tripped,progress)) throw Error(watch.tripped.load()?4:3,"prefill: "+err);
    ck(cudaDeviceSynchronize(),"prefill end drain"); const auto prefill_end=Clock::now();
    if(opt.mla_head_exact_batch) {
        uint64_t nmla=0;for(int il=0;il<45;++il)if(model.layer_tensor(il,"attn_k_b.weight"))++nmla;
        require(st.mla_exact_key_calls==nmla*uint64_t(f.n/o.batch) && st.mla_exact_value_calls==st.mla_exact_key_calls,"exact MLA execution count",3);
    } else require(st.mla_exact_key_calls==0 && st.mla_exact_value_calls==0,"exact MLA OFF execution count",3);
    if(opt.bf16_gemv_exact_batch)require(st.bf16_exact_calls>0 && st.bf16_exact_multi_calls>0,"BF16 exact execution count",3);
    else require(st.bf16_exact_calls==0 && st.bf16_exact_multi_calls==0,"BF16 exact OFF execution count",3);
    r.argmax=greedy(r.logits); r.tokens.push_back(r.argmax); const auto first=Clock::now(); auto last=first; r.prompt_counts.add(st);
    for(int i=1;i<o.generated;++i) {
        require(!watch.tripped.load(),"guard before decode",4); st={};
        if(!eng.step(r.tokens.back(),next,&st,err)) throw Error(watch.tripped.load()?4:3,"decode: "+err);
        require(st.mla_exact_key_calls==0 && st.mla_exact_value_calls==0 && st.bf16_exact_calls==0 && st.bf16_exact_multi_calls==0,"exact decode bypass",3);
        ck(cudaDeviceSynchronize(),"decode end drain"); r.tokens.push_back(greedy(next)); const auto now=Clock::now();
        r.itl.push_back(elapsed(last,now)*1000); last=now; r.decode_counts.add(st); require(!watch.tripped.load(),"guard after decode",4);
    }
    r.prefill=elapsed(start,prefill_end); r.ttft=elapsed(start,first); r.decode=elapsed(first,last); r.e2e=elapsed(start,last);
    watch.finish(); require(!watch.tripped.load(),"resource guard: "+watch.why,4); r.peak=watch.peak;
    require(!bad_progress&&r.progress==(opt.layer_major_prefill?1:f.n/o.batch),"candidate fallback/progress contract changed",3);
    require(eng.position()==int64_t(f.n)+o.generated-1,"final position mismatch",3);
    require(r.prefill>0&&r.decode>0,"invalid wall timing",3); ck(cudaDeviceSynchronize(),"engine drain");
    return r; // engine and observer destroyed here; only logits/tokens/timings survive into the second arm.
}
double percentile(std::vector<double> v,double q) { std::sort(v.begin(),v.end()); return v[size_t(std::ceil(q*v.size()))-1]; }
void report_run(const Run& r,int rep,int n,int arm) {
    double mean=0; for(double ms:r.itl) mean+=ms; mean/=r.itl.size(); std::ostringstream o; o<<std::setprecision(17);
    o<<",\"mla_head_exact_batch\":"<<int(r.on&&(r.candidate=="mla-exact"||r.candidate=="exact"))
     <<",\"bf16_gemv_exact_batch\":"<<int(r.on&&(r.candidate=="bf16-exact"||r.candidate=="exact"));
    o<<",\"rep\":"<<rep<<",\"prompt_tokens\":"<<n<<",\"arm_index\":"<<arm<<",\"layer_major\":"<<int(layer_major_selected(r.candidate,r.on))<<",\"candidate\":"<<quote(r.candidate)<<",\"candidate_on\":"<<int(r.on)<<",\"layer_major_overlap\":"<<int(overlap_selected(r.candidate,r.on))<<",\"mla_head_batch\":"<<int(r.on&&r.candidate=="mla")<<",\"kda_value_split\":"<<int(r.on&&r.candidate=="kda")<<",\"prefill_progress_calls\":"<<r.progress
     <<",\"prefill_wall_s\":"<<r.prefill<<",\"prefill_tok_s\":"<<n/r.prefill<<",\"ttft_s\":"<<r.ttft<<",\"decode_wall_s\":"<<r.decode
     <<",\"decode_tok_s\":"<<r.itl.size()/r.decode<<",\"e2e_s\":"<<r.e2e<<",\"output_count\":"<<r.tokens.size()<<",\"decode_step_count\":"<<r.itl.size()
     <<",\"prefill_argmax\":"<<r.argmax<<",\"itl_mean_ms\":"<<mean<<",\"itl_p50_ms\":"<<percentile(r.itl,.50)<<",\"itl_p90_ms\":"<<percentile(r.itl,.90)
     <<",\"tpot_mean_ms\":"<<mean<<",\"itl_p99_ms\":"<<percentile(r.itl,.99)<<",\"itl_max_ms\":"<<percentile(r.itl,1)<<",\"itl_ms\":[";
    for(size_t i=0;i<r.itl.size();++i) { if(i) o<<','; o<<r.itl[i]; }
    o<<']'<<r.prompt_counts.fields("prompt_counts")<<r.decode_counts.fields("decode_counts")
     <<",\"total_h2d_bytes\":"<<r.prompt_counts.h2d+r.decode_counts.h2d<<",\"total_d2h_bytes\":"<<r.prompt_counts.d2h+r.decode_counts.d2h<<",\"total_v100_bytes\":"<<r.prompt_counts.v100_bytes+r.decode_counts.v100_bytes
     <<",\"vram_device_sampled_peak_bytes\":"<<r.peak.vram<<",\"vram_device_sampled_min_free_bytes\":"<<r.peak.free
     <<",\"ram_process_sampled_peak_working_set_bytes\":"<<r.peak.ws<<",\"ram_process_sampled_peak_private_bytes\":"<<r.peak.priv
     <<",\"ram_process_lifetime_peak_working_set_bytes\":"<<r.peak.lifetime_ws<<",\"ram_process_lifetime_peak_commit_bytes\":"<<r.peak.lifetime_commit
     <<",\"resource_sample_count\":"<<r.peak.samples; emit("run",o.str());
}
bool report_pair(const Run& a,const Run& b,int rep,int n) {
    const auto& off=a.on?b:a; const auto& on=a.on?a:b; require(off.logits.size()==on.logits.size(),"pair logits length mismatch",3);
    bool bitwise=std::memcmp(off.logits.data(),on.logits.data(),off.logits.size()*sizeof(float))==0; double maxabs=0; size_t different=0,index=0;
    for(size_t i=0;i<off.logits.size();++i) { different+=std::memcmp(&off.logits[i],&on.logits[i],sizeof(float))!=0;
        double d=std::fabs(double(off.logits[i])-double(on.logits[i])); if(d>maxabs){maxabs=d;index=i;} }
    require(off.tokens.size()==on.tokens.size(),"incomplete paired token output",3); size_t equal=0,prefix=0,first_diff=off.tokens.size();
    for(size_t i=0;i<off.tokens.size();++i) { if(off.tokens[i]==on.tokens[i]){++equal;if(prefix==i)++prefix;} else first_diff=std::min(first_diff,i); }
    bool same=equal==off.tokens.size(); std::ostringstream o; o<<std::setprecision(17);
    o<<",\"rep\":"<<rep<<",\"prompt_tokens\":"<<n<<",\"first_layer_major\":"<<int(layer_major_selected(a.candidate,a.on))<<",\"candidate\":"<<quote(a.candidate)<<",\"first_candidate_on\":"<<int(a.on)<<",\"logits_bitwise_equal\":"<<(bitwise?"true":"false")
     <<",\"logits_elements_with_different_bits\":"<<different<<",\"logits_max_abs\":"<<maxabs<<",\"logits_max_abs_index\":"<<index
     <<",\"off_argmax\":"<<off.argmax<<",\"on_argmax\":"<<on.argmax<<",\"argmax_equal\":"<<(off.argmax==on.argmax?"true":"false")
     <<",\"output_tokens_equal\":"<<(same?"true":"false")<<",\"output_equal_positions\":"<<equal<<",\"output_equal_prefix\":"<<prefix<<",\"first_output_difference_index\":";
    if(same) o<<"null"; else o<<first_diff;
    o<<",\"off_prefill_s\":"<<off.prefill<<",\"on_prefill_s\":"<<on.prefill<<",\"off_over_on_prefill_wall\":"<<off.prefill/on.prefill
     <<",\"off_prompt_h2d_bytes\":"<<off.prompt_counts.h2d<<",\"on_prompt_h2d_bytes\":"<<on.prompt_counts.h2d
     <<",\"off_prompt_d2h_bytes\":"<<off.prompt_counts.d2h<<",\"on_prompt_d2h_bytes\":"<<on.prompt_counts.d2h; emit("pair",o.str()); return same&&off.argmax==on.argmax&&((a.candidate!="mla-exact"&&a.candidate!="bf16-exact"&&a.candidate!="exact")||bitwise);
}
} // namespace
int main(int argc,char** argv) {
    SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOGPFAULTERRORBOX|SEM_NOOPENFILEERRORBOX); std::setvbuf(stdout,nullptr,_IONBF,0);
    if(argc==2&&std::string(argv[1])=="--help") {usage();return 0;}
    try {
        Options o=parse(argc,argv); Model model; Geometry g=validate(o,model); // no CUDA API/arena before validation.
        std::ostringstream m; m<<std::setprecision(17)<<",\"schema\":1,\"pack\":"<<quote(o.pack)<<",\"candidate\":"<<quote(o.candidate)<<",\"profile\":"<<quote(o.profile)
         <<",\"profile_fnv1a64\":"<<quote(std::to_string(g.profile_hash))<<",\"context\":"<<o.context<<",\"max_batch\":"<<o.batch
         <<",\"cache_requested_bytes\":"<<uint64_t(o.cache*double(GiB))<<",\"cache_slots\":"<<g.slots<<",\"slot_bytes\":"<<g.slot
         <<",\"arena_estimated_bytes\":"<<g.arena<<",\"generated_tokens\":"<<o.generated<<",\"reps\":"<<o.reps<<",\"first_on\":"<<int(o.first_on)
         <<",\"mtp\":0,\"v100_experts\":0,\"cpu_threads\":0,\"lru\":1,\"prefetch\":0,\"stage_buffers\":8,\"host_budget_mib\":1024"
         <<",\"layer_major_both_arms\":"<<int(o.candidate=="b1-overlap")<<",\"layer_major_overlap_off_arm\":0,\"mla_head_batch_off_arm\":0,\"kda_value_split_off_arm\":0,\"prompt_trace\":0,\"mtp_cache_only\":0,\"reserve_mib\":2048,\"headroom_mib\":256,\"sample_interval_ms\":100"
         <<",\"pin_gib_env\":"<<(std::getenv("STRATA_GLM_PIN_GIB")?quote(std::getenv("STRATA_GLM_PIN_GIB")):"null")
         <<",\"cache_semantics\":\"fresh_engine_profile_warm_start; reset_sequence_before_timer\",\"fixtures\":[";
        for(size_t i=0;i<o.fixtures.size();++i) {if(i)m<<','; m<<"{\"tokens\":"<<o.fixtures[i].n<<",\"path\":"<<quote(o.fixtures[i].path)<<",\"fnv1a64\":"<<quote(std::to_string(o.fixtures[i].hash))<<'}';}
        m<<']'; emit("validated",m.str()); if(o.validate_only){emit("validation_complete",",\"cuda_called\":false,\"arena_loaded\":false");return 0;}
        host_guard(g.arena,20*GiB,"arena_open"); int count=0,device=-1; cudaDeviceProp prop{}; ck(cudaGetDeviceCount(&count),"device count");
        for(int d=0;d<count;++d){ck(cudaGetDeviceProperties(&prop,d),"device properties");if(prop.major>=12&&std::string(prop.name).find("5090")!=std::string::npos){device=d;break;}}
        require(device>=0,"visible RTX 5090 (sm_120+) required",3); ck(cudaSetDevice(device),"primary device"); ck(cudaFree(nullptr),"context before pinning");
        Peaks admission; sample(admission); ExpertArena arena; std::string err;
        if(!arena.open(model,8,true,err)) throw Error(3,"arena open: "+err); require(arena.bytes()==g.arena,"arena geometry changed",3);
        std::ostringstream loaded; loaded<<std::setprecision(17)<<",\"device\":"<<device<<",\"name\":"<<quote(prop.name)<<",\"arena_bytes\":"<<arena.bytes()
          <<",\"arena_pinned_bytes\":"<<arena.pinned_bytes()<<",\"arena_load_s_excluded\":"<<arena.load_seconds(); emit("arena_ready",loaded.str());
        int pairs=0,bitwise_pairs=0;
        for(int rep=0;rep<o.reps;++rep) for(size_t j=0;j<o.fixtures.size();++j) {
            size_t i=rep%2?o.fixtures.size()-1-j:j; const auto& f=o.fixtures[i]; bool first=o.first_on!=((rep+int(i))%2!=0);
            Run a=run(o,f,model,arena,device,first); report_run(a,rep,f.n,0);
            Run b=run(o,f,model,arena,device,!first); report_run(b,rep,f.n,1); bool same=report_pair(a,b,rep,f.n); ++pairs;
            bitwise_pairs+=std::memcmp(a.logits.data(),b.logits.data(),a.logits.size()*sizeof(float))==0;
            require(same,"argmax/output tokens differ; cease paired sweep",5);
        }
        emit("complete",",\"pairs\":"+std::to_string(pairs)+",\"bitwise_equal_pairs\":"+std::to_string(bitwise_pairs)+",\"token_equal_pairs\":"+std::to_string(pairs)); return 0;
    } catch(const Error& e) {emit("stopped",",\"exit_code\":"+std::to_string(e.code)+",\"reason\":"+quote(e.what()));std::fprintf(stderr,"prompt pair: %s\n",e.what());return e.code;}
      catch(const std::exception& e) {emit("stopped",",\"exit_code\":3,\"reason\":"+quote(e.what()));std::fprintf(stderr,"prompt pair: %s\n",e.what());return 3;}
}