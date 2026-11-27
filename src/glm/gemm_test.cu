// Real GGUF weights through Model, existing validated MMVQ as the reference.
// Always selects sm_120 by capability; tracks/reserves at most 5,000,000,000 B.
#include "strata/glm/model.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace K = strata::kernels;
using strata::glm::Model;
using strata::glm::Role;
using strata::glm::Slice;
#define CK(x) do { auto cuda_status_ = (x); if(cuda_status_ != cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(cuda_status_)); } while(0)
namespace {
size_t live = 0, peak = 0;
constexpr size_t budget = 5000000000ull;
struct Buffer {
    void* p = nullptr; size_t bytes;
    explicit Buffer(size_t n) : bytes(n) {
        if (n > budget-live) throw std::runtime_error("5 GB test VRAM budget exceeded");
        CK(cudaMalloc(&p, n)); live += n; peak = std::max(peak, live);
    }
    ~Buffer() { cudaFree(p); live -= bytes; }
    Buffer(const Buffer&) = delete;
    template<class T> T* as() const { return (T*) p; }
    template<class T> void put(const std::vector<T>& v) { if(v.size()*sizeof(T)>bytes) throw std::runtime_error("upload overflow"); CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); }
};
int select_device() {
    int n; CK(cudaGetDeviceCount(&n));
    for(int i=0;i<n;++i) {
        cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p,i));
        if(p.major==12 && p.minor==0) {
            CK(cudaSetDevice(i)); printf("device=%d %s sm_120 budget=%zu B\n",i,p.name,budget); return i;
        }
    }
    throw std::runtime_error("sm_120 GPU is required; never use V100");
}
std::vector<unsigned char> read(const Model& m, Slice s) {
    std::ifstream f(m.shard_paths().at(s.shard),std::ios::binary);
    if(!f) throw std::runtime_error("cannot open shard");
    f.seekg(s.offset); std::vector<unsigned char> v(size_t(s.bytes));
    f.read((char*)v.data(), v.size()); if(size_t(f.gcount())!=v.size()) throw std::runtime_error("short GGUF read");
    return v;
}
std::vector<float> random_x(size_t n) {
    std::mt19937 rng(530); std::normal_distribution<float> d(0,0.3f);
    std::vector<float> x(n); for(auto& a:x) a=d(rng); return x;
}
struct Stats { float minimum, median; };
Stats timing(const std::function<void()>& f, cudaStream_t s, int repeats) {
    f(); CK(cudaStreamSynchronize(s)); cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> v;
    for(int i=0;i<repeats;++i) { CK(cudaEventRecord(a,s)); f(); CK(cudaEventRecord(b,s)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms,a,b)); v.push_back(ms); }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); std::sort(v.begin(),v.end()); return {v.front(),v[v.size()/2]};
}
__global__ void compare_kernel(const float* a,const float* b,size_t n,unsigned* result) {
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) {
        if(!isfinite(a[i]) || !isfinite(b[i])) atomicAdd(result+2,1u);
        else { atomicMax(result,__float_as_uint(fabsf(a[i]-b[i]))); atomicMax(result+1,__float_as_uint(fabsf(b[i]))); }
    }
}
double compare(const Buffer& a,const Buffer& b,size_t n,cudaStream_t s) {
    Buffer r(12); CK(cudaMemsetAsync(r.p,0,12,s));
    compare_kernel<<<256,256,0,s>>>(a.as<float>(),b.as<float>(),n,r.as<unsigned>());
    unsigned v[3]; CK(cudaMemcpyAsync(v,r.p,12,cudaMemcpyDeviceToHost,s)); CK(cudaStreamSynchronize(s));
    if(v[2]) throw std::runtime_error("nonfinite/unwritten GEMM output");
    float diff,scale; std::memcpy(&diff,v,4); std::memcpy(&scale,v+1,4); return diff/std::max(scale,1e-30f);
}

bool dense_test(const Model& m,cudaStream_t s,int repeats,bool quick) {
    using Shape=std::tuple<int,int64_t,int64_t>;
    std::map<Shape,const strata::glm::TensorRef*> shapes;
    std::map<Shape,int> counts;
    for(const auto& t:m.tensors()) if(K::native_gemm_supported(t.type) && t.n_dims==2 &&
                                     t.name!="token_embd.weight" && t.name.rfind("blk.45.",0)!=0) {
        Shape key{t.type,t.ne[0],t.ne[1]}; shapes.emplace(key,&t); ++counts[key];
    }
    bool ok=true; std::map<int,double> total_old,total_new,layer_old,layer_new;
    for(const auto& item:shapes) {
        const auto& t=*item.second; const int ni=int(t.ne[0]),no=int(t.ne[1]);
        if(quick && !(t.type==14 && ni==4096 && no==2048) && !(t.type==8 && ni==4096 && no==512)) continue;
        Buffer w(size_t(t.bytes)); w.put(read(m,{t.shard,t.offset,t.bytes}));
        for(int nt:{9,64,128,1152}) {
            Buffer x(size_t(nt)*ni*4),q(K::native_gemm_q8_1_bytes(ni,nt));
            Buffer old(size_t(nt)*no*4),fresh(size_t(nt)*no*4);
            x.put(random_x(size_t(nt)*ni)); K::native_gemm_quantize_q8_1(x.as<float>(),q.p,ni,nt,s);
            // The old convenience calls and new quantizer must produce identical Q8_1 bytes.
            Buffer qref(q.bytes);
            for(int c=0;c<nt;c+=8) K::native_quantize_q8_1(x.as<float>()+size_t(c)*ni,(char*)qref.p+size_t(c)*(ni/32)*36,ni,std::min(8,nt-c),s);
            CK(cudaStreamSynchronize(s));
            std::vector<unsigned char> hq(q.bytes),hr(q.bytes);
            CK(cudaMemcpy(hq.data(),q.p,q.bytes,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hr.data(),qref.p,q.bytes,cudaMemcpyDeviceToHost));
            if(hq!=hr) throw std::runtime_error("Q8_1 quantizers differ");
            auto f_old=[&] { for(int c=0;c<nt;c+=8) K::native_mmvq(t.type,w.p,(char*)q.p+size_t(c)*(ni/32)*36,old.as<float>()+size_t(c)*no,ni,no,std::min(8,nt-c),s); };
            auto f_new=[&] { K::native_gemm_q8_1(t.type,w.p,q.p,fresh.as<float>(),ni,no,nt,s); };
            CK(cudaMemsetAsync(fresh.p,255,fresh.bytes,s)); f_old(); f_new();
            const double error=compare(fresh,old,size_t(nt)*no,s); ok &= error<1e-3;
            const auto a=timing(f_old,s,repeats),b=timing(f_new,s,repeats);
            // End-to-end includes each path's original activation quantization schedule.
            auto old_f32=[&] { for(int c=0;c<nt;c+=8) { K::native_quantize_q8_1(x.as<float>()+size_t(c)*ni,qref.p,ni,std::min(8,nt-c),s); K::native_mmvq(t.type,w.p,qref.p,old.as<float>()+size_t(c)*no,ni,no,std::min(8,nt-c),s); } };
            auto new_f32=[&] { K::native_gemm_quantize_q8_1(x.as<float>(),q.p,ni,nt,s); f_new(); };
            const auto af=timing(old_f32,s,repeats),bf=timing(new_f32,s,repeats);
            printf("DENSE %s type=%d K=%d M=%d T=%d rel=%.3e old=%.4f/%.4f new=%.4f/%.4f f32_old=%.4f/%.4f f32_new=%.4f/%.4f ms count=%d\n",t.name.c_str(),t.type,ni,no,nt,error,a.minimum,a.median,b.minimum,b.median,af.minimum,af.median,bf.minimum,bf.median,counts[item.first]);
            total_old[nt]+=counts[item.first]*af.minimum; total_new[nt]+=counts[item.first]*bf.minimum;
            int lc=0; for(const auto& v:m.tensors()) if(v.name.rfind("blk.3.",0)==0 && v.n_dims==2 && Shape{v.type,v.ne[0],v.ne[1]}==item.first) ++lc;
            layer_old[nt]+=lc*af.minimum; layer_new[nt]+=lc*bf.minimum;
        }
    }
    for(int nt:{128,1152}) printf("DENSE_SUM T=%d layer3_min_old/new=%.4f/%.4f total_projected_min_old/new=%.4f/%.4f ms\n",nt,layer_old[nt],layer_new[nt],total_old[nt],total_new[nt]);
    return ok;
}

bool grouped_case(const Model& m,int il,const Buffer& w,K::NativeExpertLayout l,cudaStream_t s,int repeats,int nt,int uniform=0) {
    const int ne=uniform?32:288, entries=uniform?ne*nt:nt*8;
    std::vector<std::vector<std::pair<int,int>>> groups(ne);
    std::mt19937 rng(530); std::vector<int> ids(ne); std::iota(ids.begin(),ids.end(),0);
    if(uniform) for(int e=0;e<ne;++e) for(int t=0;t<nt;++t) groups[e].push_back({t,e*nt+t});
    else for(int t=0;t<nt;++t) { std::shuffle(ids.begin(),ids.end(),rng); for(int slot=0;slot<8;++slot) groups[ids[slot]].push_back({t,8*t+slot}); }
    std::vector<unsigned long long> ptr; std::vector<int> start{0},tok,dst;
    int min_group=entries,max_group=0;
    for(int e=0;e<ne;++e) if(!groups[e].empty()) {
        ptr.push_back((unsigned long long)w.p+size_t(e)*l.bytes);
        min_group=std::min(min_group,int(groups[e].size())); max_group=std::max(max_group,int(groups[e].size()));
        for(auto p:groups[e]) {tok.push_back(p.first); dst.push_back(p.second);} start.push_back(int(tok.size()));
    }
    Buffer dp(ptr.size()*8),ds(start.size()*4),dt(tok.size()*4),dd(dst.size()*4),ng(4);
    dp.put(ptr); ds.put(start); dt.put(tok); dd.put(dst); ng.put(std::vector<int>{int(ptr.size())});
    Buffer x(size_t(nt)*l.n_embd*4),q(K::native_gemm_q8_1_bytes(l.n_embd,nt)); x.put(random_x(size_t(nt)*l.n_embd));
    K::quantize_q8_1_rows(x.as<float>(),nt,l.n_embd,q.p,s);
    // Capacity exceeds the actual count and unused group slots must be ignored.
    const int capacity=nt==1 && !uniform?entries:entries+17;
    Buffer scratch(K::native_expert_scratch_bytes(capacity,l.n_ff));
    CK(cudaMemsetAsync(scratch.p,0,scratch.bytes,s));
    Buffer old(size_t(capacity)*l.n_embd*4),fresh(size_t(capacity)*l.n_embd*4);
    auto launch=[&](bool tc) {
        auto f=tc?K::native_expert_grouped:K::native_expert_grouped_mmvq;
        f(l,dp.as<unsigned long long>(),ds.as<int>(),ng.as<int>(),dd.as<int>(),dt.as<int>(),288,capacity,q.p,scratch.p,(tc?fresh:old).as<float>(),s);
    };
    CK(cudaMemsetAsync(old.p,255,old.bytes,s)); CK(cudaMemsetAsync(fresh.p,255,fresh.bytes,s));
    launch(false); launch(true); const double err=compare(fresh,old,size_t(entries)*l.n_embd,s);
    // Check canary rows after the active destinations (also catches accidental dense C layout).
    std::vector<unsigned char> tail(size_t(capacity-entries)*l.n_embd*4);
    CK(cudaMemcpy(tail.data(),(char*)fresh.p+size_t(entries)*l.n_embd*4,tail.size(),cudaMemcpyDeviceToHost));
    if(!std::all_of(tail.begin(),tail.end(),[](unsigned char b){return b==255;})) throw std::runtime_error("ent_dst canary overwritten");
    auto a=timing([&]{launch(false);},s,repeats),b=timing([&]{launch(true);},s,repeats);
    printf("GROUP layer=%d gu=%d down=%d T=%d uniform=%d entries=%d groups=%zu size_min/max=%d/%d clamp=%.1f rel=%.3e old=%.4f/%.4f new=%.4f/%.4f ms speedup=%.2f\n",il,l.gu_type,l.d_type,nt,uniform,entries,ptr.size(),min_group,max_group,l.clamp,err,a.minimum,a.median,b.minimum,b.median,a.minimum/b.minimum);
    // Gate/up rounding changes can cross intermediate Q8_1 integer boundaries;
    // individual GEMMs are checked more tightly with identical Q8_1 inputs.
    return err<2e-3;
}
bool expert_matrix_test(int il,Role role,const Buffer& w,const K::NativeExpertLayout& l,cudaStream_t s) {
    const int type=role==Role::down?l.d_type:l.gu_type;
    const int ni=int(role==Role::down?l.n_ff:l.n_embd),no=int(role==Role::down?l.n_embd:l.n_ff);
    const size_t off=role==Role::gate?0:role==Role::up?l.up_off:l.down_off;
    bool ok=true;
    for(int nt:{9,64,128,1152}) {
        Buffer x(size_t(nt)*ni*4),q(K::native_gemm_q8_1_bytes(ni,nt)),old(size_t(nt)*no*4),fresh(size_t(nt)*no*4);
        x.put(random_x(size_t(nt)*ni)); K::native_gemm_quantize_q8_1(x.as<float>(),q.p,ni,nt,s);
        for(int c=0;c<nt;c+=8) K::iq_mmvq(type,(char*)w.p+off,(char*)q.p+size_t(c)*(ni/32)*36,old.as<float>()+size_t(c)*no,ni,no,std::min(8,nt-c),s);
        CK(cudaMemsetAsync(fresh.p,255,fresh.bytes,s)); K::native_gemm_q8_1(type,(char*)w.p+off,q.p,fresh.as<float>(),ni,no,nt,s);
        const double err=compare(fresh,old,size_t(nt)*no,s); ok &= err<1e-5;
        printf("EXPERT_MATRIX layer=%d role=%s type=%d T=%d rel=%.3e\n",il,strata::glm::role_name(role),type,nt,err);
    }
    return ok;
}

bool edge_test(const Model& m,cudaStream_t s) {
    bool ok=true;
    for(int type:{8,14}) {
        const auto* t=m.layer_tensor(type==8?3:0,type==8?"attn_k_b.weight":"attn_k.weight");
        // Real GGUF row prefixes: Q8_0 K=96 exercises a partial 256-wide K tile;
        // M=35 exercises a partial weight row tile for both formats.
        const int ni=type==8?96:256,no=35; const size_t rb=type==8?102:210;
        const size_t src_rb=K::native_mmvq_weight_bytes(type,int(t->ne[0]),1);
        auto src=read(m,{t->shard,t->offset,uint64_t(no*src_rb)});
        std::vector<unsigned char> hw(no*rb);
        for(int r=0;r<no;++r) std::copy_n(src.data()+size_t(r)*src_rb,rb,hw.data()+size_t(r)*rb);
        Buffer w(hw.size()); w.put(hw);
        for(int nt:{9,64,128,1152}) {
            Buffer x(size_t(nt)*ni*4),q(K::native_gemm_q8_1_bytes(ni,nt)),old(size_t(nt)*no*4),fresh(size_t(nt)*no*4);
            x.put(random_x(size_t(nt)*ni)); K::native_gemm_quantize_q8_1(x.as<float>(),q.p,ni,nt,s);
            for(int c=0;c<nt;c+=8) K::native_mmvq(type,w.p,(char*)q.p+size_t(c)*(ni/32)*36,old.as<float>()+size_t(c)*no,ni,no,std::min(8,nt-c),s);
            CK(cudaMemsetAsync(fresh.p,255,fresh.bytes,s)); K::native_gemm_q8_1(type,w.p,q.p,fresh.as<float>(),ni,no,nt,s);
            const double e=compare(fresh,old,size_t(nt)*no,s); ok &= e<1e-5;
            printf("EDGE type=%d K=%d M=%d T=%d rel=%.3e\n",type,ni,no,nt,e);
        }
    }
    return ok;
}

bool grouped_test(const Model& m,cudaStream_t s,int repeats,bool quick) {
    bool ok=true;
    for(int il:{3,11,12,44}) {
        if(quick && il!=3) continue;
        auto l=K::native_expert_layout(m.expert_role(il,Role::gate)->type,m.expert_role(il,Role::down)->type,m.hparams.embedding_length,m.hparams.expert_feed_forward_length);
        l.clamp=float(m.hparams.swiglu_clamp_exp.at(il));
        Buffer w(288*l.bytes);
        printf("LOAD layer=%d experts_bytes=%zu\n",il,w.bytes);
        for(int e=0;e<288;++e) for(Role role:{Role::gate,Role::up,Role::down}) {
            auto v=read(m,m.expert_slice(il,role,e));
            size_t off=role==Role::gate?0:role==Role::up?l.up_off:l.down_off;
            CK(cudaMemcpy((char*)w.p+size_t(e)*l.bytes+off,v.data(),v.size(),cudaMemcpyHostToDevice));
        }
        for(Role role:{Role::gate,Role::up,Role::down}) ok &= expert_matrix_test(il,role,w,l,s);
        for(int nt:{1,9,64,128,1152}) ok &= grouped_case(m,il,w,l,s,repeats,nt);
        // Only 32 expert groups in the threshold sweep; weight loading/PCIe excluded.
        if(il==3 || il==11) for(int size:{1,2,4,8,12,16,24,32,64}) ok &= grouped_case(m,il,w,l,s,repeats,size,1);
        if(il==3 || il==11) { l.clamp=0; ok &= grouped_case(m,il,w,l,s,repeats,32,1); }
    }
    return ok;
}
}

int main(int argc,char** argv) {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try {
        select_device(); Model m; std::string err;
        const char* pack=argc>1?argv[1]:"packs/glm53-ud-iq3xxs";
        if(!m.open(pack,err)) throw std::runtime_error(err);
        bool quick=false,dense=true,group=true; int repeats=7;
        for(int i=2;i<argc;++i) { std::string a=argv[i]; if(a=="--quick") quick=true; else if(a=="--dense-only") group=false; else if(a=="--group-only") dense=false; else if(a=="--repeats" && i+1<argc) repeats=std::stoi(argv[++i]); else throw std::runtime_error("unknown argument "+a); }
        if(repeats<3) throw std::runtime_error("at least 3 timing samples required");
        cudaStream_t s; CK(cudaStreamCreate(&s)); bool ok=true;
        ok &= edge_test(m,s);
        if(dense) ok &= dense_test(m,s,repeats,quick);
        if(group) ok &= grouped_test(m,s,repeats,quick);
        CK(cudaStreamDestroy(s)); printf("peak_allocated=%zu B (%.3f GB), %s\n",peak,peak/1e9,ok?"PASS":"FAIL");
        return ok?0:1;
    } catch(const std::exception& e) {fprintf(stderr,"FAIL: %s\n",e.what());return 2;}
}
