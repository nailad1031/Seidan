// Untimed, explicit environment opt-in. Restore native parts after each call so
// all subsequent layers keep the same OFF input and selected routing.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>
namespace strata::glm::s7b_local {
template<class T> std::vector<T> host(const T* p,size_t n,cudaStream_t s) {
    std::vector<T> v(n);ck(cudaMemcpyAsync(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost,s));ck(cudaStreamSynchronize(s));return v;
}
struct Probe {
    std::ofstream csv;
    std::vector<float> gate,up,h,parts;
    std::vector<uint8_t> hq;
    std::vector<int32_t> dst;
    const kernels::NativeExpertLayout& l;
    cudaStream_t stream;
    bool active=false;
    Probe(const kernels::NativeExpertLayout& layout,const unsigned long long* ptr,const int32_t* start,
          const int32_t* ng,const int32_t* tok,const int32_t* dest,int groups,int entries,const void* xq,
          void* scratch,float* out,cudaStream_t s):l(layout),stream(s) {
        const char* root=std::getenv("S7B_LOCAL_DIR");if(!root||!root[0])return;
        active=true;static int call=0;const auto base=std::filesystem::path(root)/std::to_string(call++);
        std::filesystem::create_directories(base);
        csv.open(base/"stages.csv");csv.precision(17);
        csv<<"group,gu_type,down_type,N,K,stage,count,error_squared,reference_squared,max_abs,nonfinite\n";
        kernels::native_expert_grouped(l,ptr,start,ng,dest,tok,groups,entries,xq,scratch,out,s);
        const size_t count=size_t(entries)*l.n_ff,fa=aligned(count*4);
        const auto* p=static_cast<const uint8_t*>(scratch);
        gate=host(reinterpret_cast<const float*>(p),count,s);up=host(reinterpret_cast<const float*>(p+fa),count,s);
        h=host(reinterpret_cast<const float*>(p+2*fa),count,s);
        hq=host(p+3*fa,size_t(entries)*(l.n_ff/32)*sizeof(block_q8_1),s);
        parts=host(out,size_t(entries)*l.n_embd,s);dst=host(dest,size_t(entries),s);
        // Native q8 and grouping form an exact replay input; no weights are copied.
        const auto q=host(static_cast<const uint8_t*>(xq),size_t(entries/8)*(l.n_embd/32)*sizeof(block_q8_1),s);
        std::ofstream f(base/"xn-native-q8.bin",std::ios::binary);f.write(reinterpret_cast<const char*>(q.data()),q.size());
        const auto ids=host(tok,size_t(entries),s);std::ofstream t(base/"token-dst.tsv");
        for(int i=0;i<entries;++i)t<<ids[i]<<'\t'<<dst[i]<<'\n';
    }
    template<class F> void metric(int group,int n,int k,const char* stage,size_t count,F values) {
        if(!active)return;double ee=0,bb=0,mx=0;size_t bad=0;
        for(size_t i=0;i<count;++i){const auto v=values(i);const double a=v.first,b=v.second;
            if(!std::isfinite(a)||!std::isfinite(b)){++bad;continue;}const double d=a-b;ee+=d*d;bb+=b*b;mx=std::max(mx,std::abs(d));}
        csv<<group<<','<<l.gu_type<<','<<l.d_type<<','<<n<<','<<k<<','<<stage<<','<<count<<','<<ee<<','<<bb<<','<<mx<<','<<bad<<'\n';
        if(bad)throw std::runtime_error("S7b local nonfinite");
    }
    void hybrid_prefix(const void* scratch,int entries) {
        if(!active)return;const size_t count=size_t(entries)*l.n_ff,fa=aligned(count*4);
        const auto* p=static_cast<const uint8_t*>(scratch);
        const auto a=host(reinterpret_cast<const float*>(p),count,stream),b=host(reinterpret_cast<const float*>(p+fa),count,stream),c=host(reinterpret_cast<const float*>(p+2*fa),count,stream);
        metric(-1,entries,int(l.n_embd),"gate",count,[&](size_t i){return std::make_pair(a[i],gate[i]);});
        metric(-1,entries,int(l.n_embd),"up",count,[&](size_t i){return std::make_pair(b[i],up[i]);});
        metric(-1,entries,int(l.n_ff),"swiglu",count,[&](size_t i){return std::make_pair(c[i],h[i]);});
    }
    void stages(int g,int begin,int n,const float* gu,const float* hv,const block_q8_1* qv,bool hybrid) {
        if(!active)return;const int nf=int(l.n_ff);const size_t size=size_t(n)*nf,offset=size_t(begin)*nf;
        if(!hybrid){
            const auto a=host(gu,size*2,stream),b=host(hv,size,stream);
            metric(g,n,int(l.n_embd),"gate",size,[&](size_t i){return std::make_pair(a[(i/nf)*2*nf+i%nf],gate[offset+i]);});
            metric(g,n,int(l.n_embd),"up",size,[&](size_t i){return std::make_pair(a[(i/nf)*2*nf+nf+i%nf],up[offset+i]);});
            metric(g,n,nf,"swiglu",size,[&](size_t i){return std::make_pair(b[i],h[offset+i]);});
        }
        const auto a=host(reinterpret_cast<const uint8_t*>(qv),size/32*sizeof(block_q8_1),stream);
        const auto* aq=reinterpret_cast<const block_q8_1*>(a.data());const auto* bq=reinterpret_cast<const block_q8_1*>(hq.data());
        metric(g,n,nf,"hq_dequant",size,[&](size_t i){return std::make_pair(aq[i/32].qs[i%32]*__low2float(aq[i/32].ds),bq[(offset+i)/32].qs[(offset+i)%32]*__low2float(bq[(offset+i)/32].ds));});
    }
    void down(int g,int begin,int n,const float* y) {
        if(!active)return;const int ne=int(l.n_embd);const auto a=host(y,size_t(n)*ne,stream);
        metric(g,n,int(l.n_ff),"down",a.size(),[&](size_t i){return std::make_pair(a[i],parts[size_t(dst[begin+i/ne])*ne+i%ne]);});
    }
    void restore(float* out){if(active){ck(cudaMemcpyAsync(out,parts.data(),parts.size()*4,cudaMemcpyHostToDevice,stream));ck(cudaStreamSynchronize(stream));}}
};
}
