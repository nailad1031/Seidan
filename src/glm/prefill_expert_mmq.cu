// GGML MMQ (MIT), using the same pinned checkout/context host as A2.
#include "strata/glm/prefill_expert_mmq.hpp"
#include "strata/glm/prefill_dense_mmq.hpp"
#include "common.cuh"
#include "mmq.cuh"
#include <algorithm>
#include <memory>
#include <stdexcept>

namespace strata::glm {
static_assert(MMQ_ITER_K==256,"Review raw expert K alignment after upstream changes");
namespace {
size_t aligned(size_t n) { return (n+255)&~size_t(255); }
size_t qbytes(int n,int k) { return aligned((size_t(n)*((k+511)/512*512)/128+128)*sizeof(block_q8_1_mmq)); }
void ck(cudaError_t e) { if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e)); }
struct FixedFixupPool final : ggml_cuda_pool {
    void* buffer=nullptr;
    size_t capacity=0;
    bool used=false;
    ~FixedFixupPool() override {if(buffer)cudaFree(buffer);}
    void* alloc(size_t size,size_t* actual) override {
        if(used || size>capacity)throw std::length_error("expert MMQ reserved fixup capacity");
        used=true;*actual=capacity;return buffer;
    }
    void free(void* ptr,size_t) override {if(ptr==buffer)used=false;}
};
__global__ void repack(const block_q8_1* x,const int32_t* ids,block_q8_1_mmq* y,int k,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*k)return;
    const int r=i/k,c=i%k,t=ids?ids[r]:r;
    const auto& b=x[size_t(t)*(k/32)+c/32];
    auto& v=y[size_t(c/128)*n+r];v.qs[c%128]=b.qs[c%32];
    if(c%32==0)v.d4[(c%128)/32]=__low2float(b.ds);
}
__global__ void activate(const float* gu,float* h,int nf,int n,float clamp) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*nf)return;
    const int r=i/nf,k=i%nf;
    float g=gu[size_t(r)*2*nf+k],u=gu[size_t(r)*2*nf+nf+k];
    if(clamp>0){g=fminf(g,clamp);u=fminf(fmaxf(u,-clamp),clamp);}
    h[i]=g/(1.0f+__expf(-g))*u;
}
__global__ void scatter(const float* y,float* out,const int32_t* dst,int k,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*k)out[size_t(dst[i/k])*k+i%k]=y[i];
}
void product(ggml_backend_cuda_context& ctx,int ty,const void* w,const void* q,float* y,int k,int m,int n,cudaStream_t s) {
    const auto t=ggml_type(ty);
    const mmq_args a={static_cast<const char*>(w),t,static_cast<const int*>(q),nullptr,nullptr,y,nullptr,
        k,m,n,k/ggml_blck_size(t),n,m,1,1,0,0,0,1,1,0,0,0,n,n};
    switch(t){
    case GGML_TYPE_IQ2_S:mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx,a,s);break;
    case GGML_TYPE_IQ3_S:mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx,a,s);break;
    case GGML_TYPE_IQ4_XS:mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx,a,s);break;
    default:throw std::invalid_argument("expert MMQ type");
    }
    ck(cudaGetLastError());
}
}
}
#include "s7b_local.cuh"
namespace strata::glm {
bool PrefillExpertMmq::supports(const kernels::NativeExpertLayout& l) noexcept {
    return (l.gu_type==22||l.gu_type==21)&&(l.d_type==21||l.d_type==23)&&
           l.n_embd==4096&&l.n_ff==2048;
}
PrefillExpertMmq::PrefillExpertMmq() {
    int d=0;ck(cudaGetDevice(&d));cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,d));
    if(!PrefillDenseMmq::supports_cc(p.major,p.minor))throw std::runtime_error("expert MMQ requires sm_120");
    ctx_=new ggml_backend_cuda_context(d);
}
PrefillExpertMmq::~PrefillExpertMmq(){delete static_cast<ggml_backend_cuda_context*>(ctx_);}
namespace {
template <class T = ggml_type>
auto mmq_get_config_compat(T type, int j, bool fallback, int cc, int)
    -> decltype(ggml_cuda_mmq_get_config(type, j, fallback, cc, GGML_PREC_Q8)) {
    return ggml_cuda_mmq_get_config(type, j, fallback, cc, GGML_PREC_Q8);
}
template <class T = ggml_type>
auto mmq_get_config_compat(T type, int j, bool fallback, int cc, long)
    -> decltype(ggml_cuda_mmq_get_config(type, j, fallback, cc)) {
    return ggml_cuda_mmq_get_config(type, j, fallback, cc);
}
}
bool PrefillExpertMmq::reserve_workspace(size_t& bytes) {
    auto& ctx=*static_cast<ggml_backend_cuda_context*>(ctx_);
    if(ctx.pools[ctx.device][0])throw std::logic_error("expert MMQ workspace already initialized");
    const auto& device=ggml_cuda_info().devices[ctx.device];
    size_t tile=0;
    for(auto type:{GGML_TYPE_IQ2_S,GGML_TYPE_IQ3_S,GGML_TYPE_IQ4_XS})for(int j=8;j<=128;j+=8) {
        // Both products have 4096 output rows, so launch_mul_mat_q uses fallback=false.
        const auto config=mmq_get_config_compat(type,j,false,device.cc,0);
        if(config.type!=GGML_TYPE_COUNT && config.stream_k)
            tile=std::max(tile,size_t(config.I)*size_t(config.J));
    }
    // A fixup is needed only for block_nums_stream_k.x=nsm. When that value is
    // ntiles_dst instead, the division is exact and upstream allocates no fixup.
    bytes=size_t(device.nsm)*tile*sizeof(float);
    auto pool=std::make_unique<FixedFixupPool>();pool->capacity=bytes;
    const auto result=cudaMalloc(&pool->buffer,bytes);
    if(result==cudaErrorMemoryAllocation){(void)cudaGetLastError();bytes=0;return false;}
    ck(result);
    ctx.pools[ctx.device][0]=std::move(pool);
    return true;
}
void PrefillExpertMmq::run(const kernels::NativeExpertLayout& l,const unsigned long long* ptr,
 const int32_t* starts,int groups,const unsigned long long* dptr,const int32_t* dstart,
 const int32_t* dgroups,const int32_t* tok,const int32_t* dst,const void* xq,void* scratch,
 size_t scratch_bytes,float* out,int contract,void* stream) {
    if(!supports(l)||contract<0||contract>1||groups<0||groups>288||starts[0]!=0)
        throw std::invalid_argument("expert MMQ unsupported contract/type/shape");
    int cap=0;for(int g=0;g<groups;++g){if(starts[g+1]<starts[g])throw std::invalid_argument("expert MMQ group stride");cap=std::max(cap,starts[g+1]-starts[g]);}
    if(!cap)return;
    const int ne=int(l.n_embd),nf=int(l.n_ff),entries=starts[groups];
    auto s=static_cast<cudaStream_t>(stream);auto& ctx=*static_cast<ggml_backend_cuda_context*>(ctx_);
    s7b_local::Probe probe(l,dptr,dstart,dgroups,tok,dst,groups,entries,xq,scratch,out,s);
    auto* p=static_cast<uint8_t*>(scratch);
    const bool hybrid=contract==1&&l.gu_type==22;
    const block_q8_1* native_hq=nullptr;
    float *gu=nullptr,*h=nullptr,*y=nullptr;void *q=nullptr,*hq=nullptr;
    if(hybrid){
        const size_t fa=aligned(size_t(entries)*nf*4);
        if(kernels::native_expert_scratch_bytes(entries,nf)>scratch_bytes||qbytes(cap,nf)+size_t(cap)*ne*4>2*fa)
            throw std::length_error("expert MMQ hybrid workspace");
        kernels::native_expert_iq2_prefill_hq(l,dptr,dstart,dgroups,tok,dst,groups,entries,xq,scratch,stream);
        probe.hybrid_prefix(scratch,entries);
        native_hq=reinterpret_cast<const block_q8_1*>(p+3*fa);
        q=p;y=reinterpret_cast<float*>(p+qbytes(cap,nf));
    } else {
        const size_t need=aligned(size_t(cap)*2*nf*4)+aligned(size_t(cap)*nf*4)+aligned(size_t(cap)*ne*4)+qbytes(cap,ne)+aligned(size_t(cap)*(nf/32)*sizeof(block_q8_1));
        if(need>scratch_bytes)throw std::length_error("expert MMQ workspace");
        gu=reinterpret_cast<float*>(p);p+=aligned(size_t(cap)*2*nf*4);
        h=reinterpret_cast<float*>(p);p+=aligned(size_t(cap)*nf*4);
        y=reinterpret_cast<float*>(p);p+=aligned(size_t(cap)*ne*4);
        q=p;p+=qbytes(cap,ne);hq=p;
    }
    for(int g=0;g<groups;++g){
        const int begin=starts[g],n=starts[g+1]-begin;if(!n)continue;
        const auto* w=reinterpret_cast<const uint8_t*>(ptr[g]);
        if(!hybrid){
            ck(cudaMemsetAsync(q,0,qbytes(cap,ne),s));
            repack<<<(n*ne+255)/256,256,0,s>>>(static_cast<const block_q8_1*>(xq),tok+begin,static_cast<block_q8_1_mmq*>(q),ne,n);ck(cudaGetLastError());
            product(ctx,l.gu_type,w,q,gu,ne,2*nf,n,s);
            activate<<<(n*nf+255)/256,256,0,s>>>(gu,h,nf,n,l.clamp);ck(cudaGetLastError());
            kernels::quantize_q8_1_rows(h,n,nf,hq,s);
        }
        ck(cudaMemsetAsync(q,0,qbytes(cap,hybrid?nf:ne),s));
        const auto* src=hybrid?native_hq+size_t(begin)*(nf/32):static_cast<const block_q8_1*>(hq);
        probe.stages(g,begin,n,gu,h,src,hybrid);
        repack<<<(n*nf+255)/256,256,0,s>>>(src,nullptr,static_cast<block_q8_1_mmq*>(q),nf,n);ck(cudaGetLastError());
        product(ctx,l.d_type,w+l.down_off,q,y,nf,ne,n,s);
        probe.down(g,begin,n,y);
        scatter<<<(n*ne+255)/256,256,0,s>>>(y,out,dst+begin,ne,n);ck(cudaGetLastError());
    }
    probe.restore(out);
}
}
