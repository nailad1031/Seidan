// CPU-only reader for one public MLA projection capture. No CUDA, model, or arena dependency.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
uint32_t bits(float x) { uint32_t u;std::memcpy(&u,&x,4);return u; }
uint32_t ordered(float x) { const auto u=bits(x);return u&0x80000000u?~u:u|0x80000000u; }
int signed_byte(uint8_t x) { return x<128?int(x):int(x)-256; }
float half(const uint8_t* p) {
    const uint16_t u=uint16_t(p[0])|(uint16_t(p[1])<<8);
    const int e=(u>>10)&31,m=u&1023;
    if(e==31)throw std::runtime_error("non-finite captured half scale");
    const double v=e?std::ldexp(1.0+double(m)/1024,e-15):std::ldexp(double(m),-24);
    return float(u&0x8000?-v:v);
}
// Volatile stores make the non-contracted model explicitly round both operations to F32.
float add(float a,float b) { volatile float v=a+b;return v; }
float multiply(float a,float b) { volatile float v=a*b;return v; }
float lane_sum(std::array<float,32> a) {
    for(int offset=16;offset;offset>>=1) {
        const auto previous=a;
        for(int lane=0;lane<32;++lane)a[lane]=add(previous[lane],previous[lane^offset]);
    }
    return a[0]; // exactly the source warp_sum XOR order
}
struct Stats {
    uint64_t n=0,different=0,max_ulp=0;
    double max_abs=0,max_rel=0,squared=0,worst_got=0,worst_expected=0;
    size_t worst=0;
    void take(float got,double expected,size_t index) {
        if(!std::isfinite(got)||!std::isfinite(expected))throw std::runtime_error("non-finite comparison");
        ++n;const float rounded=float(expected);
        different+=bits(got)!=bits(rounded);
        const uint64_t a=ordered(got),b=ordered(rounded);
        max_ulp=std::max(max_ulp,a>b?a-b:b-a);
        const double delta=std::fabs(double(got)-expected);
        squared+=delta*delta;
        max_rel=std::max(max_rel,delta/std::max(std::fabs(expected),1e-30));
        if(n==1 || delta>max_abs){max_abs=delta;worst=index;worst_got=got;worst_expected=expected;}
    }
    void print(const char* name,int rows) const {
        std::printf("\"%s\":{\"elements\":%llu,\"bit_mismatches_vs_rounded_expected\":%llu,"
            "\"max_abs\":%.17g,\"max_rel_floor_1e_30\":%.17g,\"rmse\":%.17g,\"max_ulp\":%llu,"
            "\"worst\":{\"token\":%zu,\"head\":%zu,\"row\":%zu,\"got\":%.17g,\"expected\":%.17g}}",
            name,(unsigned long long)n,(unsigned long long)different,max_abs,max_rel,
            n?std::sqrt(squared/double(n)):0,(unsigned long long)max_ulp,
            worst/(64*rows),(worst/rows)%64,worst%rows,worst_got,worst_expected);
    }
};
template<class T> std::vector<T> read(std::ifstream& f,size_t n) {
    std::vector<T> v(n);
    if(!f.read(reinterpret_cast<char*>(v.data()),std::streamsize(n*sizeof(T))))
        throw std::runtime_error("truncated capture section");
    return v;
}
void finite(const std::vector<float>& v) {
    for(float x:v)if(!std::isfinite(x))throw std::runtime_error("non-finite F32 capture section");
}
}

int main(int argc,char** argv) {
    try {
        if(argc<2 || argc>3)throw std::runtime_error("usage: mla-projection-probe <public capture> [oracle tokens1..64; default4]");
        int tokens=4;
        if(argc==3) {
            char* end=nullptr;const long t=std::strtol(argv[2],&end,10);
            if(!*argv[2] || *end || t<1 || t>64)throw std::runtime_error("oracle tokens must be1..64");
            tokens=int(t);
        }
        const uint32_t endian=1;
        if(*reinterpret_cast<const uint8_t*>(&endian)!=1 || sizeof(float)!=4 || !std::numeric_limits<float>::is_iec559)
            throw std::runtime_error("reader requires little-endian IEEE F32");
        std::ifstream file(argv[1],std::ios::binary|std::ios::ate);
        if(!file)throw std::runtime_error("cannot open supplied capture");
        const std::streamoff length=file.tellg();
        if(length<72 || length>std::streamoff(64ull<<20))throw std::runtime_error("capture length outside bounds");
        file.seekg(0);
        char magic[8]={};
        uint32_t h[16]={};
        if(!file.read(magic,8) || std::memcmp(magic,"MLACAP1\0",8) ||
           !file.read(reinterpret_cast<char*>(h),sizeof(h)))
            throw std::runtime_error("invalid capture header");
        if(h[0]!=1 || h[1]>1 || h[2]>=128 || h[3]<64 || h[3]>2048 || h[4]!=64 || h[5]!=64 ||
           h[6]!=(h[1]?256u:512u) || h[7]!=(h[1]?512u:256u) || h[8]>1 ||
           h[11]!=8 || h[12]!=8 || h[13] || h[14] || h[15])
            throw std::runtime_error("unsupported capture geometry/version/flags");
        const uint64_t pos=uint64_t(h[9])|(uint64_t(h[10])<<32);
        if(pos>131072)throw std::runtime_error("capture position outside bounds");
        const int rows=int(h[6]),cols=int(h[7]),blocks=cols/32;
        const size_t in=size_t(64)*64*cols,out=size_t(64)*64*rows;
        const size_t pb=size_t(64)*64*blocks*36,wb=size_t(64)*rows*blocks*34;
        const size_t qb=h[8]?pb:in*4;
        const size_t expected=72+in*8+pb+wb+out*12+qb;
        if(length!=std::streamoff(expected))throw std::runtime_error("capture size does not exactly match header");
        auto input=read<float>(file,in),rounded=read<float>(file,in);
        auto packed=read<uint8_t>(file,pb),weights=read<uint8_t>(file,wb);
        auto reference=read<float>(file,out),candidate=read<float>(file,out),actual=read<float>(file,out);
        auto actual_quantized=read<uint8_t>(file,qb);
        finite(input);finite(rounded);finite(reference);finite(candidate);finite(actual);
        std::vector<float> ds(wb/34),dx(pb/36);
        for(size_t b=0;b<ds.size();++b)ds[b]=half(weights.data()+34*b);
        for(size_t b=0;b<dx.size();++b)dx[b]=half(packed.data()+36*b);
        uint64_t packing_bits=0,packing_values=0,negative_zero_only=0,bad_padding=0,bad_byte=0,bad_scale=0,quantized_bytes=0;
        for(size_t b=0;b<dx.size();++b) {
            const auto* p=packed.data()+36*b;
            bad_padding+=p[2]!=0 || p[3]!=0;bad_scale+=dx[b]<0;
            const size_t head=b/(64*blocks),token=(b/blocks)%64,block=b%blocks;
            for(int j=0;j<32;++j) {
                const int q=signed_byte(p[4+j]);bad_byte+=q==-128;
                const float reconstructed=multiply(float(q),dx[b]);
                const float r=rounded[(token*64+head)*cols+block*32+j];
                if(bits(reconstructed)!=bits(r)) {
                    ++packing_bits;
                    if(reconstructed==0 && r==0)++negative_zero_only;
                    else ++packing_values;
                }
            }
        }
        const auto* expected_quantized=h[8]?packed.data():reinterpret_cast<const uint8_t*>(rounded.data());
        for(size_t i=0;i<qb;++i)quantized_bytes+=actual_quantized[i]!=expected_quantized[i];
        Stats pair,dispatch,ref_oracle,cand_oracle,cand_fma,cand_separate,ref_fma,ref_separate;
        std::array<double,64> per_head{};
        for(size_t i=0;i<out;++i) {
            pair.take(candidate[i],reference[i],i);
            dispatch.take(actual[i],h[8]?candidate[i]:reference[i],i);
            const size_t head=(i/rows)%64;
            per_head[head]=std::max(per_head[head],std::fabs(double(candidate[i])-reference[i]));
        }
        // FP64 oracle accumulates exact signed-byte block dots and dequantized half scales.
        // Separate/FMA scalar models reproduce each source's FP32 association, not a guessed tolerance.
        for(int t=0;t<tokens;++t)for(int head=0;head<64;++head)for(int row=0;row<rows;++row) {
            double oracle=0;float mma_fma=0,mma_separate=0;
            std::array<float,32> gemv_fma{},gemv_separate{};
            for(int b=0;b<blocks;++b) {
                const size_t wi=(size_t(head)*rows+row)*blocks+b;
                const size_t xi=(size_t(head)*64+t)*blocks+b;
                const auto* w=weights.data()+wi*34;
                const auto* x=packed.data()+xi*36;
                int dot=0;
                for(int lane=0;lane<32;++lane) {
                    const int wq=signed_byte(w[2+lane]),xq=signed_byte(x[4+lane]);
                    dot+=wq*xq;
                    const float wf=multiply(ds[wi],float(wq));
                    const float xf=rounded[(size_t(t)*64+head)*cols+b*32+lane];
                    gemv_fma[lane]=std::fma(wf,xf,gemv_fma[lane]);
                    gemv_separate[lane]=add(gemv_separate[lane],multiply(wf,xf));
                }
                oracle+=double(ds[wi])*double(dx[xi])*double(dot);
                const float scale=multiply(ds[wi],dx[xi]);
                mma_fma=std::fma(scale,float(dot),mma_fma);
                mma_separate=add(mma_separate,multiply(scale,float(dot)));
            }
            const size_t i=(size_t(t)*64+head)*rows+row;
            ref_oracle.take(reference[i],oracle,i);cand_oracle.take(candidate[i],oracle,i);
            cand_fma.take(candidate[i],mma_fma,i);cand_separate.take(candidate[i],mma_separate,i);
            ref_fma.take(reference[i],lane_sum(gemv_fma),i);ref_separate.take(reference[i],lane_sum(gemv_separate),i);
        }
        const bool contract_ok=!packing_values && !bad_padding && !bad_byte && !bad_scale && !quantized_bytes && !dispatch.different;
        std::printf("{\"version\":1,\"role\":\"%s\",\"layer\":%u,\"position\":%llu,\"actual_T\":%u,"
            "\"window_T\":64,\"oracle_tokens\":%d,\"heads\":64,\"rows\":%d,\"cols\":%d,"
            "\"normal_dispatch\":\"%s\",\"capture_bytes\":%zu,"
            "\"packing\":{\"bit_mismatches\":%llu,\"nonzero_value_mismatches\":%llu,\"signed_zero_only\":%llu,"
            "\"bad_padding_blocks\":%llu,\"negative_scale_blocks\":%llu,\"minus128_bytes\":%llu},"
            "\"actual_quantized_byte_mismatches\":%llu,\"local_contract_checks_pass\":%s,",
            h[1]?"value":"key",h[2],(unsigned long long)pos,h[3],tokens,rows,cols,h[8]?"gemm":"gemv",expected,
            (unsigned long long)packing_bits,(unsigned long long)packing_values,(unsigned long long)negative_zero_only,
            (unsigned long long)bad_padding,(unsigned long long)bad_scale,(unsigned long long)bad_byte,
            (unsigned long long)quantized_bytes,contract_ok?"true":"false");
        pair.print("reference_candidate_all64",rows);std::printf(",");
        dispatch.print("actual_dispatch_all64",rows);std::printf(",");
        ref_oracle.print("reference_vs_fp64",rows);std::printf(",");
        cand_oracle.print("candidate_vs_fp64",rows);std::printf(",");
        cand_fma.print("candidate_vs_block_fma",rows);std::printf(",");
        cand_separate.print("candidate_vs_block_separate",rows);std::printf(",");
        ref_fma.print("reference_vs_lane_fma",rows);std::printf(",");
        ref_separate.print("reference_vs_lane_separate",rows);
        std::printf(",\"per_head_candidate_reference_max_abs_all64\":[");
        for(size_t h0=0;h0<per_head.size();++h0)std::printf("%s%.17g",h0?",":"",per_head[h0]);
        std::printf("]}\n");
        return contract_ok?0:3; // 0 is local consistency only, never a final-logit tolerance or adoption pass
    } catch(const std::exception& failure) {
        std::fprintf(stderr,"MLA projection probe: %s\n",failure.what());return 2;
    }
}