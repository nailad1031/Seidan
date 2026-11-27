#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::glm {
// Small, portable SHA-256 used on the exact bytes that supply the resolved rank.
inline std::string rank_sha256(const std::vector<uint8_t>& bytes) {
    static constexpr uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    auto rotr=[](uint32_t x,int n){return (x>>n)|(x<<(32-n));};
    std::vector<uint8_t> b=bytes; b.push_back(0x80); while(b.size()%64!=56)b.push_back(0);
    const uint64_t bits=uint64_t(bytes.size())*8;
    for(int i=7;i>=0;--i)b.push_back(uint8_t(bits>>(8*i)));
    uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    for(size_t p=0;p<b.size();p+=64){
        uint32_t w[64]; for(int i=0;i<16;++i)w[i]=(uint32_t(b[p+4*i])<<24)|(uint32_t(b[p+4*i+1])<<16)|(uint32_t(b[p+4*i+2])<<8)|b[p+4*i+3];
        for(int i=16;i<64;++i)w[i]=w[i-16]+(rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3))+w[i-7]+(rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10));
        uint32_t a=h[0],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],z=h[7],v=h[1];
        for(int i=0;i<64;++i){uint32_t t=z+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&f)^(~e&g))+K[i]+w[i];
            uint32_t u=(rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&v)^(a&c)^(v&c));z=g;g=f;f=e;e=d+t;d=c;c=v;v=a;a=t+u;}
        h[0]+=a;h[1]+=v;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=z;
    }
    const char* hex="0123456789abcdef"; std::string out;
    for(auto x:h)for(int i=7;i>=0;--i)out+=hex[(x>>(4*i))&15]; return out;
}
struct RankSnapshot {
    static constexpr const char* version = "glm-rank-chain-v1";
    std::vector<std::pair<int,int>> global;
    std::vector<int32_t> local; // [main layer][288], independent of physical tier slots
    std::string profile_hash, metadata_hash;
    std::vector<int> prefix(const std::vector<std::pair<int,int>>& selected) const {
        std::vector<int> n(local.size()/288), seen(local.size());
        for(auto [l,e]:selected){
            if(l<0 || l>=int(n.size()) || e<0 || e>=288 || local[l*288+e]<0 || seen[l*288+e]++)
                throw std::invalid_argument("rank selection bounds/duplicate");
            ++n[l];
        }
        for(size_t l=0;l<n.size();++l)for(int e=0;e<288;++e)
            if(bool(seen[l*288+e]) != (local[l*288+e]>=0 && local[l*288+e]<n[l]))
                throw std::invalid_argument("rank selection is not a layer prefix");
        return n;
    }
};
inline std::vector<uint8_t> rank_read_bytes(const std::string& path) {
    std::ifstream f(path,std::ios::binary); if(!f)throw std::runtime_error("rank cannot open "+path);
    return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
}
inline std::shared_ptr<const RankSnapshot> resolve_rank(const std::vector<int>& moe,int layers,
                                                       const std::string& profile,const std::string& metadata) {
    auto r=std::make_shared<RankSnapshot>(); r->local.assign(size_t(layers)*288,-1);
    const auto bytes=profile.empty()?std::vector<uint8_t>{}:rank_read_bytes(profile);
    r->profile_hash=rank_sha256(bytes); r->metadata_hash=rank_sha256(rank_read_bytes(metadata));
    size_t at=0; auto read=[&](){if(at+4>bytes.size())throw std::runtime_error("rank truncated MEH4");
        uint32_t x=uint32_t(bytes[at])|(uint32_t(bytes[at+1])<<8)|(uint32_t(bytes[at+2])<<16)|(uint32_t(bytes[at+3])<<24);at+=4;return x;};
    if(!profile.empty() && (read()!=0x3448454d || read()!=moe.size()))throw std::runtime_error("rank MEH4 layer count");
    std::vector<std::pair<double,std::pair<int,int>>> scores;
    for(int l:moe){
        uint32_t counts[288]={}; double total=0;
        if(!profile.empty()) {if(read()!=288)throw std::runtime_error("rank MEH4 expert count");for(auto& c:counts){c=read();total+=c;}}
        for(int e=0;e<288;++e)scores.push_back({total?counts[e]/total:0.0,{l,e}});
    }
    if(at!=bytes.size())throw std::runtime_error("rank MEH4 trailing bytes");
    std::sort(scores.begin(),scores.end(),[](const auto& a,const auto& b){return a.first!=b.first?a.first>b.first:a.second<b.second;});
    std::vector<int> next(layers);
    for(const auto& s:scores){auto [l,e]=s.second;r->global.push_back(s.second);r->local[l*288+e]=next[l]++;}
    return r;
}
}
