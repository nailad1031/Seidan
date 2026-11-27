#include "strata/glm/rank_snapshot.hpp"
#include <filesystem>
#include <iostream>
#include <numeric>
using namespace strata::glm;
void require(bool b) {if(!b)throw std::runtime_error("rank test failed");}
template<class F> void rejects(F f) {bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}require(rejected);}
int main(int argc,char** argv) {
    if(argc!=2)return 2;
    const std::filesystem::path dir=argv[1];std::filesystem::create_directories(dir);
    const auto profile=(dir/"test_profile.bin").string(), metadata=(dir/"test_metadata.json").string();
    std::ofstream(metadata)<<"{}";
    require(rank_sha256({})=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    require(rank_sha256({'a','b','c'})=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    require(rank_sha256(std::vector<uint8_t>(1000000,'a'))=="cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    std::vector<int> moe(42);std::iota(moe.begin(),moe.end(),3);
    auto write=[&](int kind){std::ofstream f(profile,std::ios::binary);auto u=[&](uint32_t x){f.write((const char*)&x,4);};
        u(0x3448454d);u(42);for(int l:moe){u(288);for(int e=0;e<288;++e)u(kind?uint32_t((l==4?287-e:e)%9):0);}};
    auto absent=resolve_rank(moe,45,"",metadata);write(0);auto zero=resolve_rank(moe,45,profile,metadata);
    require(absent->global==zero->global);
    write(1);auto r=resolve_rank(moe,45,profile,metadata);
    for(int n:{0,1,287,288,289,3660,3687,12096}) {
        std::vector<std::pair<int,int>> sel(r->global.begin(),r->global.begin()+n);
        auto counts=r->prefix(sel);require(std::accumulate(counts.begin(),counts.end(),0)==n);
    }
    const auto first=r->global[0];rejects([&]{r->prefix({first,first});});
    rejects([&]{r->prefix({{-1,0}});});rejects([&]{r->prefix({{3,288}});});
    for(int e=0;e<288;++e)if(r->local[3*288+e]==1)rejects([&]{r->prefix({{3,e}});});
    const auto saved=r->global;const auto hash=r->profile_hash;write(0);
    require(r->global==saved && r->profile_hash==hash);
    auto reopened=resolve_rank(moe,45,profile,metadata);require(reopened->profile_hash!=hash);
    {std::ofstream f(profile,std::ios::binary|std::ios::app);f.put('x');}
    rejects([&]{resolve_rank(moe,45,profile,metadata);});
    {std::ofstream f(profile,std::ios::binary);uint32_t x=0x3448454d;f.write((char*)&x,4);}
    rejects([&]{resolve_rank(moe,45,profile,metadata);});
    RankSnapshot tiny;tiny.local.assign(3*288,-1);
    for(int e=0;e<8;++e)for(int l=0;l<3;++l){tiny.global.push_back({l,e});tiny.local[l*288+e]=e;}
    for(size_t n=0;n<=tiny.global.size();++n)tiny.prefix({tiny.global.begin(),tiny.global.begin()+n});
    std::cout<<"rank snapshot PASS: SHA256 vectors, ties/zeros/absent, all small cuts, bounds/duplicates/holes, immutable reopen, malformed MEH4\n";
}
