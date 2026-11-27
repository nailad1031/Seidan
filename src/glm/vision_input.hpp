// Private pipe image embeddings. GPI1 contains prompt IDs, sorted image positions and F32 rows.
#pragma once
#include "strata/glm/engine.hpp"
#include <filesystem>
#include <fstream>
#include <array>
#include <stdexcept>
#include <algorithm>
#include <new>
namespace strata::glm::serve {
// GLMNEXT-26 W91-IMGCAP: the limit of an image prompt is the context, not a byte count.  An image row is one prompt
// position, so a prompt of at most `context` ids carries at most `context` rows (h[3] <= h[2] == ids.size()):
// 262144 -> 4 GiB of rows + 2 MiB.  (Before: a fixed 512 MiB = about 32,700 image tokens.)
inline uint64_t gpi1_max_bytes(uint64_t context) { return 32+context*4+context*(4+4096*4ull); }
// One std::istream::read per <= 256 MiB: a multi-GiB row block is not handed to the CRT in a single call.
inline void gpi1_read(std::ifstream& f,char* p,uint64_t n) {
    constexpr uint64_t step=256ull<<20;
    while(n && f){const uint64_t k=(std::min)(n,step);f.read(p,std::streamsize(k));p+=k;n-=k;}
}
inline ImageEmbeddings load_image_input(const std::string& filename,const std::vector<int32_t>& ids,uint64_t context) {
    std::ifstream f(std::filesystem::u8path(filename),std::ios::binary|std::ios::ate);
    if(!f)throw std::invalid_argument("cannot open image embedding input");
    const auto bytes=f.tellg();f.seekg(0);
    std::array<uint32_t,8> h{};f.read((char*)h.data(),sizeof(h));
    if(!f || h[0]!=0x31495047u || h[1]!=1 || h[2]!=ids.size() || !h[3] || h[3]>h[2] || h[4]!=4096 || h[5] || h[6] || h[7])
        throw std::invalid_argument("invalid GPI1 image header");
    if(uint64_t(h[2])>context)throw std::invalid_argument("image input exceeds the context");
    const uint64_t expected=sizeof(h)+uint64_t(h[2])*4+uint64_t(h[3])*(4+4096*4);
    if(expected>gpi1_max_bytes(context) || bytes<0 || uint64_t(bytes)!=expected)throw std::invalid_argument("invalid image input size");
    std::vector<int32_t> stored(h[2]);gpi1_read(f,(char*)stored.data(),uint64_t(stored.size())*4);
    if(!f || stored!=ids)throw std::invalid_argument("image input does not match prompt token IDs");
    ImageEmbeddings out;
    try {out.positions.resize(h[3]);out.rows.resize(size_t(h[3])*4096);}
    catch(const std::bad_alloc&) {throw std::runtime_error("cannot allocate image embeddings ("+std::to_string((uint64_t(h[3])*16384)>>20)+" MiB)");}
    gpi1_read(f,(char*)out.positions.data(),uint64_t(out.positions.size())*4);
    gpi1_read(f,(char*)out.rows.data(),uint64_t(out.rows.size())*4);
    if(!f)throw std::invalid_argument("truncated image embeddings");
    return out;
}
// W93 (W92 S1): callers without a context (private probes under design/analysis, e.g. tf94g.cpp): the prompt itself
// is the limit.  Not used by serve.cpp.
inline ImageEmbeddings load_image_input(const std::string& filename,const std::vector<int32_t>& ids) {
    return load_image_input(filename,ids,uint64_t(ids.size()));
}
} // namespace strata::glm::serve
