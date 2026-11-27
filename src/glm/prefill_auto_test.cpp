// CPU only: exercise the production selector through the resident Sequence with a fake engine.
#include "strata/glm/prefill_auto.hpp"
#include "serve_protocol.hpp"
#include <iostream>
#include <cstring>

using namespace strata::glm;
using namespace strata::glm::serve;
namespace {
void require(bool ok,const char* message) {if(!ok)throw std::runtime_error(message);}
struct Stats {int expert_hits=0,expert_v100=0,expert_loads=0,expert_cpu=0;};
struct Fake {
    std::vector<int32_t> fed;
    std::vector<int> batches;
    std::vector<float> last;
    int prompt_calls=0;
    int64_t position() const {return int64_t(fed.size());}
    void reset(){fed.clear();}
    bool forward(const int32_t* ids,int n,std::vector<float>& logits,Stats*,std::string&) {
        batches.push_back(n);fed.insert(fed.end(),ids,ids+n);
        logits={-1.0f,1.0f,-2.0f};last=logits;return true;
    }
};
using Seq=Sequence<Fake,Stats>;
Request request(size_t n) {Request r;r.max_new=1;r.ids.assign(n,1);r.sampling.temperature=0;return r;}
const PrefillAutoResources ready{4,2048,128,true,true};
void admission() {
    auto route=[](int threshold,size_t n,bool image=false,PrefillAutoResources r=ready){return select_prefill_auto(threshold,n,image,r);};
    for(size_t n:{size_t(0),size_t(1),size_t(512),size_t(4095),size_t(4096),size_t(16384)})
        require(!route(0,n).enabled,"OFF never activates");
    require(!route(4096,4095).enabled && route(4096,4096).enabled,"threshold boundary");
    require(!route(2560,2559).enabled && route(2560,2560).enabled && route(2560,2561).enabled,"M4 recommended boundary");
    require(route(4096,4096).enabled && !route(4096,4097).enabled && !route(4096,4098).enabled &&
            !route(4096,4099).enabled && !route(4096,4100).enabled && route(4096,4101).enabled,"G4 tail admission");
    require(!route(1,2048).enabled && route(1,2053).enabled,"multi-chunk requirement");
    require(!route(4096,8192,true).enabled,"images are baseline");
    for(int g:{0,1,2,3,8}){auto r=ready;r.group=g;require(!route(4096,8192,false,r).enabled,"no reduced G4");}
    auto r=ready;r.group_ready=false;require(!route(4096,8192,false,r).enabled,"ring/config fallback");
    r=ready;r.mmq_ready=false;require(!route(4096,8192,false,r).enabled,"MMQ fallback disables whole stack");
    for(int batch:{0,3,63,4096}){r=ready;r.max_batch=batch;require(!route(4096,8192,false,r).enabled,"bad batch fallback");}
    r=ready;r.batch_prefetch_t=4096;require(!route(4096,8192,false,r).enabled,"prefetch admission");
}
void protocol() {
    std::atomic<bool> stop{false};
    auto pp=[](size_t,size_t){};auto emit=[](int32_t){};
    Fake f;
    Seq::PromptStep prompt=[&](const Request& req,size_t begin,std::vector<float>& logits,Stats& st,
                               std::string& err,const std::atomic<bool>&,const std::function<void(size_t,size_t)>& progress) {
        ++f.prompt_calls;
        bool ok=f.forward(req.ids.data()+begin,int(req.ids.size()-begin),logits,&st,err);
        progress(req.ids.size()-begin,req.ids.size()-begin);return ok;
    };
    Seq q(f,32768,2048,{}, {},prompt);
    std::vector<size_t> suffixes;
    std::vector<bool> inherited;
    std::vector<PrefillAutoDecision> routes;
    q.text_prompt_policy=[&](const Request& req,size_t reused,bool approximate){
        suffixes.push_back(req.ids.size()-reused);
        inherited.push_back(approximate);
        routes.push_back(select_prefill_auto(4096,suffixes.back(),!req.vision_path.empty(),ready));
        const bool on=routes.back().enabled;
        return TextPromptRoute{on,on};
    };
    auto r=q.run(request(4095),stop,pp,emit);
    require(r.reused==0 && f.prompt_calls==0 && f.batches==std::vector<int>({2048,2047}),"short cold is unchanged G0");
    r=q.run(request(4096),stop,pp,emit);
    require(r.reused==4095 && suffixes.back()==1 && !routes.back().enabled && f.batches.back()==1,"threshold uses new tokens");
    r=q.run(request(8192),stop,pp,emit);
    require(r.reused==4096 && suffixes.back()==4096 && routes.back().enabled && f.prompt_calls==1,"large reused suffix ON");
    r=q.run(request(8192),stop,pp,emit);
    require(r.reused==8192 && suffixes.back()==0 && !routes.back().enabled && f.prompt_calls==1,"ON-derived exact prefix retains all state");
    r=q.run(request(8193),stop,pp,emit);
    require(r.reused==8192 && suffixes.back()==1 && !routes.back().enabled && f.batches.back()==1,"ON-derived prefix reuses all state and forwards only the short G0 suffix");
    require(inherited.back(),"short G0 suffix preserves ON provenance");
    auto divergent=request(4096);divergent.ids[0]=2;
    r=q.run(divergent,stop,pp,emit);
    require(r.reused==0 && !inherited.back() && routes.back().enabled && f.prompt_calls==2,"divergence re-evaluates full prompt");
    // Cancellation after a successful callback retains its prefix provenance until an ordinary sequence reset.
    q.text_prompt_policy=[&](const Request&,size_t,bool){return TextPromptRoute{true,true};};
    auto cancelled=request(8192);cancelled.ids[0]=2;
    auto cr=q.run(cancelled,stop,[&](size_t,size_t){stop.store(true);},emit);
    require(cr.finish=="cancel","cancel during prompt");
    stop.store(false);
    bool cancelled_prefix_on=false;
    q.text_prompt_policy=[&](const Request&,size_t,bool approximate){
        cancelled_prefix_on=approximate;return TextPromptRoute{false,false};
    };
    r=q.run(cancelled,stop,pp,emit);
    require(r.reused==8192 && cancelled_prefix_on,"completed ON prompt remains reusable after cancel before generation");
    // An image still uses its existing callback, even though automatic text admission rejects it.
    bool image_prefix_on=true;
    q.text_prompt_policy=[&](const Request& req,size_t reused,bool approximate){
        image_prefix_on=approximate;
        const bool on=select_prefill_auto(4096,req.ids.size()-reused,!req.vision_path.empty(),ready).enabled;
        return TextPromptRoute{on,on};
    };
    auto image=request(512);image.vision_path="fake-image";const int before=f.prompt_calls;
    r=q.run(image,stop,pp,emit);
    require(r.reused==0 && !image_prefix_on && f.prompt_calls==before+1,"image resets ON provenance and retains image callback");
    r=q.run(request(512),stop,pp,emit);require(r.reused==0,"text after image resets");
    // With auto OFF, and on a fresh short request with auto ON, the old forward call sequence and bits agree.
    for(int threshold:{0,4096}) {
        Fake a,b;Seq old(a,32768,2048,{}),now(b,32768,2048,{});
        now.text_prompt_policy=[&](const Request& req,size_t reused,bool){
            const bool on=select_prefill_auto(threshold,req.ids.size()-reused,false,ready).enabled;
            return TextPromptRoute{on,on};
        };
        const std::vector<size_t> lengths=threshold==0 ? std::vector<size_t>{512,513,520,8192,8193} :
                                                       std::vector<size_t>{512,513,520};
        for(size_t n:lengths) {
            auto x=old.run(request(n),stop,pp,emit),y=now.run(request(n),stop,pp,emit);
            require(x.reused==y.reused && a.batches==b.batches && a.fed==b.fed &&
                    a.last.size()==b.last.size() && std::memcmp(a.last.data(),b.last.data(),a.last.size()*sizeof(float))==0,
                    "OFF/short preserve host forwards and fake logits bits");
        }
    }
    {
        Fake failed;bool cancel=true;size_t seen_reused=999;bool seen_approximate=true;
        Seq::PromptStep callback=[&](const Request& req,size_t begin,std::vector<float>& logits,Stats& st,
            std::string& err,const std::atomic<bool>&,const std::function<void(size_t,size_t)>&) {
            failed.forward(req.ids.data()+begin,int(req.ids.size()-begin),logits,&st,err);
            if(cancel){stop.store(true);err="prompt canceled";return false;}return true;
        };
        Seq s(failed,32768,2048,{}, {},callback);
        s.text_prompt_policy=[&](const Request&,size_t reused,bool approximate){
            seen_reused=reused;seen_approximate=approximate;return TextPromptRoute{true,true};
        };
        auto c=s.run(request(8192),stop,pp,emit);
        require(c.finish=="cancel" && failed.position()==0,"failed/cancelled group clears prefix");
        cancel=false;stop.store(false);s.run(request(8192),stop,pp,emit);
        require(seen_reused==0 && !seen_approximate,"cancelled provenance cannot leak");
    }
    {
        Fake mf;int decisions=0,mtp_calls=0;bool mtp_prefix_on=false;
        Seq::PromptStep prompt_mtp=[&](const Request& req,size_t begin,std::vector<float>& logits,Stats& st,
            std::string& err,const std::atomic<bool>&,const std::function<void(size_t,size_t)>&) {
            return mf.forward(req.ids.data()+begin,int(req.ids.size()-begin),logits,&st,err);
        };
        Seq::MtpStep mtp=[&](int32_t token,std::vector<int32_t>& em,std::vector<float>& logits,Stats& st,
                            std::string& err,int budget){
            require(budget>0,"MTP budget");++mtp_calls;em={1};return mf.forward(&token,1,logits,&st,err);
        };
        Seq s(mf,32768,2048,{},mtp,prompt_mtp);
        s.text_prompt_policy=[&](const Request& req,size_t reused,bool approximate){
            mtp_prefix_on=approximate;
            ++decisions;const bool on=select_prefill_auto(2560,req.ids.size()-reused,false,ready).enabled;
            return TextPromptRoute{on,on};
        };
        auto req=request(8192);req.max_new=3;auto m=s.run(req,stop,pp,emit);
        require(m.generated==3 && mtp_calls==2 && decisions==1,"MTP keeps its decode callback; policy only once per request");
        req=request(8195);auto follow=s.run(req,stop,pp,emit);
        require(follow.reused==8194 && mtp_prefix_on && decisions==2 && mf.batches.back()==1,"MTP-derived ON prefix survives a one-token G0 follow-up");
    }
}
}
int main(){try{admission();protocol();std::cout<<"prefill auto host tests passed\n";return 0;}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
