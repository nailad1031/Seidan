#include "serve_protocol.hpp"
#include <iostream>
#include <map>
#include <limits>
using namespace strata::glm::serve;
void check(bool b,const char* msg) { if(!b) throw std::runtime_error(msg); }
struct Stats { int expert_hits=0,expert_v100=0,expert_loads=0,expert_cpu=0,drafted=0,accepted=0; };
struct Fake {
    std::vector<int32_t> fed;int drafted=0,accepted=0;
    std::vector<float> output={-100,100,-100};
    void reset(){fed.clear();drafted=accepted=0;}
    int64_t position()const{return int64_t(fed.size());}
    bool forward(const int32_t* t,int n,std::vector<float>& logits,Stats*,std::string&) {
        fed.insert(fed.end(),t,t+n);logits=output;return true;
    }
};
void empirical(const Distribution& p,const Distribution& q,int label) {
    constexpr int trials=300000;
    std::map<int32_t,int> observed;
    uint64_t counter=0;int accepts=0;
    for(int n=0;n<trials;++n) {
        const int32_t d=q.draw(uniform(713+label,counter++));
        auto v=resolve_draft(p,q,d,713+label,counter);
        ++observed[v.token];accepts+=v.accepted;
    }
    double tv=0,chi=0;
    for(size_t i=0;i<p.ids.size();++i) {
        const double expected=trials*p.probabilities[i], delta=observed[p.ids[i]]-expected;
        tv+=std::abs(delta)/trials/2;
        if(expected>=5) chi+=delta*delta/expected;
    }
    for(auto [id,n]:observed) check(p.probability(id)>0,"output outside p support");
    check(tv<0.009 && chi<60,"empirical law differs from p");
    std::cout<<"case="<<label<<" n="<<trials<<" tv="<<tv<<" chi2="<<chi<<" acceptance="<<double(accepts)/trials<<"\n";
}
int main() {
try {
    std::vector<float> logits={2.1f,1.7f,0.9f,0.4f,-0.2f,-2.f};
    Sampling s;s.seed=819;s.top_k=6;
    int label=0;
    for(float t:{0.3f,0.6f,1.5f}) for(int k:{1,3,20,0,80}) for(float tp:{0.6f,0.95f,1.f}) for(float mp:{0.f,0.2f,0.8f}) {
        s.temperature=t;s.top_k=k;s.top_p=tp;s.min_p=mp;
        const auto p=distribution(logits.data(),logits.size(),s);
        for(uint64_t i=0;i<1000;++i) check(sample(logits,{},s,i)==p.draw(uniform(s.seed,i)),"original sampler law mismatch");
        if(k==3 && tp==0.95f && mp==0.f) empirical(p,{{0},{1}},label++);
    }
    empirical({{0,1,2},{0.1,0.6,0.3}},{{0,1,2},{0.5,0.2,0.3}},label++);
    empirical({{0,1,2},{0.1,0.6,0.3}},{{3},{1}},label++);
    empirical({{0,1,2},{0.1,0.6,0.3}},{{0,1,2},{0.1,0.6,0.3}},label++);
    // Exercise partial_sort with k smaller than the vocabulary, ties and the cap at 64.
    std::vector<float> wider(100);
    for(size_t i=0;i<wider.size();++i)wider[i]=float(int((i*37)%31)-15)*0.13f;
    int wider_draws=0;
    for(float t:{0.3f,0.6f,1.5f})for(int k:{1,20,64,0,80})for(float tp:{0.6f,0.95f,1.f})for(float mp:{0.f,0.2f,0.8f}) {
        s.temperature=t;s.top_k=k;s.top_p=tp;s.min_p=mp;
        auto p=distribution(wider.data(),wider.size(),s);
        for(uint64_t i=0;i<500;++i){check(sample(wider,{},s,i)==p.draw(uniform(s.seed,i)),"wide partial_sort law");++wider_draws;}
    }
    s={};s.seed=19;s.temperature=0;s.top_k=20;
    check(distribution(wider.data(),wider.size(),s).draw(0.9)==sample(wider,{},s,0),"zero temperature law and ties");
    std::vector<float> full(154880);
    for(size_t i=0;i<full.size();++i)full[i]=float(int((i*71)%101)-50)*0.07f;
    s.temperature=0.6f;s.top_p=0.95f;
    auto fullp=distribution(full.data(),full.size(),s);
    for(uint64_t i=0;i<64;++i)check(sample(full,{},s,i)==fullp.draw(uniform(s.seed,i)),"full vocabulary top20 law");
    std::cout<<"wide partial_sort draws="<<wider_draws<<" full vocabulary draws=64 zero temperature PASS\n";
    int overflow_draws=0;
    for(int shape=0;shape<2;++shape) {
        const float big=std::numeric_limits<float>::max();
        std::vector<float> extreme=shape==0?std::vector<float>{10,9.8f,9.6f}:std::vector<float>{big*0.5f,big*0.3f,big*0.1f};
        s.temperature=shape==0?std::numeric_limits<float>::min():0.3f;
        for(int k:{1,2,3})for(float tp:{0.6f,0.95f,1.f}) {
            s.top_k=k;s.top_p=tp;s.min_p=0;
            auto target=distribution(extreme.data(),extreme.size(),s);int32_t reference=sample(extreme,{},s,0);
            check(target.probability(reference)==1,"overflow must mirror original sampler fallback point law");
            uint64_t boundary_counter=0;
            for(uint64_t i=0;i<64;++i) {
                check(sample(extreme,{},s,i)==reference && target.draw(uniform(s.seed,i))==reference,"overflow draw parity");
                check(resolve_draft(target,{{0},{1}},0,s.seed,boundary_counter).token==reference,"overflow speculative law");
                ++overflow_draws;
            }
        }
    }
    std::cout<<"overflow boundary draws="<<overflow_draws<<" original/speculative point law PASS\n";
    uint64_t ctr=0;auto yes=resolve_draft({{1},{1}},{{1},{1}},1,19,ctr);
    check(yes.accepted && yes.token==1,"accept endpoint");
    auto no=resolve_draft({{2},{1}},{{1},{1}},1,19,ctr);
    check(!no.accepted && no.token==2,"reject endpoint");
    s={};s.temperature=0.6f;s.seed=17;s.top_k=3;
    std::vector<float> one={-100,100,-100},two={-100,-100,100},zero={100,-100,-100};
    std::vector<float> rows=one;rows.insert(rows.end(),two.begin(),two.end());rows.insert(rows.end(),zero.begin(),zero.end());
    int32_t drafts[]={1,2};std::vector<int32_t> em;
    ctr=0;check(verify_sampling(drafts,2,rows,s,ctr,{},em)==2 && em==std::vector<int32_t>({1,2,0}),"depth2 all accept bonus");
    ctr=0;check(verify_sampling(drafts,2,rows,s,ctr,{1},em)==1 && em==std::vector<int32_t>({1}),"first stop no bonus");
    ctr=0;check(verify_sampling(drafts,2,rows,s,ctr,{2},em)==2 && em==std::vector<int32_t>({1,2}),"second stop no bonus");
    drafts[1]=0;ctr=0;check(verify_sampling(drafts,2,rows,s,ctr,{},em)==1 && em==std::vector<int32_t>({1,2}),"second rejection");
    drafts[0]=0;ctr=0;check(verify_sampling(drafts,2,rows,s,ctr,{},em)==0 && em==std::vector<int32_t>({1}),"first rejection");
    ctr=0;check(verify_sampling(nullptr,0,one,s,ctr,{},em)==0 && em==std::vector<int32_t>({1}),"max emit one / skip");
    auto invalid=[&](const int32_t* dd,int n,const std::vector<float>& rr){
        bool threw=false;try{verify_sampling(dd,n,rr,s,ctr,{},em);}catch(const std::runtime_error&){threw=true;}
        check(threw,"invalid verifier input must throw");
    };
    invalid(drafts,-1,rows);invalid(drafts,3,rows);invalid(drafts,1,{});
    invalid(drafts,1,{0,1,2});invalid(nullptr,1,{0,1,2,0,1,2});
    int32_t bad=-1;invalid(&bad,1,{0,1,2,0,1,2});bad=3;invalid(&bad,1,{0,1,2,0,1,2});
    s.min_p=0.8f;std::vector<float> sharp={5,-5,-6,5,-5,-6};int32_t sharp_draft=0;
    ctr=0;check(verify_sampling(&sharp_draft,1,sharp,s,ctr,{},em)==1 && em==std::vector<int32_t>({0,0}),"min_p singleton accept bonus");
    sharp_draft=1;ctr=0;check(verify_sampling(&sharp_draft,1,sharp,s,ctr,{},em)==0 && em==std::vector<int32_t>({0}),"min_p singleton rejected draft");
    s.min_p=0;
    // Conditional depth2 joint law: verifier rows follow the proposed prefix, a rejection resumes at its true prefix.
    constexpr int trials=200000;std::map<int,int> joint;ctr=0;
    auto lg=[](int prev){return std::vector<float>{0.2f+0.3f*prev,0.9f-0.2f*prev,-0.3f+0.5f*prev};};
    s.temperature=0.8f;s.seed=416;
    for(int n=0;n<trials;++n) {
        std::vector<int32_t> answer;
        while(answer.size()<3) {
            int prev=answer.empty()?0:answer.back();int count=std::min(2,2-int(answer.size()));
            std::vector<float> rr;int32_t dd[2]={prev%3,(prev+1)%3};
            for(int i=0;i<=count;++i) {auto v=lg(i==0?prev:dd[i-1]);rr.insert(rr.end(),v.begin(),v.end());}
            verify_sampling(dd,count,rr,s,ctr,{},em);answer.insert(answer.end(),em.begin(),em.end());
        }
        ++joint[answer[0]*9+answer[1]*3+answer[2]];
    }
    auto root=lg(0);auto p0=distribution(root.data(),3,s);double tv=0,chi=0;
    for(int a=0;a<3;++a)for(int b=0;b<3;++b)for(int c=0;c<3;++c) {
        auto l1=lg(a),l2=lg(b);auto p1=distribution(l1.data(),3,s),p2=distribution(l2.data(),3,s);
        const double e=trials*p0.probability(a)*p1.probability(b)*p2.probability(c),d=joint[a*9+b*3+c]-e;
        tv+=std::abs(d)/trials/2;chi+=d*d/e;
    }
    check(tv<0.012 && chi<85,"conditional depth2 joint law");
    std::cout<<"depth2 n="<<trials<<" tv="<<tv<<" chi2="<<chi<<"\n";
    auto replay=[&](){uint64_t counter=0;std::vector<int32_t> tokens;for(int i=0;i<100;++i){verify_sampling(drafts,2,rows,s,counter,{},em);tokens.insert(tokens.end(),em.begin(),em.end());}return tokens;};
    check(replay()==replay(),"seed replay");
    check(sampling_mtp_eligible(s),"sampling eligible");s.penalty_repeat=1.1f;check(!sampling_mtp_eligible(s),"penalty fallback");
    s.penalty_repeat=1;s.penalty_last_n=64;check(!sampling_mtp_eligible(s),"neutral penalty window fallback");
    s.penalty_last_n=0;s.penalty_freq=0.1f;check(!sampling_mtp_eligible(s),"frequency fallback");
    s.penalty_freq=0;s.penalty_present=0.1f;check(!sampling_mtp_eligible(s),"presence fallback");
    s.penalty_present=0;
    {
        Fake f;Sequence<Fake,Stats> seq(f,16,3,{2});int calls=0;bool fail=false;
        seq.sampling_mtp=[&](int32_t token,std::vector<int32_t>& emitted,std::vector<float>& last,Stats& st,
                            std::string& err,int budget,const Sampling& p,uint64_t& counter) {
            ++calls;if(fail)throw std::runtime_error("injected callback error");
            const int count=std::min(2,budget-1);std::vector<float> rr;
            for(int i=0;i<=count;++i)rr.insert(rr.end(),one.begin(),one.end());
            int32_t dd[]={1,1};int a=verify_sampling(dd,count,rr,p,counter,{2},emitted);
            int32_t vt[]={token,1,1};f.forward(vt,int(emitted.size()),last,&st,err);
            st.drafted=f.drafted+=count;st.accepted=f.accepted+=a;return true;
        };
        auto req=parse("GEN 5 temperature=0.6 seed=17 0",3);std::atomic<bool> stop{false};std::vector<int32_t> answer;
        auto emit=[&](int32_t t){answer.push_back(t);};auto pp=[](size_t,size_t){};
        auto result=seq.run(req,stop,pp,emit);
        check(answer.size()==5 && f.fed.size()==5 && result.decode_passes==2,"Sequence budget and unfed last token");
        check(result.mtp_offered==2 && result.mtp_accepted==2,"Sequence sampling counters");
        check(result.mtp_sampling_used,"Sequence actual sampling verifier use");
        auto extension=req;extension.ids.insert(extension.ids.end(),answer.begin(),answer.end());extension.max_new=2;answer.clear();
        auto continued=seq.run(extension,stop,pp,emit);
        check(continued.reused==5 && answer.size()==2 && continued.mtp_offered==0,"Sequence sampling reuse and last budget");
        check(!continued.mtp_sampling_used,"Sequence no verified draft flag");
        auto single=req;single.max_new=1;answer.clear();auto single_result=seq.run(single,stop,pp,emit);
        check(answer.size()==1 && !single_result.mtp_sampling_used,"Sequence one token no MTP flag");
        req.sampling.penalty_last_n=64;int neutral_before=calls;seq.run(req,stop,pp,emit);
        check(calls==neutral_before,"Sequence neutral penalty window fallback");req.sampling.penalty_last_n=0;
        req.sampling.penalty_repeat=1.1f;int before=calls;answer.clear();seq.run(req,stop,pp,emit);check(calls==before,"Sequence penalty fallback");
        req.sampling.penalty_repeat=1;req.sampling.temperature=0;seq.run(req,stop,pp,emit);check(calls==before,"Sequence greedy unchanged");
        req.sampling.temperature=0.6f;req.max_new=30;answer.clear();result=seq.run(req,stop,pp,emit);
        check(answer.size()==15 && f.fed.size()==15,"Sequence context cap");
        req.max_new=5;answer.clear();result=seq.run(req,stop,pp,[&](int32_t t){answer.push_back(t);stop.store(true);});
        check(result.finish=="cancel" && answer.size()==1,"Sequence cancellation");stop.store(false);
        fail=true;bool threw=false;try{seq.run(req,stop,pp,emit);}catch(...){threw=true;}
        check(threw && f.fed.empty(),"Sequence callback error reset");fail=false;
        result=seq.run(req,stop,pp,emit);check(result.mtp_offered==2,"Sequence recovery counters");
        Sequence<Fake,Stats> image(f,16,3,{2},{},[&](const Request& r,size_t begin,std::vector<float>& lg,Stats& st,
                                                  std::string& err,const std::atomic<bool>&,const std::function<void(size_t,size_t)>&) {
            return f.forward(r.ids.data()+begin,int(r.ids.size()-begin),lg,&st,err);
        });
        image.sampling_mtp=seq.sampling_mtp;req.vision_path="image";before=calls;image.run(req,stop,pp,emit);
        check(calls==before,"Sequence image fallback");
    }
    // Same seed shares the initial token; subsequent random consumption may differ.
    auto sequence_tokens=[&](bool on,uint64_t seed){
        Fake f;f.output={0.3f,0.9f,-0.4f};Sequence<Fake,Stats> seq(f,16,3,{});
        if(on)seq.sampling_mtp=[&](int32_t token,std::vector<int32_t>& emitted,std::vector<float>& last,Stats& st,
                                  std::string& err,int budget,const Sampling& p,uint64_t& counter){
            int n=std::min(2,budget-1);std::vector<float> rr;
            for(int i=0;i<=n;++i)rr.insert(rr.end(),f.output.begin(),f.output.end());
            int32_t dd[]={1,1};int a=verify_sampling(dd,n,rr,p,counter,{},emitted);
            int32_t vt[]={token,1,1};f.forward(vt,int(emitted.size()),last,&st,err);
            st.drafted=f.drafted+=n;st.accepted=f.accepted+=a;return true;
        };
        Request req;req.max_new=4;req.ids={0};req.sampling.seed=seed;req.sampling.temperature=0.6f;
        std::atomic<bool> stop{false};std::vector<int32_t> answer;
        seq.run(req,stop,[](size_t,size_t){},[&](int32_t t){answer.push_back(t);});return answer;
    };
    int sequence_counts[2][4][3]={};bool differed=false;
    for(uint64_t seed=1;seed<=10000;++seed){
        auto off=sequence_tokens(false,seed),on=sequence_tokens(true,seed);
        check(off.size()==4 && on.size()==4 && off[0]==on[0],"Sequence initial common sample");
        if(seed<=32)check(on==sequence_tokens(true,seed),"Sequence ON seed replay");
        differed|=off!=on;
        for(int i=0;i<4;++i){++sequence_counts[0][i][off[i]];++sequence_counts[1][i][on[i]];}
    }
    check(differed,"ON and OFF need not share later token IDs");
    Sampling law;law.temperature=0.6f;std::vector<float> fixed={0.3f,0.9f,-0.4f};auto target=distribution(fixed.data(),3,law);
    double max_sequence_tv=0,max_sequence_chi=0;
    for(int path=0;path<2;++path)for(int i=0;i<4;++i){
        double tv_seq=0,chi_seq=0;
        for(int id=0;id<3;++id){double e=10000*target.probability(id),d=sequence_counts[path][i][id]-e;tv_seq+=std::abs(d)/20000;chi_seq+=d*d/e;}
        check(tv_seq<0.025 && chi_seq<30,"Sequence ON/OFF marginal law");
        max_sequence_tv=std::max(max_sequence_tv,tv_seq);max_sequence_chi=std::max(max_sequence_chi,chi_seq);
    }
    std::cout<<"Sequence ON/OFF seeds=10000 positions=4 max_tv="<<max_sequence_tv<<" max_chi2="<<max_sequence_chi<<" replay PASS\n";
    std::cout<<"PASS sampling filter grid=135000 draws endpoints depth2 stop seed penalty\n";return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
