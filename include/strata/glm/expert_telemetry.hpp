#pragma once
// CPU-only bounded schema/control and sealed views. Engine coverage stays false.
// Raw Event policy (B3 c2): reservation and selection are records, not events;
// use results are one event per call; successful record / wait / event-sync
// proofs and host staging begin / return are state; one event per stream sync.
// Single writer, externally serialized. No CUDA, strings, mutexes, or file I/O.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

namespace strata::glm::telemetry {
constexpr bool coverage_certified = false;
constexpr uint32_t no_index = UINT32_MAX;
constexpr uint32_t max_layers=64, max_experts=512, max_slots=16384;
constexpr uint32_t max_lives=65536, max_transfers=65536, max_calls=4096;
constexpr uint32_t max_uses=131072, max_events=262144, lanes=5, fences=143;
constexpr uint64_t budget_bytes=64ull*1024*1024;

enum class State : uint8_t { Off, Armed, Rejected, Capturing, CleanupOnly, CaptureStopped, Sealed };
enum class Reason : uint8_t { None, SourceCoverageMissing, BadConfiguration, BadLayout, CallCapacity,
    UseCapacity, ApiSequence, Reentrant, RuntimeFailure, TargetReached, ExplicitStop,
    Capacity, Overflow, InvalidReference, AllocationFailure, StaleTransition, InternalCancel, AdmissionMissing,
    TransferCapacity, LifeCapacity, EventCapacity, MirrorMismatch };
enum class ResetCause : uint8_t { PublicReset, InternalCancel, FailureReset };
enum class Api : uint8_t { Open, Prefill, Step, Forward, StepMtp, Images, Reset, Position, View, None };
enum class Phase : uint8_t { Prefill, Decode };
enum class Execution : uint8_t { BatchGrouped, DecodeMmvq };
enum class Binding : uint8_t { Unbound, Bound };
enum class Use : uint8_t { NotReached, WrapperReturnedUnknown, PendingUnknown };
enum class Event : uint32_t { Reservation, CopyIssue, Selection, WrapperUnknown, CleanupProof,
    OwnerClose, RetentionClose, HostStageBegin, HostStageReturned, HostStageFailed, CopyIssueFailed,
    FenceRecord, FenceRecordFailed, FenceWait, FenceWaitFailed, FenceSync, FenceSyncFailed,
    UseAttempt, UsePending };
enum class Cause : uint32_t { Demand, FirstMoePrefetch, NextLayerPrefetch, PromptPrefetch,
    Recopy, Warm, Other, Reserved };
constexpr uint32_t preexisting_owner=1;
// Stream lanes in the engine order {s, xs, ss, cs, ps}. cs / ps exist in the
// schema only; the first scope admits no work on them.
namespace lane { constexpr uint32_t s=0,xs=1,ss=2,cs=3,ps=4; }
static_assert(lane::ps+1==lanes,"lane table and lanes disagree");
// 7 named events + 8 stage-ring events + 128 decode-prefetch events.
namespace fence_id { constexpr uint32_t x_ev=0,bpf_go=1,bpf_ev=2,ss_done=3,pf_go=4,pr_go=5,pr_done=6,
    stage0=7,stage_count=8,pf0=15,pf_count=128; }
static_assert(fence_id::stage0+fence_id::stage_count==fence_id::pf0&&fence_id::pf0+fence_id::pf_count==fences,
              "fence table and fences disagree");
// Transfer.origin: how the bytes reach the device. Host staging is recorded
// only for Staged; PageableDirect is the existing no-copier fallback.
enum class Origin : uint32_t { PinnedDirect, PageableDirect, Staged, Reserved };
// The fourth origin dimension was reserved. Warm/preexisting logical bindings
// use it to mean "prior copy origin unobserved"; neither current pinned() nor
// residency establishes how a pre-admission copy reached the device. It is
// not an expert-copy origin emitted by Engine/HookWriter::reserve.
constexpr uint32_t preexisting_bucket_origin=uint32_t(Origin::Reserved);
enum class ProofOp : uint32_t { Record, Wait, EventSync, StreamSync };
// RawEvent.argument of the six Fence* kinds: bits 0..31 fence index (0 for a
// stream sync), bits 32..39 lane, bit 40 set for a stream sync. The kind gives
// record / wait / sync, so lane and operation are recoverable from the raw
// record alone; an argument below `fences` keeps its old meaning (lane 0).
constexpr uint64_t fence_stream_bit=1ull<<40;
constexpr uint64_t fence_argument(ProofOp op,uint32_t lane_index,uint32_t fence_index) noexcept {
    return (op==ProofOp::StreamSync?fence_stream_bit:uint64_t(fence_index))|(uint64_t(lane_index)<<32);
}
constexpr uint32_t fence_of(uint64_t argument) noexcept{return uint32_t(argument);}
constexpr uint32_t lane_of(uint64_t argument) noexcept{return uint32_t((argument>>32)&0xff);}
constexpr bool stream_sync_of(uint64_t argument) noexcept{return (argument&fence_stream_bit)!=0;}
// Admission scope violations (addendum section 5): the engine computes this
// mask from EngineOptions / getenv presence before any layout work; any bit
// rejects the request with BadConfiguration. Bits are fixed in the view.
namespace config { constexpr uint32_t decode_prefetch=1u<<0,cpu_threads=1u<<1,v100=1u<<2,mtp=1u<<3,
    layer_major=1u<<4,not_arena_lru=1u<<5,mla_capture=1u<<6,kda_value_split=1u<<7,mla_head_batch=1u<<8,
    stage_buffers=1u<<9,mtp_prompt_cache_only=1u<<10,mtp_last_row_ffn=1u<<11,not_text_prompt=1u<<12,
    not_fresh=1u<<13,other=1u<<31; }
// Fixed shape facts recorded at admission (not violations).
namespace shape { constexpr uint32_t no_staging_env=1u<<0,no_batch_prefetch=1u<<1,copier_absent=1u<<2,
    ss_absent=1u<<3,prompt_trace=1u<<4,mla_untimed_env=1u<<5,mla_role_env=1u<<6,tm_below_prefetch=1u<<7; }
// Raw Events one hook may append. CPU tests assert every HookWriter entry
// against this table; worst_case() below is built from it and nothing else.
namespace cost {
constexpr uint32_t owner_close=1;      // reserve on an owned slot, or release (0 on an empty slot)
constexpr uint32_t copy_issue=1;       // CopyIssue or CopyIssueFailed, once per transfer
constexpr uint32_t retention_close=1;  // CPU closed-unselected builder; Engine does not emit it
constexpr uint32_t use_attempt=1;      // per MoE call, before the expert wrapper
constexpr uint32_t wrapper_return=1;   // per MoE call, after the expert wrapper
constexpr uint32_t stream_sync=1;      // per cudaStreamSynchronize, success or failure
constexpr uint32_t failure=1;          // HostStageFailed / Fence*Failed, at most one per failed operation
constexpr uint32_t reservation=0,selection=0,bind=0,host_begin=0,host_returned=0,
    record_success=0,wait_success=0,event_sync_success=0,begin_call=0;
constexpr uint32_t per_transfer=owner_close+copy_issue+retention_close;
constexpr uint32_t per_call=use_attempt+wrapper_return+stream_sync;  // + the router sync of that layer
constexpr uint32_t per_pass=stream_sync;                             // the sync that ends a chunk / step
constexpr uint32_t reset_syncs=lanes+2;  // reset_sequence: one per stream + two on s
constexpr uint32_t failure_slack=2;      // the one failed operation that ends the window (+1 spare)
}

inline bool add(uint64_t a,uint64_t b,uint64_t& out) noexcept {
    if(b>UINT64_MAX-a) return false; out=a+b; return true;
}
inline bool mul(uint64_t a,uint64_t b,uint64_t& out) noexcept {
    if(a && b>UINT64_MAX/a) return false; out=a*b; return true;
}
struct Payload { uint64_t gate=0,up=0,down=0; };
struct Frontier { std::array<uint64_t,lanes> ticket{}; };
struct Layout { Payload bytes; uint64_t blob=0; };
struct Key { uint64_t run=0,generation=0; uint32_t slot=0,layer=0,expert=0,reserved=0; };
inline bool same(const Key&a,const Key&b) noexcept {
    return a.run==b.run && a.generation==b.generation && a.slot==b.slot && a.layer==b.layer && a.expert==b.expert;
}
struct SlotState { uint64_t generation=0; uint32_t life=no_index,layer=0,expert=0,flags=0; uint64_t reserved=0; };
struct OwnerLife { Key key; uint64_t born=0,closed=0; uint32_t current_transfer=no_index,flags=0; uint64_t retention_end=0; };
struct Transfer { Key key; uint64_t sequence=0; Payload bytes; Frontier copy_stamp;
    uint64_t issue_ticket=0,prefill_selected=0,decode_selected=0,unknown_uses=0,pending_uses=0,retention_close=0;
    uint64_t chunk=0;
    uint32_t life=no_index,phase=0; Cause cause=Cause::Demand;
    uint32_t origin=0,host_stage=0;
    uint8_t submission=0,flags=0,wrapper=0,lane=0;uint32_t reserved=0; };
// first_use: index of the first IntentUse of this call; its uses are contiguous.
struct Call { uint64_t sequence=0,chunk=0,position=0; uint32_t phase=0,execution=0,layer=0,union_size=0,entries=0,first_use=0; };
struct IntentUse { Key key; uint64_t transfer_sequence=0,call_sequence=0; Frontier completion;
    uint32_t entries=0; Binding binding=Binding::Unbound; Use use=Use::NotReached; Phase phase=Phase::Prefill; uint8_t reserved=0; };
struct RawEvent { Frontier proof; uint64_t sequence=0,transfer_sequence=0,argument=0;
    Event kind=Event::Reservation; uint32_t slot=no_index,life=no_index,call=no_index; };
struct BindingScratch { uint64_t generation=0,transfer_sequence=0; uint32_t slot=0,life=0,expert=0,entries=0; };
struct StagedRef { uint64_t generation=0,transfer_sequence=0; uint32_t slot=0,life=0,transfer=0,stage=0; };
struct StageRing { uint64_t generation=0,transfer_sequence=0; uint32_t slot=0,fence=0,transfer=0,flags=0; };
// observed: the current snapshot was confirmed by a successful event sync.
struct Fence { Frontier snapshot; uint64_t serial=0; uint32_t valid=0,observed=0; };
// H06 output: the diagnostic owner of a slot, checked against the runtime one.
struct OwnerPreparation { uint32_t slot=no_index,life=no_index,layer=0,expert=0; uint64_t generation=0; };
inline void merge(Frontier& destination,const Frontier& source) noexcept {
    for(uint32_t i=0;i<lanes;++i)destination.ticket[i]=std::max(destination.ticket[i],source.ticket[i]);
}
// CPU building blocks. B3 must apply these to prepared copies, then commit
// together with raw events; these functions never call or certify CUDA.
inline Reason record_proof(Fence& fence,const Frontier& tail,bool success) noexcept {
    if(!success){fence.valid=0;return Reason::RuntimeFailure;}
    if(fence.serial==UINT64_MAX)return Reason::Overflow;
    fence.snapshot=tail;++fence.serial;fence.valid=1;fence.observed=0;return Reason::None;
}
inline Reason wait_proof(Frontier& tail,const Fence& fence,bool success) noexcept {
    if(!success)return Reason::RuntimeFailure;
    if(!fence.valid)return Reason::InvalidReference;
    merge(tail,fence.snapshot);return Reason::None;
}
inline Reason observe_proof(Frontier& observed,const Frontier& snapshot,bool success) noexcept {
    if(!success)return Reason::RuntimeFailure;
    merge(observed,snapshot);return Reason::None;
}
struct Bucket { Payload reserved,issue_failed,issued,copy_observed,prefill_selected,decode_selected,
    wrapper_unknown,pending,retention_unknown,live,right_censored,observation_missing,unused_candidate,
    prefill_end_unselected,unbound,preexisting; };
#define STRATA_TELEMETRY_SIZE(T,N) static_assert(sizeof(T)<=N,"telemetry record exceeds approved budget")
STRATA_TELEMETRY_SIZE(Layout,32); STRATA_TELEMETRY_SIZE(SlotState,32); STRATA_TELEMETRY_SIZE(OwnerLife,64);
STRATA_TELEMETRY_SIZE(Transfer,192); STRATA_TELEMETRY_SIZE(Call,48); STRATA_TELEMETRY_SIZE(IntentUse,96);
STRATA_TELEMETRY_SIZE(RawEvent,80); STRATA_TELEMETRY_SIZE(BindingScratch,32); STRATA_TELEMETRY_SIZE(StagedRef,32);
STRATA_TELEMETRY_SIZE(StageRing,32); STRATA_TELEMETRY_SIZE(Fence,56); STRATA_TELEMETRY_SIZE(Bucket,384);
#undef STRATA_TELEMETRY_SIZE
struct Storage {
    std::array<Layout,max_layers> layout;
    std::array<SlotState,max_slots> slots;
    std::array<OwnerLife,max_lives> lives;
    std::array<Transfer,max_transfers> transfers;
    std::array<Call,max_calls> calls;
    std::array<IntentUse,max_uses> uses;
    std::array<RawEvent,max_events> events;
    std::array<BindingScratch,max_experts> bindings;
    std::array<StagedRef,max_experts> staged;
    std::array<StageRing,8> stage_ring;
    std::array<Fence,fences> fence;
    std::array<Frontier,lanes> tail;
    Frontier observed;
    std::array<Bucket,2048> buckets;
};
static_assert(std::is_trivially_copyable<Storage>::value,"atomic writes require POD records");

struct Counts { uint32_t life=0,transfer=0,call=0,use=0,event=0; };
// Payload categories overlap; each physical Transfer contributes at most once
// to a category. preexisting is a logical binding footprint (entries times
// layout), outside the issue denominator. Unknown unbound bytes are not guessed.
struct Summary {
    Bucket totals{}; Payload raw_issued{};
    uint64_t prefill_entries=0,decode_entries=0,unbound_entries=0,
        not_reached_entries=0,pending_entries=0,unknown_entries=0;
    Reason validation=Reason::None; bool raw_matches=false,all_unused_payload_resolved=false;
};
struct View {
    State state=State::Off; Reason reason=Reason::None,diagnostic=Reason::None;
    Api terminal_api=Api::None; bool ready=false,capture_complete=false,coverage_certified=false;
    uint32_t steps=0,config_violations=0,shape=0; uint64_t run_id=0;
    Counts prefix{},cutoff{},stop_prefix{};
    const Summary* summary=nullptr; const Bucket* buckets=nullptr;
};
inline bool covers(const Frontier& observed,const Frontier& stamp) noexcept {
    for(uint32_t i=0;i<lanes;++i)if(observed.ticket[i]<stamp.ticket[i])return false;
    return true;
}
inline bool payload_add(Payload& to,const Payload& from) noexcept {
    Payload next;uint64_t total;
    if(!add(to.gate,from.gate,next.gate)||!add(to.up,from.up,next.up)||!add(to.down,from.down,next.down)
       ||!add(next.gate,next.up,total)||!add(total,next.down,total))return false;
    to=next;return true;
}
inline bool payload_same(const Payload& a,const Payload& b) noexcept {
    return a.gate==b.gate&&a.up==b.up&&a.down==b.down;
}
// No type punning across Bucket's members. One table defines the categories
// scanned by validation and written by publication.
constexpr std::array<Payload Bucket::*,16> bucket_fields{{&Bucket::reserved,&Bucket::issue_failed,
    &Bucket::issued,&Bucket::copy_observed,&Bucket::prefill_selected,&Bucket::decode_selected,
    &Bucket::wrapper_unknown,&Bucket::pending,&Bucket::retention_unknown,&Bucket::live,
    &Bucket::right_censored,&Bucket::observation_missing,&Bucket::unused_candidate,
    &Bucket::prefill_end_unselected,&Bucket::unbound,&Bucket::preexisting}};
inline bool bucket_add(Bucket& to,const Bucket& from) noexcept {
    for(auto field:bucket_fields)if(!payload_add(to.*field,from.*field))return false;
    return true;
}
constexpr uint8_t prefill_end_unselected=1;
struct Limits { Counts count{max_lives,max_transfers,max_calls,max_uses,max_events}; };
struct Numbers { uint64_t generation=0,transfer=0,call=0,event=0; };
inline bool same(Counts a,Counts b) noexcept {
    return a.life==b.life&&a.transfer==b.transfer&&a.call==b.call&&a.use==b.use&&a.event==b.event;
}
struct Need { Counts count; uint64_t generations=0; Payload issued; Frontier tickets; };
class CapacityBook;
class Prepared {
    friend class CapacityBook;
    const CapacityBook* owner_=nullptr; uint64_t revision_=0;
    Counts next_; Numbers numbers_; Payload issued_; Frontier tickets_;
};
class CapacityBook {
    friend struct CpuTestAccess;
    Limits limit_; Counts count_; Numbers numbers_; Payload issued_; Frontier tickets_; uint64_t revision_=0;
public:
    explicit CapacityBook(Limits limit={}) noexcept:limit_(limit) {}
    Counts counts() const noexcept {return count_;}
    Numbers numbers() const noexcept {return numbers_;}
    Payload issued() const noexcept {return issued_;}
    Frontier tickets() const noexcept {return tickets_;}
    bool valid_limits() const noexcept {
        const auto c=limit_.count;return c.life<=max_lives&&c.transfer<=max_transfers&&c.call<=max_calls&&c.use<=max_uses&&c.event<=max_events;
    }
    Reason prepare(const Need& n,Prepared& p) const noexcept {
        p=Prepared{}; if(!valid_limits()) return Reason::BadConfiguration;
        const auto c=count_,x=n.count,l=limit_.count;
        if(x.life>l.life-c.life||x.transfer>l.transfer-c.transfer||x.call>l.call-c.call||x.use>l.use-c.use||x.event>l.event-c.event) return Reason::Capacity;
        p.next_={c.life+x.life,c.transfer+x.transfer,c.call+x.call,c.use+x.use,c.event+x.event};
        if(revision_==UINT64_MAX||!add(numbers_.generation,n.generations,p.numbers_.generation)
           ||!add(numbers_.transfer,x.transfer,p.numbers_.transfer)||!add(numbers_.call,x.call,p.numbers_.call)
           ||!add(numbers_.event,x.event,p.numbers_.event)||!add(issued_.gate,n.issued.gate,p.issued_.gate)
           ||!add(issued_.up,n.issued.up,p.issued_.up)||!add(issued_.down,n.issued.down,p.issued_.down)) return Reason::Overflow;
        uint64_t total;if(!add(p.issued_.gate,p.issued_.up,total)||!add(total,p.issued_.down,total))return Reason::Overflow;
        for(uint32_t i=0;i<lanes;++i) if(!add(tickets_.ticket[i],n.tickets.ticket[i],p.tickets_.ticket[i])) return Reason::Overflow;
        p.owner_=this;p.revision_=revision_;return Reason::None;
    }
    bool commit(const Prepared& p) noexcept {
        if(p.owner_!=this||p.revision_!=revision_||revision_==UINT64_MAX) return false;
        count_=p.next_;numbers_=p.numbers_;issued_=p.issued_;tickets_=p.tickets_;++revision_;return true;
    }
};

struct Bounds { uint64_t chunks=0,calls=0,uses=0; };
inline Reason bounds(uint64_t n,uint64_t tm,uint64_t m,uint32_t d,uint32_t experts,Bounds& result) noexcept {
    result={};if(!n||!tm||!m||m>max_layers||d>32||!experts||experts>max_experts) return Reason::BadConfiguration;
    uint64_t chunks=n/tm+(n%tm!=0),sum,calls,full_uses,tail_uses,decode_uses,uses;
    if(!add(chunks,d,sum)||!mul(m,sum,calls)) return Reason::Overflow;
    if(calls>max_calls) return Reason::CallCapacity;
    // Apply the min before multiplication, including unused full chunks.
    auto selected=[&](uint64_t t){return t>=(uint64_t(experts)+7)/8?uint64_t(experts):t*8;};
    full_uses=selected(tm);tail_uses=selected(n%tm);decode_uses=uint64_t(d)*8;
    if(!mul(n/tm,full_uses,sum)||!add(sum,tail_uses,sum)||!add(sum,decode_uses,sum)||!mul(m,sum,uses)) return Reason::Overflow;
    if(uses>max_uses) return Reason::UseCapacity;
    result={chunks,calls,uses};return Reason::None;
}
// Worst-case record counts of one admitted run (first prefill + d steps),
// checked arithmetic only. Never a typical or measured value.
//   transfers <= uses bound: one (layer, expert) pair is copied at most once
//     per chunk (batch prefetch needs slots >= 2*experts+16 in the engine; a
//     demand copy happens once per selected expert) and at most 8 per layer
//     per step. Engine-side precondition; CaptureStopped remains the net.
//   lives     = admission seeds + transfers
//   events    = transfers*per_transfer + calls*per_call + (chunks+d)*per_pass
//               + one failure reset: slots*owner_close + reset_syncs + failure_slack
// Work that continues after an excluded API (CleanupOnly) is not bounded here;
// it stops at capacity without a partial write.
struct Worst { uint64_t chunks=0,calls=0,uses=0,transfers=0,lives=0,events=0; };
inline Reason worst_case(uint64_t n,uint64_t tm,uint64_t m,uint32_t d,uint32_t experts,uint32_t slots,uint32_t seeds,Worst& result) noexcept {
    result={};Bounds b;const auto sized=bounds(n,tm,m,d,experts,b);if(sized!=Reason::None)return sized;
    if(!slots||slots>max_slots||seeds>slots)return Reason::BadConfiguration;
    Worst w;w.chunks=b.chunks;w.calls=b.calls;w.uses=b.uses;w.transfers=b.uses;
    uint64_t a,c,passes;
    if(!add(w.transfers,seeds,w.lives)||!mul(w.transfers,cost::per_transfer,a)||!mul(w.calls,cost::per_call,c)||!add(a,c,a)
       ||!add(w.chunks,d,passes)||!mul(passes,cost::per_pass,c)||!add(a,c,a)
       ||!mul(uint64_t(slots),cost::owner_close,c)||!add(a,c,a)
       ||!add(a,uint64_t(cost::reset_syncs)+cost::failure_slack,w.events))return Reason::Overflow;
    result=w;return Reason::None;
}
struct LayerInput { uint64_t gate=0,up=0,down=0,up_offset=0,down_offset=0,blob=0; bool moe=false; };
struct ArenaInput {
    const LayerInput* layer=nullptr;const uint32_t* order=nullptr;const uint32_t* pin_prefix=nullptr;
    const int32_t* mapping=nullptr;const int32_t* inverse=nullptr;
    uint32_t layers=0,experts=0,slots=0;uint64_t mapping_size=0,order_size=0,pool_blob=0;
};
struct LayoutResult { std::array<Layout,max_layers> layer{};uint32_t moe_layers=0; };
inline Reason validate_layout(const ArenaInput& a,LayoutResult& out) noexcept {
    if(!a.layers||a.layers>max_layers||!a.experts||a.experts>max_experts||!a.slots||a.slots>max_slots
       ||!a.layer||!a.order||!a.pin_prefix||!a.mapping||!a.inverse) return Reason::BadLayout;
    const uint64_t size=uint64_t(a.layers)*a.experts;
    if(a.mapping_size!=size||a.order_size!=size) return Reason::BadLayout;
    LayoutResult temp{};
    for(uint32_t il=0;il<a.layers;++il) {
        const auto& x=a.layer[il]; if(!x.moe) {
            if(a.pin_prefix[il]) return Reason::BadLayout;
            for(uint32_t e=0;e<a.experts;++e)if(a.mapping[uint64_t(il)*a.experts+e]!=-1)return Reason::BadLayout;
            continue;
        }
        uint64_t down,blob,rounded;
        if(!x.gate||!x.up||!x.down||!add(x.gate,x.up,down)||!add(down,x.down,blob)||!add(blob,255,rounded)) return Reason::BadLayout;
        rounded&=~uint64_t(255);
        if(x.up_offset!=x.gate||x.down_offset!=down||x.blob!=blob||a.pool_blob<rounded||a.pin_prefix[il]>a.experts) return Reason::BadLayout;
        std::array<bool,max_experts> seen{};
        for(uint32_t e=0;e<a.experts;++e) {
            const uint64_t key=uint64_t(il)*a.experts+e;const auto ordered=a.order[key];
            if(ordered>=a.experts||seen[ordered]) return Reason::BadLayout;seen[ordered]=true;
            const int32_t slot=a.mapping[key];
            if(slot < -1 || (slot>=0&&(uint32_t(slot)>=a.slots||a.inverse[slot]!=int32_t(key)))) return Reason::BadLayout;
        }
        temp.layer[il]={{x.gate,x.up,x.down},blob};++temp.moe_layers;
    }
    if(!temp.moe_layers) return Reason::BadLayout;
    for(uint32_t s=0;s<a.slots;++s) {
        const int32_t key=a.inverse[s];
        if(key < -1 || (key>=0&&(uint64_t(key)>=size||!a.layer[uint32_t(key)/a.experts].moe||a.mapping[key]!=int32_t(s)))) return Reason::BadLayout;
    }
    out=temp;return Reason::None;
}

struct Request { bool enabled=false;uint32_t decode_steps=8;uint64_t run_id=0; };
struct Entry { Api api=Api::Open;uint32_t depth=0;bool counted=false,accepted=false; };
struct CpuTestAccess; // Defined only by CPU tests; cannot be enabled by an option/env.
class ApiControl {
    friend struct CpuTestAccess;
    friend class Recorder;
    State state_=State::Off;Reason reason_=Reason::None,diagnostic_=Reason::None;Api terminal_api_=Api::None;
    Api current_=Api::None; // outermost counted public API in flight (N-P2-5)
    uint32_t depth_=0,d_=8,steps_=0;uint64_t run_=0;
    bool open_attempt_=false,open_ok_=false,prefill_attempt_=false,prefill_ok_=false,window_=false,admitted_=false;
    Counts cutoff_{},stop_prefix_{};
    void terminal(Reason r,Api api,Counts prefix={}) noexcept {if(reason_==Reason::None){reason_=r;terminal_api_=api;cutoff_=prefix;}window_=false;}
    void interrupt(Reason r,Api api,Counts prefix={}) noexcept {terminal(r,api,prefix);state_=State::CleanupOnly;}
    void reject(Reason r,Api api,Counts prefix={}) noexcept {terminal(r,api,prefix);state_=State::Rejected;depth_=0;current_=Api::None;}
public:
    explicit ApiControl(Request request={}) noexcept:d_(request.decode_steps),run_(request.run_id) {
        if(request.enabled){state_=State::Rejected;reason_=Reason::SourceCoverageMissing;}
    }
    State state() const noexcept{return state_;} Reason reason() const noexcept{return reason_;}
    Reason diagnostic_reason() const noexcept{return diagnostic_;} Api terminal_api() const noexcept{return terminal_api_;}
    uint32_t depth() const noexcept{return depth_;} uint32_t steps() const noexcept{return steps_;}
    uint64_t run_id() const noexcept{return run_;} bool window_counting() const noexcept{return window_;}
    Api current_api() const noexcept{return current_;}
    // The observation phase is decided here, not by the caller: everything
    // before the target prefill has succeeded is Prefill (including a short
    // tail on the decode kernels), everything after it is Decode.
    Phase phase() const noexcept{return prefill_ok_?Phase::Decode:Phase::Prefill;}
    Counts cutoff() const noexcept{return cutoff_;}
    Counts stop_prefix() const noexcept{return stop_prefix_;}
    bool capture_complete() const noexcept{return false;}
    Entry enter(Api api,Counts prefix={}) noexcept {
        Entry e{api,0,false,false};
        if(state_==State::Off||state_==State::Rejected||state_==State::Sealed||api==Api::Position||api==Api::View) return e;
        if(depth_==UINT32_MAX){stop(Reason::Overflow,prefix);return e;}
        const bool nested=depth_!=0;e.counted=true;e.depth=++depth_;
        if(!nested)current_=api;
        if(state_==State::CaptureStopped||state_==State::CleanupOnly) return e;
        if(nested){if(state_==State::Armed){reject(Reason::Reentrant,api,prefix);e.counted=false;}
            else interrupt(Reason::Reentrant,api,prefix);return e;}
        if(state_==State::Armed) {
            if(d_>32||!run_){terminal(Reason::BadConfiguration,api,prefix);state_=State::Rejected;depth_=0;e.counted=false;return e;}
            if(api==Api::Open&&!open_attempt_){open_attempt_=true;e.accepted=true;return e;}
            if(api==Api::Prefill&&open_ok_&&!prefill_attempt_){
                if(!admitted_){reject(Reason::AdmissionMissing,api,prefix);e.counted=false;return e;}
                prefill_attempt_=true;state_=State::Capturing;window_=true;e.accepted=true;return e;}
            terminal(Reason::ApiSequence,api,prefix);state_=State::Rejected;depth_=0;e.counted=false;return e;
        }
        if(api==Api::Step&&prefill_ok_&&steps_<d_){e.accepted=true;return e;}
        interrupt(Reason::ApiSequence,api,prefix);return e;
    }
    void exit(Entry& e,bool success,Counts prefix={}) noexcept {
        if(!e.counted)return;
        e.counted=false; // A guard is consumed once, even on a malformed exit.
        if(state_==State::Rejected||state_==State::Off||state_==State::Sealed)return;
        if(!depth_){stop(Reason::InvalidReference,prefix);return;}
        if(e.depth!=depth_)stop(Reason::InvalidReference,prefix);
        if(e.accepted&&(state_==State::Armed||state_==State::Capturing)) {
            if(!success){if(state_==State::Armed)reject(Reason::RuntimeFailure,e.api,prefix);
                else interrupt(Reason::RuntimeFailure,e.api,prefix);}
            else if(e.api==Api::Open) open_ok_=true;
            else if(e.api==Api::Prefill){prefill_ok_=true;if(d_==0)terminal(Reason::TargetReached,e.api,prefix);}
            else if(e.api==Api::Step&&window_){++steps_;if(steps_==d_)terminal(Reason::TargetReached,e.api,prefix);}
        }
        if(state_==State::Rejected)return;
        --depth_;if(!depth_)current_=Api::None;
        if(depth_==0&&(state_==State::CleanupOnly||state_==State::CaptureStopped||reason_==Reason::TargetReached)) state_=State::Sealed;
    }
    void reset_begin(ResetCause cause=ResetCause::PublicReset,Counts prefix={}) noexcept {
        const auto reason=cause==ResetCause::FailureReset?Reason::RuntimeFailure:
            cause==ResetCause::InternalCancel?Reason::InternalCancel:Reason::ApiSequence;
        // The API in flight is tracked by enter/exit; the old guess is kept
        // only for a reset that arrives outside every counted public API.
        const auto api=cause==ResetCause::PublicReset?Api::Reset:current_!=Api::None?current_
            :prefill_ok_?Api::Step:Api::Prefill;
        if(state_==State::Armed)reject(reason,api,prefix);
        else if(state_==State::Capturing)interrupt(reason,api,prefix);
    }
    void stop(Reason r,Counts prefix) noexcept {
        if(state_==State::Off||state_==State::Rejected||state_==State::Sealed||state_==State::CaptureStopped) return;
        diagnostic_=r;stop_prefix_=prefix;
        if(state_==State::Armed){reject(r,Api::None,prefix);return;}
        terminal(r,Api::None,prefix);state_=State::CaptureStopped;
    }
    void explicit_stop(Counts prefix={}) noexcept {
        if(state_==State::Capturing){interrupt(Reason::ExplicitStop,Api::View,prefix);if(!depth_)state_=State::Sealed;}
        else if(state_==State::Armed){terminal(Reason::ExplicitStop,Api::View,prefix);state_=State::Rejected;}
        // N-P2-4: an interrupted or stopped capture at depth 0 is published as an
        // incomplete Sealed result; the first reason/API/cutoff stay as they are.
        else if((state_==State::CleanupOnly||state_==State::CaptureStopped)&&!depth_)state_=State::Sealed;
    }
};

template<class T> struct Span { const T* data=nullptr;uint32_t size=0; };
struct SlotWrite { uint32_t index=0;SlotState after; };
struct Transition { Span<OwnerLife> lives;Span<Transfer> transfers;Span<Call> calls;Span<IntentUse> uses;Span<RawEvent> events;
    Span<SlotWrite> slots;uint64_t generations=0;Payload issued;Frontier tickets;bool cleanup=false; };
class Recorder {
    friend struct CpuTestAccess;
    friend class HookWriter;
    ApiControl control_;CapacityBook book_;std::unique_ptr<Storage> storage_;
    uint32_t layers_=0,experts_=0,slots_=0;bool allocation_attempted_=false;
    uint32_t violations_=0,shape_=0; // fixed at admission (option / env adapter)
    Summary summary_{};bool summarized_=false;
    // Hook scratch owned by the recorder (absent when the recorder is absent).
    struct Scratch { OwnerPreparation owner; StagedRef current; uint64_t chunk=0,position=0; uint32_t staged=0,cursor=0; } scratch_;
    template<class T> static bool valid_span(Span<T> a) noexcept{return !a.size||a.data;}
    static Storage* allocate() noexcept{return new(std::nothrow)Storage;}
    using Allocator=Storage*(*)() noexcept;
    uint32_t bucket_index(const Transfer& tr) const noexcept {
        return tr.key.layer*32+uint32_t(tr.cause)*4+tr.origin;
    }
    Bucket categories(const Transfer& tr) const noexcept {
        Bucket b{};const auto p=tr.bytes;const auto& life=storage_->lives[tr.life];
        if(!tr.submission)b.reserved=p;
        if(tr.submission==2)b.issue_failed=p;
        if(tr.submission==1){
            b.issued=p;
            if(covers(storage_->observed,tr.copy_stamp))b.copy_observed=p;
            else b.observation_missing=p;
            if(!tr.retention_close)b.retention_unknown=p;
            if(!life.closed)b.live=p;
            if(!life.closed||!tr.retention_close)b.right_censored=p;
            if(tr.flags&prefill_end_unselected)b.prefill_end_unselected=p;
        }
        if(tr.prefill_selected)b.prefill_selected=p;
        if(tr.decode_selected)b.decode_selected=p;
        if(tr.unknown_uses)b.wrapper_unknown=p;
        if(tr.pending_uses)b.pending=p;
        // Coverage/wrapper certification is missing: never certify unused.
        return b;
    }
    Reason scan_summary(Summary& result) const noexcept {
        if(!storage_)return Reason::AllocationFailure;
        const auto n=book_.counts();uint64_t issues=0,raw_issues=0;
        for(uint32_t i=0;i<n.transfer;++i){const auto& tr=storage_->transfers[i];
            if(tr.sequence!=uint64_t(i)+1||tr.life>=n.life||tr.key.layer>=layers_
               ||uint32_t(tr.cause)>=8||tr.origin>=4||tr.submission>2
               ||!same(tr.key,storage_->lives[tr.life].key))return Reason::InvalidReference;
            if(tr.submission==1)++issues;
            if(!bucket_add(result.totals,categories(tr)))return Reason::Overflow;
        }
        for(uint32_t i=0;i<n.use;++i){const auto& u=storage_->uses[i];
            if(!u.call_sequence||u.call_sequence>n.call||u.key.layer>=layers_
               ||u.key.expert>=experts_||u.transfer_sequence>n.transfer)return Reason::InvalidReference;
            auto& phase=u.phase==Phase::Prefill?result.prefill_entries:result.decode_entries;
            if(!add(phase,u.entries,phase))return Reason::Overflow;
            if(u.binding==Binding::Unbound){if(!add(result.unbound_entries,u.entries,result.unbound_entries))return Reason::Overflow;}
            if(u.use==Use::NotReached){if(!add(result.not_reached_entries,u.entries,result.not_reached_entries))return Reason::Overflow;}
            if(u.use==Use::PendingUnknown){if(!add(result.pending_entries,u.entries,result.pending_entries))return Reason::Overflow;}
            if(u.use==Use::WrapperReturnedUnknown){if(!add(result.unknown_entries,u.entries,result.unknown_entries))return Reason::Overflow;}
            if(u.binding==Binding::Bound&&!u.transfer_sequence){Payload logical;
                const auto p=storage_->layout[u.key.layer].bytes;
                if(!mul(p.gate,u.entries,logical.gate)||!mul(p.up,u.entries,logical.up)||!mul(p.down,u.entries,logical.down)
                   ||!payload_add(result.totals.preexisting,logical))return Reason::Overflow;
            }
        }
        for(uint32_t i=0;i<n.event;++i){const auto& e=storage_->events[i];
            if(e.kind!=Event::CopyIssue)continue;
            if(!e.transfer_sequence||e.transfer_sequence>n.transfer)return Reason::InvalidReference;
            const auto& tr=storage_->transfers[uint32_t(e.transfer_sequence-1)];
            if(tr.submission!=1)return Reason::InvalidReference;
            if(!payload_add(result.raw_issued,tr.bytes))return Reason::Overflow;
            ++raw_issues;
        }
        result.raw_matches=issues==raw_issues&&payload_same(result.raw_issued,book_.issued())
            &&payload_same(result.raw_issued,result.totals.issued);
        return result.raw_matches?Reason::None:Reason::InvalidReference;
    }
    void finalize() noexcept {
        if(control_.state()!=State::Sealed||summarized_)return;
        Summary next{};next.validation=scan_summary(next);
        if(next.validation==Reason::None){
            // All categories were checked globally in a read-only pass.
            // Nonnegative bucket subsets cannot exceed those sums. No observer
            // runs between passes; no partial buckets become visible.
            for(auto& b:storage_->buckets)b=Bucket{};
            const auto n=book_.counts();
            for(uint32_t i=0;i<n.transfer;++i){const auto& tr=storage_->transfers[i];
                (void)bucket_add(storage_->buckets[bucket_index(tr)],categories(tr));}
            for(uint32_t i=0;i<n.use;++i){const auto& u=storage_->uses[i];
                if(u.binding!=Binding::Bound||u.transfer_sequence)continue;
                const auto p=storage_->layout[u.key.layer].bytes;Payload logical;
                (void)mul(p.gate,u.entries,logical.gate);(void)mul(p.up,u.entries,logical.up);
                (void)mul(p.down,u.entries,logical.down);
                (void)payload_add(storage_->buckets[u.key.layer*32+uint32_t(Cause::Warm)*4
                    +preexisting_bucket_origin].preexisting,logical);
            }
        }else{
            // Preserve the first terminal reason and publish no partial metrics.
            const auto why=next.validation;next=Summary{};next.validation=why;
        }
        summary_=next;summarized_=true;
    }
    bool admit(uint64_t n,uint64_t tm,const ArenaInput& arena,Limits limit,Allocator allocator) noexcept {
        if(!wants_admission())return false;
        auto reject=[&](Reason why){control_.reject(why,Api::Prefill,book_.counts());return false;};
        LayoutResult layout;const auto valid=validate_layout(arena,layout);
        if(valid!=Reason::None)return reject(valid);
        Bounds sizing;const auto sized=bounds(n,tm,layout.moe_layers,control_.d_,arena.experts,sizing);
        if(sized!=Reason::None)return reject(sized);
        CapacityBook candidate(limit);if(!candidate.valid_limits())return reject(Reason::BadConfiguration);
        if(sizing.calls>limit.count.call)return reject(Reason::CallCapacity);
        if(sizing.uses>limit.count.use)return reject(Reason::UseCapacity);
        uint32_t seeds=0;for(uint32_t s=0;s<arena.slots;++s)seeds+=arena.inverse[s]>=0;
        Need need;need.count.life=seeds;need.generations=seeds;Prepared plan;
        const auto prepared=candidate.prepare(need,plan);if(prepared!=Reason::None)return reject(prepared);
        // Worst-case bound for the whole run; refuse now rather than stop midway.
        Worst worst;const auto bounded=worst_case(n,tm,layout.moe_layers,control_.d_,arena.experts,arena.slots,seeds,worst);
        if(bounded!=Reason::None)return reject(bounded);
        if(worst.transfers>limit.count.transfer)return reject(Reason::TransferCapacity);
        if(worst.lives>limit.count.life)return reject(Reason::LifeCapacity);
        if(worst.events>limit.count.event)return reject(Reason::EventCapacity);
        // The latch is set before allocation, not after attach. Never retry.
        allocation_attempted_=true;std::unique_ptr<Storage> memory(allocator());
        if(!memory)return reject(Reason::AllocationFailure);
        memory->layout=layout.layer;uint32_t life=0;
        for(uint32_t s=0;s<arena.slots;++s){const auto key=arena.inverse[s];if(key<0)continue;
            const auto layer=uint32_t(key)/arena.experts,expert=uint32_t(key)%arena.experts;
            OwnerLife seed;seed.key={control_.run_id(),1,s,layer,expert,0};seed.flags=preexisting_owner;
            memory->lives[life]=seed;memory->slots[s]={1,life,layer,expert,preexisting_owner,0};++life;
        }
        if(!candidate.commit(plan))return reject(Reason::StaleTransition);
        book_=candidate;layers_=arena.layers;experts_=arena.experts;slots_=arena.slots;
        storage_=std::move(memory);control_.admitted_=true;return true;
    }
public:
    explicit Recorder(Request request={}) noexcept:control_(request) {}
    const ApiControl& control() const noexcept{return control_;}
    bool wants_admission() const noexcept{return control_.state()==State::Armed&&control_.open_ok_
        &&control_.depth()==0&&!control_.prefill_attempt_&&!control_.admitted_&&!allocation_attempted_;}
    bool wants_work() const noexcept{return storage_&&control_.state()==State::Capturing&&control_.window_counting()&&control_.depth()!=0;}
    bool wants_cleanup() const noexcept{return storage_&&control_.state()==State::CleanupOnly;}
    bool admit_prefill(uint64_t n,uint64_t tm,const ArenaInput& arena,Limits limit={}) noexcept {
        return admit(n,tm,arena,limit,allocate);
    }
    // Option / env adapter (addendum section 5). `violations` is a config::
    // mask computed by the engine from EngineOptions and getenv presence;
    // non-zero rejects before any layout is built. `shape` records the fixed
    // direct / staged / prefetch shape bits for the view.
    bool reject_configuration(uint32_t violations) noexcept {
        if(!wants_admission()||!violations)return false;
        violations_=violations;control_.reject(Reason::BadConfiguration,Api::Prefill,book_.counts());return true;
    }
    bool reject_admission(Reason why) noexcept {
        if(!wants_admission())return false;
        control_.reject(why==Reason::None?Reason::BadConfiguration:why,Api::Prefill,book_.counts());return true;
    }
    bool admit_prefill(uint64_t n,uint64_t tm,const ArenaInput& arena,uint32_t shape,Limits limit) noexcept {
        if(!admit(n,tm,arena,limit,allocate))return false;
        shape_=shape;return true;
    }
    uint32_t config_violations() const noexcept{return violations_;} uint32_t shape() const noexcept{return shape_;}
    Entry enter(Api api) noexcept{
        if(api==Api::Prefill&&control_.state()==State::Armed&&control_.admitted_&&!storage_)
            control_.reject(Reason::AllocationFailure,api,book_.counts());
        return control_.enter(api,book_.counts());}
    void exit(Entry& e,bool success) noexcept{
        // Snapshot this boundary only after a successful, uninterrupted target
        // prefill. A callback exclusion must not manufacture this observation.
        if(e.counted&&e.accepted&&e.api==Api::Prefill&&success&&wants_work()){
            for(uint32_t i=0;i<book_.counts().transfer;++i){auto& tr=storage_->transfers[i];
                if(tr.submission==1&&!tr.prefill_selected)tr.flags|=prefill_end_unselected;}
        }
        control_.exit(e,success,book_.counts());finalize();
    }
    void reset_begin(ResetCause cause=ResetCause::PublicReset) noexcept{control_.reset_begin(cause,book_.counts());}
    void explicit_stop() noexcept{control_.explicit_stop(book_.counts());finalize();}
    // Externally serialized with every Engine/Recorder operation. Publish to
    // other readers using caller synchronization; keep owner alive and do not
    // reopen while a reader holds these pointers. This does not observe CUDA.
    View view() const noexcept {
        View v;v.state=control_.state();v.reason=control_.reason();v.diagnostic=control_.diagnostic_reason();
        v.terminal_api=control_.terminal_api();v.steps=control_.steps();v.run_id=control_.run_id();
        v.config_violations=violations_;v.shape=shape_;v.prefix=book_.counts();
        v.cutoff=control_.cutoff();v.stop_prefix=control_.stop_prefix();
        v.ready=v.state==State::Rejected||(v.state==State::Sealed&&summarized_);
        if(v.state==State::Sealed&&summarized_){v.summary=&summary_;
            if(summary_.validation==Reason::None)v.buckets=storage_->buckets.data();}
        return v;
    }
    const Storage* storage() const noexcept{return storage_.get();} Counts counts() const noexcept{return book_.counts();}
    Payload issued() const noexcept{return book_.issued();}
    bool append(const Transition& t) noexcept {
        if(control_.state()==State::Off||control_.state()==State::Armed||control_.state()==State::Rejected||control_.state()==State::Sealed||control_.state()==State::CaptureStopped) return false;
        const auto before=book_.counts();
        auto fail=[&](Reason r){control_.stop(r,before);return false;};
        if(!storage_)return fail(Reason::AllocationFailure);
        if(control_.state()==State::CleanupOnly) {
            if(!t.cleanup||t.lives.size||t.transfers.size||t.calls.size||t.uses.size||t.generations||t.issued.gate||t.issued.up||t.issued.down) return false;
            for(auto n:t.tickets.ticket) if(n) return false;
        } else if(!control_.window_counting()||t.cleanup) return false;
        if(!valid_span(t.lives)||!valid_span(t.transfers)||!valid_span(t.calls)||!valid_span(t.uses)||!valid_span(t.events)||!valid_span(t.slots)||t.slots.size>slots_) return fail(Reason::InvalidReference);
        Need need{{t.lives.size,t.transfers.size,t.calls.size,t.uses.size,t.events.size},t.generations,t.issued,t.tickets};
        Prepared prepared;const auto capacity=book_.prepare(need,prepared);if(capacity!=Reason::None)return fail(capacity);
        const Counts end{before.life+t.lives.size,before.transfer+t.transfers.size,before.call+t.calls.size,before.use+t.uses.size,before.event+t.events.size};
        auto life=[&](uint32_t n)->const OwnerLife& {return n<before.life?storage_->lives[n]:t.lives.data[n-before.life];};
        auto transfer=[&](uint32_t n)->const Transfer& {return n<before.transfer?storage_->transfers[n]:t.transfers.data[n-before.transfer];};
        auto call=[&](uint32_t n)->const Call& {return n<before.call?storage_->calls[n]:t.calls.data[n-before.call];};
        auto effective_slot=[&](uint32_t n)->const SlotState& {
            for(uint32_t i=0;i<t.slots.size;++i)if(t.slots.data[i].index==n)return t.slots.data[i].after;
            return storage_->slots[n];};
        auto effectively_closed=[&](uint32_t n){
            if(life(n).closed)return true;
            for(uint32_t i=0;i<t.events.size;++i)if(t.events.data[i].kind==Event::OwnerClose&&t.events.data[i].life==n)return true;
            return false;};
        auto key_valid=[&](const Key& k){return k.run==control_.run_id()&&k.run&&k.generation&&k.slot<slots_&&k.layer<layers_&&k.expert<experts_&&storage_->layout[k.layer].blob;};
        // N-P2-3: a new life starts open and is never preexisting (only the
        // admission seed is); its transfer, if any, is created with it.
        for(uint32_t i=0;i<t.lives.size;++i){const auto& x=t.lives.data[i];if(!key_valid(x.key)||(x.current_transfer!=no_index&&(x.current_transfer<before.transfer||x.current_transfer>=end.transfer))
            ||x.flags||x.closed||x.retention_end||x.born>uint64_t(end.event)+1)return fail(Reason::InvalidReference);}
        for(uint32_t i=0;i<t.transfers.size;++i){const auto& x=t.transfers.data[i];
            if(!key_valid(x.key)||x.life>=end.life||!same(x.key,life(x.life).key)||x.sequence!=uint64_t(before.transfer)+i+1||x.lane>=lanes||x.phase>1||uint32_t(x.cause)>=8||x.origin>=4||x.submission!=0)return fail(Reason::InvalidReference);
            // N-P2-3: a transfer belongs to a life created in the same transition
            // (never to a seeded or older life), and every projected field starts at zero.
            if(x.life<before.life||x.host_stage||x.flags||x.wrapper||x.issue_ticket||x.prefill_selected||x.decode_selected
               ||x.unknown_uses||x.pending_uses||x.retention_close)return fail(Reason::InvalidReference);
            for(auto ticket:x.copy_stamp.ticket)if(ticket)return fail(Reason::InvalidReference);
            const auto& owner=effective_slot(x.key.slot);
            if(owner.life!=x.life||owner.generation!=x.key.generation||owner.layer!=x.key.layer||owner.expert!=x.key.expert||effectively_closed(x.life))return fail(Reason::InvalidReference);
            const auto p=storage_->layout[x.key.layer].bytes;if(x.bytes.gate!=p.gate||x.bytes.up!=p.up||x.bytes.down!=p.down)return fail(Reason::InvalidReference);
        }
        for(uint32_t i=0;i<t.calls.size;++i){const auto& x=t.calls.data[i];if(x.sequence!=uint64_t(before.call)+i+1||x.layer>=layers_||x.phase>1||x.execution>1||x.union_size>experts_||!storage_->layout[x.layer].blob)return fail(Reason::InvalidReference);}
        for(uint32_t i=0;i<t.uses.size;++i){const auto& x=t.uses.data[i];
            if(!x.entries||!x.call_sequence||x.call_sequence>end.call||uint32_t(x.phase)>1||uint32_t(x.binding)>1||uint32_t(x.use)>2||uint32_t(x.phase)!=call(uint32_t(x.call_sequence-1)).phase)return fail(Reason::InvalidReference);
            if(x.binding==Binding::Unbound){if(x.transfer_sequence)return fail(Reason::InvalidReference);}
            else {
                if(!key_valid(x.key)||x.transfer_sequence>end.transfer)return fail(Reason::InvalidReference);
                if(x.transfer_sequence){const auto& tr=transfer(uint32_t(x.transfer_sequence-1));const auto& owner=effective_slot(x.key.slot);
                    if(!same(x.key,tr.key)||owner.life!=tr.life||owner.generation!=x.key.generation
                        ||owner.layer!=x.key.layer||owner.expert!=x.key.expert||effectively_closed(tr.life))return fail(Reason::InvalidReference);}
                else {const auto& owner=effective_slot(x.key.slot);
                    if(owner.life>=end.life||owner.generation!=x.key.generation||!same(x.key,life(owner.life).key)
                        ||!(life(owner.life).flags&preexisting_owner)||life(owner.life).current_transfer!=no_index||effectively_closed(owner.life))return fail(Reason::InvalidReference);}
            }
        }
        for(uint32_t i=0;i<t.events.size;++i){const auto& x=t.events.data[i];
            if(x.sequence!=uint64_t(before.event)+i+1||uint32_t(x.kind)>uint32_t(Event::UsePending)||(x.slot!=no_index&&x.slot>=slots_)||(x.life!=no_index&&x.life>=end.life)||(x.call!=no_index&&x.call>=end.call)||x.transfer_sequence>end.transfer)return fail(Reason::InvalidReference);
            if(control_.state()==State::CleanupOnly){const auto cut=control_.cutoff();
                const bool allowed=x.kind==Event::CleanupProof||x.kind==Event::OwnerClose||x.kind==Event::RetentionClose
                    ||(x.kind>=Event::FenceRecord&&x.kind<=Event::FenceSyncFailed);
                // A proof is about a stream or an event, not about one transfer
                // (C-P2-3): it is identified by lane / fence in its argument and
                // by its frontier, and must not name a slot, life or call.
                const bool fence_kind=x.kind>=Event::FenceRecord&&x.kind<=Event::FenceSyncFailed;
                const bool identified=(x.transfer_sequence&&x.transfer_sequence<=cut.transfer)
                    ||((x.kind==Event::OwnerClose||x.kind==Event::RetentionClose)&&x.life!=no_index&&x.life<cut.life)
                    ||(fence_kind&&!x.transfer_sequence&&x.slot==no_index&&x.life==no_index&&x.call==no_index);
                if(!allowed||!identified||(x.life!=no_index&&x.life>=cut.life))return fail(Reason::InvalidReference);
            }
        }
        uint64_t generation_count=0;
        for(uint32_t i=0;i<t.slots.size;++i){const auto& x=t.slots.data[i];
            if(x.index>=slots_||x.after.generation<storage_->slots[x.index].generation||x.after.layer>=layers_||x.after.expert>=experts_||(x.after.life!=no_index&&(x.after.life>=end.life||life(x.after.life).key.slot!=x.index||life(x.after.life).key.generation!=x.after.generation||life(x.after.life).key.layer!=x.after.layer||life(x.after.life).key.expert!=x.after.expert)))return fail(Reason::InvalidReference);
            const auto previous=storage_->slots[x.index].generation;
            const auto previous_life=storage_->slots[x.index].life;
            if(previous_life!=no_index&&previous_life!=x.after.life){
                if(previous_life>=before.life)return fail(Reason::InvalidReference);
                bool closed=storage_->lives[previous_life].closed!=0;
                for(uint32_t j=0;j<t.events.size;++j)if(t.events.data[j].kind==Event::OwnerClose
                    &&t.events.data[j].life==previous_life&&t.events.data[j].argument)closed=true;
                if(!closed)return fail(Reason::InvalidReference);
            }
            if(control_.state()==State::CleanupOnly&&(x.after.life!=no_index||x.after.generation!=previous
                ||storage_->slots[x.index].life==no_index||storage_->slots[x.index].life>=control_.cutoff().life))return fail(Reason::InvalidReference);
            if(x.after.life!=no_index&&x.after.life!=storage_->slots[x.index].life&&x.after.generation==previous)return fail(Reason::InvalidReference);
            if(x.after.generation!=previous){if(previous==UINT64_MAX)return fail(Reason::Overflow);if(x.after.generation!=previous+1)return fail(Reason::InvalidReference);++generation_count;}
            for(uint32_t j=0;j<i;++j)if(t.slots.data[j].index==x.index)return fail(Reason::InvalidReference);
        }
        if(t.generations!=generation_count)return fail(Reason::InvalidReference);
        for(uint32_t i=0;i<t.lives.size;++i){
            bool owned=false;
            for(uint32_t j=0;j<t.slots.size;++j)if(t.slots.data[j].after.life==before.life+i)owned=true;
            if(!owned)return fail(Reason::InvalidReference);
            const auto index=t.lives.data[i].current_transfer;
            if(index!=no_index&&(transfer(index).life!=before.life+i||!same(transfer(index).key,t.lives.data[i].key)))return fail(Reason::InvalidReference);
        }
        for(uint32_t i=0;i<t.uses.size;++i){const auto& x=t.uses.data[i];
            if(x.binding==Binding::Bound&&x.key.layer!=call(uint32_t(x.call_sequence-1)).layer)return fail(Reason::InvalidReference);
        }
        Payload raw_issued{};
        for(uint32_t i=0;i<t.events.size;++i){const auto& x=t.events.data[i];
            if(x.transfer_sequence){const auto& tr=transfer(uint32_t(x.transfer_sequence-1));
                if((x.life!=no_index&&x.life!=tr.life)||(x.slot!=no_index&&x.slot!=tr.key.slot))return fail(Reason::InvalidReference);
            }
            if(x.kind==Event::OwnerClose){
                if(x.life==no_index||!x.argument||life(x.life).closed)return fail(Reason::InvalidReference);
                for(uint32_t j=0;j<i;++j)if(t.events.data[j].kind==x.kind&&t.events.data[j].life==x.life)return fail(Reason::InvalidReference);
            }
            if(x.kind==Event::RetentionClose){
                if((x.life==no_index&&!x.transfer_sequence)||!x.argument
                    ||(x.life!=no_index&&life(x.life).retention_end)
                    ||(x.transfer_sequence&&transfer(uint32_t(x.transfer_sequence-1)).retention_close))return fail(Reason::InvalidReference);
                for(uint32_t j=0;j<i;++j){const auto& old=t.events.data[j];if(old.kind==x.kind
                    &&((x.life!=no_index&&old.life==x.life)||(x.transfer_sequence&&old.transfer_sequence==x.transfer_sequence)))return fail(Reason::InvalidReference);}
            }
            if(x.kind==Event::HostStageBegin||x.kind==Event::HostStageReturned||x.kind==Event::HostStageFailed){
                if(!x.transfer_sequence||transfer(uint32_t(x.transfer_sequence-1)).submission)return fail(Reason::InvalidReference);
                auto stage=transfer(uint32_t(x.transfer_sequence-1)).host_stage;
                for(uint32_t j=0;j<i;++j){const auto& old=t.events.data[j];if(old.transfer_sequence!=x.transfer_sequence)continue;
                    if(old.kind==Event::CopyIssue||old.kind==Event::CopyIssueFailed)return fail(Reason::InvalidReference);
                    if(old.kind==Event::HostStageBegin)stage=1;
                    if(old.kind==Event::HostStageReturned)stage=2;
                    if(old.kind==Event::HostStageFailed)stage=3;}
                if((x.kind==Event::HostStageBegin&&stage!=0)||(x.kind!=Event::HostStageBegin&&stage!=1))return fail(Reason::InvalidReference);
            }
            if(x.kind==Event::CopyIssueFailed){
                if(!x.transfer_sequence||transfer(uint32_t(x.transfer_sequence-1)).submission)return fail(Reason::InvalidReference);
                for(uint32_t j=0;j<i;++j){const auto& old=t.events.data[j];if(old.transfer_sequence==x.transfer_sequence
                    &&(old.kind==Event::CopyIssue||old.kind==Event::CopyIssueFailed))return fail(Reason::InvalidReference);}
            }
            if((x.kind==Event::UseAttempt||x.kind==Event::UsePending)&&x.call==no_index)return fail(Reason::InvalidReference);
            // These are raw proof observations, not certification or a
            // completion projection. B3 supplies checked frontier builders.
            if(x.kind>=Event::FenceRecord&&x.kind<=Event::FenceSyncFailed){
                const bool stream=stream_sync_of(x.argument),sync=x.kind==Event::FenceSync||x.kind==Event::FenceSyncFailed;
                if((x.argument>>41)||lane_of(x.argument)>=lanes||(stream?(!sync||fence_of(x.argument)!=0):fence_of(x.argument)>=fences))
                    return fail(Reason::InvalidReference);
            }
            if(x.kind==Event::CopyIssue){
                if(!x.transfer_sequence)return fail(Reason::InvalidReference);
                if(transfer(uint32_t(x.transfer_sequence-1)).submission!=0)return fail(Reason::InvalidReference);
                auto stage=transfer(uint32_t(x.transfer_sequence-1)).host_stage;
                for(uint32_t j=0;j<i;++j){const auto& old=t.events.data[j];if(old.transfer_sequence!=x.transfer_sequence)continue;
                    if(old.kind==Event::HostStageBegin)stage=1;
                    if(old.kind==Event::HostStageReturned)stage=2;
                    if(old.kind==Event::HostStageFailed)stage=3;}
                if(stage!=0&&stage!=2)return fail(Reason::InvalidReference);
                for(uint32_t j=0;j<i;++j)if((t.events.data[j].kind==Event::CopyIssue||t.events.data[j].kind==Event::CopyIssueFailed)&&t.events.data[j].transfer_sequence==x.transfer_sequence)return fail(Reason::InvalidReference);
                const auto payload=transfer(uint32_t(x.transfer_sequence-1)).bytes;
                if(!add(raw_issued.gate,payload.gate,raw_issued.gate)||!add(raw_issued.up,payload.up,raw_issued.up)||!add(raw_issued.down,payload.down,raw_issued.down))return fail(Reason::Overflow);
            }
        }
        if(raw_issued.gate!=t.issued.gate||raw_issued.up!=t.issued.up||raw_issued.down!=t.issued.down)return fail(Reason::InvalidReference);
        // External serialization: no observer/callback between preparation and
        // commit; every remaining write is a checked, nonthrowing POD copy.
        if(!book_.commit(prepared))return fail(Reason::StaleTransition);
        auto copy=[](auto& table,uint32_t start,auto span){if(span.size)std::memmove(table.data()+start,span.data,sizeof(*span.data)*span.size);};
        copy(storage_->lives,before.life,t.lives);copy(storage_->transfers,before.transfer,t.transfers);
        copy(storage_->calls,before.call,t.calls);copy(storage_->uses,before.use,t.uses);copy(storage_->events,before.event,t.events);
        for(uint32_t i=0;i<t.slots.size;++i)storage_->slots[t.slots.data[i].index]=t.slots.data[i].after;
        for(uint32_t i=0;i<t.events.size;++i){const auto& e=t.events.data[i];
            if(e.kind==Event::OwnerClose)storage_->lives[e.life].closed=e.argument;
            if(e.kind==Event::RetentionClose){if(e.life!=no_index)storage_->lives[e.life].retention_end=e.argument;
                if(e.transfer_sequence)storage_->transfers[uint32_t(e.transfer_sequence-1)].retention_close=e.argument;}
            if(e.transfer_sequence){auto& tr=storage_->transfers[uint32_t(e.transfer_sequence-1)];
                if(e.kind==Event::CopyIssue)tr.submission=1;
                if(e.kind==Event::CopyIssueFailed)tr.submission=2;
                if(e.kind==Event::HostStageBegin)tr.host_stage=1;
                if(e.kind==Event::HostStageReturned)tr.host_stage=2;
                if(e.kind==Event::HostStageFailed)tr.host_stage=3;}
        }
        return true;
    }
};
// Fixed typed associated objects + validation permutation scratch. This is a
// layout budget, not a claim about OS working set or allocator internals.
constexpr uint64_t associated_bytes=sizeof(Recorder)+sizeof(Prepared)+sizeof(Transition)+2*sizeof(LayoutResult)+max_experts
    +sizeof(Need)+3*sizeof(Counts)+sizeof(Numbers)+2*sizeof(Payload)+sizeof(SlotWrite)+sizeof(Request)+sizeof(Entry)
    +sizeof(Bounds)+sizeof(Fence)+2*sizeof(Frontier)+sizeof(Summary)+sizeof(Bucket)+sizeof(View)+sizeof(bucket_fields);
static_assert(associated_bytes<=8192,"associated state exceeds approved 8192-byte allowance");
static_assert(sizeof(Storage)+associated_bytes<=budget_bytes,"telemetry exceeds 64MiB; stop and report");
} // namespace strata::glm::telemetry
