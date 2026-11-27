#pragma once
#include "strata/glm/expert_telemetry.hpp"
#include <utility>

namespace strata::glm::telemetry {
// CPU observers. Callers check the nullable recorder and wants_* before
// resolving runtime pointers, layouts or arguments (STRATA_TRANSFER_WORK in
// expert_transfer_observer.hpp does this). No observer changes runtime state.
//
// Raw Events per entry (cost:: in expert_telemetry.hpp; asserted by CPU tests):
//   reserve 0..1 (OwnerClose of the evicted life)   issue 1   release 0..1
//   retire_closed_unselected 1 (CPU schema builder; not connected to Engine)
//   begin_call / intent / bind 0 (records)           use_attempt 1, use_returned 1 per call
//   host_begin / host_returned 0 (Transfer.host_stage), host_failed 1
//   record / wait / event sync: success 0 (Fence / tail / observed), failure 1
//   stream sync 1 (success or failure)
class HookWriter {
    Recorder& r_;
    bool fail(Reason reason=Reason::InvalidReference) noexcept {
        r_.control_.stop(reason,r_.counts());return false;
    }
    RawEvent event(Event kind,uint64_t transfer=0) const noexcept {
        RawEvent e;e.kind=kind;e.sequence=uint64_t(r_.counts().event)+1;
        e.transfer_sequence=transfer;return e;
    }
    bool append(RawEvent& e,bool cleanup=false) noexcept {
        Transition t;t.events={&e,1};t.cleanup=cleanup;return r_.append(t);
    }
    bool valid(const StagedRef& ref) const noexcept {
        const auto s=r_.storage();
        return s&&ref.slot<r_.slots_&&ref.life<r_.counts().life&&ref.transfer<r_.counts().transfer
            &&s->transfers[ref.transfer].sequence==ref.transfer_sequence
            &&s->transfers[ref.transfer].life==ref.life
            &&s->transfers[ref.transfer].key.slot==ref.slot
            &&s->transfers[ref.transfer].key.generation==ref.generation;
    }
    bool current(const StagedRef& ref) const noexcept {
        if(!valid(ref))return false;
        const auto& slot=r_.storage_->slots[ref.slot];
        return slot.life==ref.life&&slot.generation==ref.generation&&!r_.storage_->lives[ref.life].closed;
    }
    // The newest Call; selection, binding and use results only ever touch it,
    // which keeps the uses of one call contiguous (Call.first_use).
    bool latest(uint32_t call) const noexcept {
        const auto counts=r_.counts();if(call>=counts.call||call+1!=counts.call)return false;
        const auto& c=r_.storage_->calls[call];
        return c.first_use<=counts.use&&counts.use-c.first_use==c.union_size;
    }
    bool use_result(uint32_t call,bool returned) noexcept {
        if(!r_.wants_work())return false;
        if(!latest(call))return fail();
        const auto counts=r_.counts();auto& st=*r_.storage_;const auto& c=st.calls[call];
        // Check every use of the call first; nothing is written on a refusal.
        for(uint32_t i=0;i<c.union_size;++i){const auto& u=st.uses[c.first_use+i];
            if(u.binding!=Binding::Bound)return fail();
            const auto& s=st.slots[u.key.slot];
            if(s.generation!=u.key.generation||s.life>=counts.life
               ||st.lives[s.life].closed||!same(st.lives[s.life].key,u.key))return fail();
            if((!returned&&u.use!=Use::NotReached)||(returned&&u.use!=Use::PendingUnknown))return fail();
            if(u.transfer_sequence){const auto& tr=st.transfers[uint32_t(u.transfer_sequence-1)];
                if(returned&&!tr.pending_uses)return fail();
                if((returned?tr.unknown_uses:tr.pending_uses)==UINT64_MAX)return fail(Reason::Overflow);}
        }
        // One Raw Event per call; argument = number of uses it covers.
        auto e=event(returned?Event::WrapperUnknown:Event::UseAttempt);e.call=call;e.argument=c.union_size;
        if(!append(e))return false;
        for(uint32_t i=0;i<c.union_size;++i){auto& u=st.uses[c.first_use+i];
            u.use=returned?Use::WrapperReturnedUnknown:Use::PendingUnknown;
            if(u.transfer_sequence){auto& tr=st.transfers[uint32_t(u.transfer_sequence-1)];
                if(returned){--tr.pending_uses;++tr.unknown_uses;}else ++tr.pending_uses;}
        }
        return true;
    }
public:
    using Proof=ProofOp;
    explicit HookWriter(Recorder& recorder) noexcept:r_(recorder) {}
    // ---- phase / chunk (C-P2-8). The phase is never a caller's choice.
    Phase phase() const noexcept{return r_.control().phase();}
    // Set at each prompt chunk / step before its first hook: chunk ordinal and
    // token offset. The scratch-based entries below read it.
    void mark(uint64_t chunk,uint64_t position) noexcept {
        if(!r_.wants_work())return;
        r_.scratch_.chunk=chunk;r_.scratch_.position=position;
    }
    // ---- H06: owner preparation, checked against the runtime owner (C-P2-7).
    // `runtime_owned` / layer / expert are what lru_take_slot read from
    // pool_key before overwriting it. A disagreement with the diagnostic
    // mirror means an owner change bypassed the hooks: the capture stops.
    bool prepare_owner(uint32_t slot,bool runtime_owned,uint32_t runtime_layer,uint32_t runtime_expert,
                       OwnerPreparation& out) noexcept {
        if(!r_.wants_work())return false;
        if(slot>=r_.slots_)return fail();
        const auto& s=r_.storage_->slots[slot];const bool owned=s.life!=no_index;
        if(owned!=runtime_owned||(owned&&(s.layer!=runtime_layer||s.expert!=runtime_expert)))
            return fail(Reason::MirrorMismatch);
        out={slot,s.life,s.layer,s.expert,s.generation};return true;
    }
    // Scratch form for a hook inside lru_take_slot: the preparation is kept in
    // the recorder until the caller's reserve(slot, ...) consumes it.
    bool prepare_owner(uint32_t slot,bool runtime_owned,uint32_t runtime_layer,uint32_t runtime_expert) noexcept {
        if(!r_.wants_work())return false;
        r_.scratch_.owner=OwnerPreparation{};
        return prepare_owner(slot,runtime_owned,runtime_layer,runtime_expert,r_.scratch_.owner);
    }
    // ---- H09: close old ownership, advance generation, and reserve exactly one
    // payload in a single checked append. The reservation itself is the
    // Transfer record (submission 0); the only Raw Event is the OwnerClose of
    // the evicted life.
    bool reserve(const OwnerPreparation& old,uint32_t layer,uint32_t expert,
                 Phase phase,uint64_t chunk,Cause cause,uint32_t origin,StagedRef& out) noexcept {
        if(!r_.wants_work())return false;
        if(old.slot>=r_.slots_||layer>=r_.layers_||expert>=r_.experts_||origin>=uint32_t(Origin::Reserved))return fail();
        if(phase!=r_.control().phase())return fail();
        const auto& slot=r_.storage_->slots[old.slot];
        if(slot.life!=old.life||slot.generation!=old.generation)return fail();
        if(old.generation==UINT64_MAX)return fail(Reason::Overflow);
        const auto counts=r_.counts();
        OwnerLife life;life.key={r_.control().run_id(),old.generation+1,old.slot,layer,expert,0};
        life.born=uint64_t(counts.event)+1;life.current_transfer=counts.transfer;
        Transfer transfer;transfer.key=life.key;transfer.life=counts.life;
        transfer.sequence=uint64_t(counts.transfer)+1;transfer.bytes=r_.storage_->layout[layer].bytes;
        transfer.phase=uint32_t(phase);transfer.chunk=chunk;transfer.cause=cause;transfer.origin=origin;
        SlotWrite write{old.slot,{life.key.generation,counts.life,layer,expert,0,0}};
        RawEvent close;uint32_t n=0;
        if(old.life!=no_index){close=event(Event::OwnerClose);close.life=old.life;
            close.slot=old.slot;close.argument=close.sequence;n=1;}
        Transition t;t.lives={&life,1};t.transfers={&transfer,1};t.slots={&write,1};
        t.events={&close,n};t.generations=1;
        if(!r_.append(t))return false;
        out={life.key.generation,transfer.sequence,old.slot,counts.life,counts.transfer,0};return true;
    }
    // Scratch form: consumes the preparation saved by prepare_owner(slot, ...),
    // uses the header's phase and the marked chunk, and keeps the new
    // reference as the current one for issue() / host_*() / staged_push().
    bool reserve(uint32_t slot,uint32_t layer,uint32_t expert,Cause cause,Origin origin) noexcept {
        if(!r_.wants_work())return false;
        auto& sc=r_.scratch_;sc.current=StagedRef{};
        if(sc.owner.slot!=slot)return fail(Reason::MirrorMismatch);
        const auto old=sc.owner;sc.owner=OwnerPreparation{};
        return reserve(old,layer,expert,r_.control().phase(),sc.chunk,cause,uint32_t(origin),sc.current);
    }
    // ---- H07. In cleanup the mirror may be stale (owner changes after the
    // cutoff are not recorded), so the runtime owner is compared only while
    // capturing.
    bool release(uint32_t slot) noexcept {
        const bool cleanup=r_.wants_cleanup();if(!r_.wants_work()&&!cleanup)return false;
        if(slot>=r_.slots_)return fail();
        const auto& s=r_.storage_->slots[slot];if(s.life==no_index)return true;
        auto e=event(Event::OwnerClose);e.slot=slot;e.life=s.life;e.argument=e.sequence;
        SlotWrite write{slot,s};write.after.life=no_index;
        Transition t;t.events={&e,1};t.slots={&write,1};t.cleanup=cleanup;return r_.append(t);
    }
    bool release(uint32_t slot,uint32_t runtime_layer,uint32_t runtime_expert) noexcept {
        const bool cleanup=r_.wants_cleanup();if(!r_.wants_work()&&!cleanup)return false;
        if(slot>=r_.slots_)return fail();
        const auto& s=r_.storage_->slots[slot];
        // A cleanup release must not borrow an unrelated mirrored owner when
        // excluded work has already replaced the runtime slot.
        if((!cleanup&&s.life==no_index)||(s.life!=no_index&&(s.layer!=runtime_layer||s.expert!=runtime_expert)))
            return fail(Reason::MirrorMismatch);
        return release(slot);
    }
    // ---- calls and selection. `phase` must equal the header's phase: a short
    // prefill tail on the decode kernels is Phase::Prefill + Execution::DecodeMmvq.
    uint32_t begin_call(uint32_t layer,Phase phase,Execution execution,uint64_t chunk,uint64_t position) noexcept {
        if(!r_.wants_work())return no_index;
        if(phase!=r_.control().phase())return fail(),no_index;
        Call c;c.sequence=uint64_t(r_.counts().call)+1;c.layer=layer;c.phase=uint32_t(phase);
        c.execution=uint32_t(execution);c.chunk=chunk;c.position=position;c.first_use=r_.counts().use;
        Transition t;t.calls={&c,1};const auto index=r_.counts().call;
        return r_.append(t)?index:no_index;
    }
    uint32_t begin_call(uint32_t layer,Execution execution) noexcept {
        if(!r_.wants_work())return no_index;
        return begin_call(layer,r_.control().phase(),execution,r_.scratch_.chunk,r_.scratch_.position);
    }
    // Router selection of one expert in the newest call: an Unbound IntentUse
    // record, no Raw Event. Returns the use index (first_use + ordinal).
    uint32_t intent(uint32_t call,uint32_t expert,uint32_t entries) noexcept {
        if(!r_.wants_work())return no_index;
        if(!latest(call)||expert>=r_.experts_||!entries)return fail(),no_index;
        auto& c=r_.storage_->calls[call];
        if(c.union_size>=r_.experts_||entries>UINT32_MAX-c.entries)return fail(Reason::Overflow),no_index;
        for(uint32_t i=0;i<c.union_size;++i)   // one use per expert per call
            if(r_.storage_->uses[c.first_use+i].key.expert==expert)return fail(),no_index;
        IntentUse u;u.call_sequence=c.sequence;u.entries=entries;u.phase=Phase(c.phase);
        u.key.layer=c.layer;u.key.expert=expert;
        Transition t;t.uses={&u,1};const auto index=r_.counts().use;
        if(!r_.append(t))return no_index;
        ++c.union_size;c.entries+=entries;return index;
    }
    uint32_t intent(uint32_t expert,uint32_t entries) noexcept {
        if(!r_.wants_work())return no_index;
        if(!r_.counts().call)return fail(),no_index;
        return intent(r_.counts().call-1,expert,entries);
    }
    uint32_t call_of(uint32_t use) const noexcept {
        return r_.storage()&&use<r_.counts().use?uint32_t(r_.storage()->uses[use].call_sequence-1):no_index;
    }
    // Saved when runtime installs the actual pointer, never rediscovered at
    // wrapper time. The existing IntentUse is updated in place; no Raw Event.
    // The instance must be preexisting or successfully issued.
    bool bind(uint32_t use,uint32_t slot) noexcept {
        if(!r_.wants_work())return false;
        if(use>=r_.counts().use||slot>=r_.slots_)return fail();
        auto& u=r_.storage_->uses[use];const auto& s=r_.storage_->slots[slot];
        if(u.binding!=Binding::Unbound||u.call_sequence!=r_.counts().call||s.life>=r_.counts().life
           ||s.layer!=u.key.layer||s.expert!=u.key.expert)return fail();
        const auto& life=r_.storage_->lives[s.life];
        if(life.closed||life.key.generation!=s.generation)return fail();
        const auto ti=life.current_transfer;uint64_t selected=0;
        if(ti!=no_index){if(ti>=r_.counts().transfer)return fail();
            const auto& tr=r_.storage_->transfers[ti];
            if(!same(tr.key,life.key)||tr.submission!=1)return fail();
            const auto prior=u.phase==Phase::Prefill?tr.prefill_selected:tr.decode_selected;
            if(!add(prior,u.entries,selected))return fail(Reason::Overflow);}
        else if(!(life.flags&preexisting_owner))return fail();
        u.key=life.key;u.binding=Binding::Bound;
        u.transfer_sequence=ti==no_index?0:r_.storage_->transfers[ti].sequence;
        if(ti!=no_index){auto& tr=r_.storage_->transfers[ti];
            if(u.phase==Phase::Prefill)tr.prefill_selected=selected;else tr.decode_selected=selected;}
        return true;
    }
    // Engine form: the ordinal is the group index in the order intent() was
    // called for the newest call, so no use-index table is needed.
    bool bind_group(uint32_t ordinal,uint32_t slot) noexcept {
        if(!r_.wants_work())return false;
        const auto counts=r_.counts();if(!counts.call||!latest(counts.call-1))return fail();
        const auto& c=r_.storage_->calls[counts.call-1];
        if(ordinal>=c.union_size)return fail();
        return bind(c.first_use+ordinal,slot);
    }
    // Before / after the expert wrapper of one MoE call. Every use of the call
    // is checked against the saved binding (slot generation, life, close)
    // first; the result stays Unknown. One Raw Event per call.
    bool use_attempt(uint32_t call) noexcept{return use_result(call,false);}
    bool use_returned(uint32_t call) noexcept{return use_result(call,true);}
    bool use_attempt() noexcept{return r_.wants_work()&&(r_.counts().call?use_result(r_.counts().call-1,false):fail());}
    bool use_returned() noexcept{return r_.wants_work()&&(r_.counts().call?use_result(r_.counts().call-1,true):fail());}
    // CPU schema builder for a fully closed, unselected instance. Ownership
    // close alone is not retention proof: the issued frontier must also be
    // observed and every selection/use counter must be empty. Engine does not
    // invoke this builder while source/wrapper coverage is uncertified.
    bool retire_closed_unselected(const StagedRef& ref) noexcept {
        if(!r_.wants_work()&&!r_.wants_cleanup())return false;
        if(!valid(ref))return fail();
        const auto& tr=r_.storage_->transfers[ref.transfer];
        const auto& life=r_.storage_->lives[ref.life];
        if(!life.closed||tr.submission!=1||tr.prefill_selected||tr.decode_selected
           ||tr.unknown_uses||tr.pending_uses||tr.retention_close||life.retention_end
           ||!covers(r_.storage_->observed,tr.copy_stamp))return fail();
        auto e=event(Event::RetentionClose,tr.sequence);e.life=ref.life;e.slot=ref.slot;e.argument=e.sequence;
        return append(e,r_.wants_cleanup());
    }
    // ---- host staging: Begin / Returned are Transfer.host_stage (1 / 2), not
    // Raw Events. Only a failure (exception out of CopyPool::copy) is an event.
    bool host_begin(const StagedRef& ref) noexcept {
        if(!r_.wants_work())return false;
        if(!current(ref))return fail();
        auto& tr=r_.storage_->transfers[ref.transfer];
        if(tr.origin!=uint32_t(Origin::Staged)||tr.submission||tr.host_stage)return fail();
        tr.host_stage=1;return true;
    }
    bool host_returned(const StagedRef& ref) noexcept {
        if(!r_.wants_work())return false;
        if(!current(ref))return fail();
        auto& tr=r_.storage_->transfers[ref.transfer];
        if(tr.submission||tr.host_stage!=1)return fail();
        tr.host_stage=2;return true;
    }
    bool host_failed(const StagedRef& ref) noexcept {
        if(!r_.wants_work())return false;
        if(!current(ref))return fail();
        auto e=event(Event::HostStageFailed,ref.transfer_sequence);e.life=ref.life;e.slot=ref.slot;return append(e);
    }
    bool host_stage(const StagedRef& ref,Event kind) noexcept {
        if(!r_.wants_work())return false;
        return kind==Event::HostStageBegin?host_begin(ref):kind==Event::HostStageReturned?host_returned(ref)
            :kind==Event::HostStageFailed?host_failed(ref):fail();
    }
    // ---- copy issue. Staged origin needs a returned host stage; a direct
    // origin must not have one.
    bool issue(const StagedRef& ref,uint32_t lane,bool success) noexcept {
        if(!r_.wants_work())return false;
        if(!current(ref)||lane>=lanes)return fail();
        auto& tr=r_.storage_->transfers[ref.transfer];
        if(tr.host_stage!=(tr.origin==uint32_t(Origin::Staged)?2u:0u))return fail();
        auto tail=r_.storage_->tail[lane];uint64_t ticket=0;
        if(success&&!add(tail.ticket[lane],1,ticket))return fail(Reason::Overflow);
        auto e=event(success?Event::CopyIssue:Event::CopyIssueFailed,ref.transfer_sequence);
        e.life=ref.life;e.slot=ref.slot;
        Transition t;t.events={&e,1};
        if(success){tail.ticket[lane]=ticket;e.proof=tail;t.issued=tr.bytes;t.tickets.ticket[lane]=1;}
        if(!r_.append(t))return false;
        tr.lane=uint8_t(lane);if(success){tr.issue_ticket=ticket;tr.copy_stamp=tail;r_.storage_->tail[lane]=tail;}
        return true;
    }
    // ---- scratch (C-P2-8): the current reference and the staged list live in
    // the recorder / Storage, so the engine keeps no diagnostic locals.
    const StagedRef& current_ref() const noexcept{return r_.scratch_.current;}
    bool issue(uint32_t lane,bool success) noexcept{return r_.wants_work()&&issue(r_.scratch_.current,lane,success);}
    bool host_begin() noexcept{return r_.wants_work()&&host_begin(r_.scratch_.current);}
    bool host_returned() noexcept{return r_.wants_work()&&host_returned(r_.scratch_.current);}
    bool host_failed() noexcept{return r_.wants_work()&&host_failed(r_.scratch_.current);}
    // Storage.staged mirrors bpf_staged in the same order.
    bool staged_reset() noexcept{if(!r_.wants_work())return false;r_.scratch_.staged=r_.scratch_.cursor=0;return true;}
    uint32_t staged_count() const noexcept{return r_.scratch_.staged;}
    bool staged_push() noexcept {
        if(!r_.wants_work())return false;
        auto& sc=r_.scratch_;
        if(sc.staged>=max_experts||!current(sc.current))return fail();
        auto& entry=r_.storage_->staged[sc.staged];entry=sc.current;entry.stage=sc.staged;++sc.staged;return true;
    }
    bool staged_select(uint32_t index) noexcept {
        if(!r_.wants_work())return false;
        if(index>=r_.scratch_.staged)return fail();
        r_.scratch_.current=r_.storage_->staged[index];return true;
    }
    // Cursor form for a range-for over bpf_staged (no index variable on the
    // engine side): rewind before the loop, next at the top of each iteration.
    bool staged_rewind() noexcept{if(!r_.wants_work())return false;r_.scratch_.cursor=0;return true;}
    bool staged_next() noexcept {
        if(!r_.wants_work())return false;
        if(r_.scratch_.cursor>=r_.scratch_.staged)return fail();
        return staged_select(r_.scratch_.cursor++);
    }
    // ---- proofs. Record / wait / event sync successes update Fence, tail and
    // observed only. A Raw Event is appended for every stream sync and for
    // every failure; it carries operation, lane and fence in its argument and
    // names no transfer (a proof is about a stream or an event).
    bool proof(ProofOp operation,uint32_t lane,uint32_t fence,bool success) noexcept {
        const bool cleanup=r_.wants_cleanup();if(!r_.wants_work()&&!cleanup)return false;
        const bool stream=operation==ProofOp::StreamSync;if(stream)fence=0;
        if(lane>=lanes||fence>=fences||uint32_t(operation)>uint32_t(ProofOp::StreamSync))return fail();
        auto& st=*r_.storage_;
        Fence next=st.fence[fence];auto tail=st.tail[lane];auto observed=st.observed;
        Event kind;Reason reason=Reason::None;Frontier snapshot{};
        if(operation==ProofOp::Record){kind=success?Event::FenceRecord:Event::FenceRecordFailed;
            snapshot=tail;reason=record_proof(next,tail,success);}
        else if(operation==ProofOp::Wait){kind=success?Event::FenceWait:Event::FenceWaitFailed;
            snapshot=next.snapshot;reason=wait_proof(tail,next,success);}
        else {kind=success?Event::FenceSync:Event::FenceSyncFailed;
            if(!stream){if(success&&!next.valid)return fail();snapshot=next.snapshot;if(success)next.observed=1;}
            else snapshot=tail;
            reason=observe_proof(observed,snapshot,success);}
        if(success&&reason!=Reason::None)return fail(reason);
        if(!success||stream){
            auto e=event(kind);e.argument=fence_argument(operation,lane,fence);e.proof=snapshot;
            if(!append(e,cleanup))return false;
        }
        if(operation==ProofOp::Record)st.fence[fence]=next;
        if(success&&operation==ProofOp::Wait)st.tail[lane]=tail;
        if(success&&operation==ProofOp::EventSync){st.fence[fence]=next;st.observed=observed;}
        if(success&&stream)st.observed=observed;
        return true;
    }
    bool record(uint32_t lane,uint32_t fence,bool success) noexcept{return proof(ProofOp::Record,lane,fence,success);}
    bool wait(uint32_t lane,uint32_t fence,bool success) noexcept{return proof(ProofOp::Wait,lane,fence,success);}
    bool event_sync(uint32_t lane,uint32_t fence,bool success) noexcept{return proof(ProofOp::EventSync,lane,fence,success);}
    // An event sync observes whatever lane last recorded the event (the stage
    // ring alternates between xs and ss), so the caller has no lane to give.
    bool event_sync(uint32_t fence,bool success) noexcept{return proof(ProofOp::EventSync,lane::s,fence,success);}
    bool stream_sync(uint32_t lane,bool success) noexcept{return proof(ProofOp::StreamSync,lane,0,success);}
};
// Handed to the admission builder of PublicGuard. The builder runs only when
// the recorder wants admission; it checks options / env first, then builds
// the ArenaInput tables and calls admit() while they are alive.
class AdmissionGate {
    Recorder& r_;
public:
    explicit AdmissionGate(Recorder& recorder) noexcept:r_(recorder) {}
    bool reject(uint32_t violations) noexcept{return r_.reject_configuration(violations);}
    bool fail(Reason why=Reason::AllocationFailure) noexcept{return r_.reject_admission(why);}
    bool admit(uint64_t n,uint64_t tm,const ArenaInput& arena,uint32_t shape=0,Limits limit={}) noexcept {
        return r_.admit_prefill(n,tm,arena,shape,limit);
    }
};
class PublicGuard {
    Recorder* recorder_;Entry entry_{};bool success_=false;
public:
    PublicGuard(Recorder* recorder,Api api) noexcept:recorder_(recorder) {
        if(recorder_)entry_=recorder_->enter(api);
    }
    // Public text prefill (N-P2-7): admission and the API boundary are one
    // step. `build(AdmissionGate&)` must be noexcept; it is not called for a
    // null recorder or when no admission is pending (Off, Rejected, already
    // admitted, re-entry ...). If it neither admits nor rejects, the prefill
    // is rejected with AdmissionMissing by enter().
    template<class Build> PublicGuard(Recorder* recorder,Api api,Build&& build) noexcept:recorder_(recorder) {
        static_assert(noexcept(build(std::declval<AdmissionGate&>())),"the admission builder must be noexcept");
        if(!recorder_)return;
        if(api==Api::Prefill&&recorder_->wants_admission()){AdmissionGate gate(*recorder_);build(gate);}
        entry_=recorder_->enter(api);
    }
    bool result(bool value) noexcept {success_=value;return value;}
    ~PublicGuard() noexcept {if(recorder_)recorder_->exit(entry_,success_);}
    PublicGuard(const PublicGuard&)=delete;
    PublicGuard& operator=(const PublicGuard&)=delete;
};
// Scope of one CopyPool::copy call. Nothing is read or written unless the
// recorder exists and wants work; the reference is copied only then.
class HostStageGuard {
    Recorder* recorder_;uint64_t generation_,sequence_;uint32_t slot_,life_,transfer_;bool armed_=false,returned_=false;
    void arm(const StagedRef& ref) noexcept {
        if(!HookWriter(*recorder_).host_begin(ref))return;
        generation_=ref.generation;sequence_=ref.transfer_sequence;slot_=ref.slot;life_=ref.life;transfer_=ref.transfer;armed_=true;
    }
    StagedRef ref() const noexcept{return {generation_,sequence_,slot_,life_,transfer_,0};}
public:
    explicit HostStageGuard(Recorder* recorder) noexcept:recorder_(recorder) {   // the current scratch reference
        if(recorder_&&recorder_->wants_work())arm(HookWriter(*recorder_).current_ref());
    }
    HostStageGuard(Recorder* recorder,const StagedRef& ref) noexcept:recorder_(recorder) {
        if(recorder_&&recorder_->wants_work())arm(ref);
    }
    void returned() noexcept {
        returned_=true;
        if(armed_&&recorder_->wants_work())HookWriter(*recorder_).host_returned(ref());
    }
    ~HostStageGuard() noexcept {
        if(armed_&&!returned_&&recorder_->wants_work())HookWriter(*recorder_).host_failed(ref());
    }
    HostStageGuard(const HostStageGuard&)=delete;
    HostStageGuard& operator=(const HostStageGuard&)=delete;
};
// associated_bytes already contains sizeof(Recorder), i.e. the hook scratch.
constexpr uint64_t hook_associated_bytes=associated_bytes+sizeof(OwnerPreparation)+sizeof(StagedRef)
    +sizeof(HookWriter)+sizeof(PublicGuard)+sizeof(HostStageGuard)+sizeof(AdmissionGate)+2*sizeof(RawEvent)+sizeof(OwnerLife)
    +sizeof(Transfer)+sizeof(SlotWrite)+sizeof(Call)+sizeof(IntentUse)+sizeof(Fence)+2*sizeof(Frontier);
static_assert(hook_associated_bytes<=8192,
              "hook scratch exceeds approved associated allowance");
static_assert(sizeof(Storage)+hook_associated_bytes<=budget_bytes,"hook exceeds 64MiB; stop and report");
} // namespace strata::glm::telemetry
