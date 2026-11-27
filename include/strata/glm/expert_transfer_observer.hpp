#pragma once
// Macro adapters between the engine's ECK / note() call sites and HookWriter.
// Include after ECK, cudaError_t and expert_transfer_hooks.hpp are visible.
// `owner` is an object with a nullable `telemetry::Recorder* diag`.
#ifndef STRATA_TRANSFER_NOW
#define STRATA_TRANSFER_NOW() std::chrono::steady_clock::now()
#endif
// Names an observer / hook body may use (instead of the macro-internal ones).
//   STRATA_TRANSFER_RESULT  the saved cudaError_t of the observed expression
//   STRATA_TRANSFER_OK      that result == cudaSuccess
//   strata_w_               a HookWriter on (owner).diag
#define STRATA_TRANSFER_RESULT strata_transfer_result_
#define STRATA_TRANSFER_OK (strata_transfer_result_ == cudaSuccess)
#define STRATA_TRANSFER_ACTIVE(owner) \
    ((owner).diag && ((owner).diag->wants_work() || (owner).diag->wants_cleanup()))
#define STRATA_TRANSFER_OBSERVER_(owner, observer) { \
    ::strata::glm::telemetry::HookWriter strata_w_(*(owner).diag); (void) strata_w_; \
    static_assert(noexcept(observer), "a transfer observer must be noexcept"); \
    observer; }

// Hook bodies. Nothing in the variadic body is evaluated unless the nullable
// recorder exists and the light predicate holds (OFF / Armed / Rejected /
// CaptureStopped / Sealed: one pointer test, or pointer test + predicate).
#define STRATA_TRANSFER_WORK(owner, ...) do { \
    if ((owner).diag && (owner).diag->wants_work()) { \
        ::strata::glm::telemetry::HookWriter strata_w_(*(owner).diag); (void) strata_w_; \
        __VA_ARGS__; } \
} while (0)
#define STRATA_TRANSFER_WORK_OR_CLEANUP(owner, ...) do { \
    if (STRATA_TRANSFER_ACTIVE(owner)) { \
        ::strata::glm::telemetry::HookWriter strata_w_(*(owner).diag); (void) strata_w_; \
        __VA_ARGS__; } \
} while (0)

// ECK with an observer. The CUDA expression is evaluated exactly once and is
// stringified directly (#x of this macro's own argument, never through a
// nested ECK, so an object-like macro inside x is not expanded in the text).
// The result is saved before the observer; err / return are the original ones.
#define STRATA_TRANSFER_ECK(owner, x, observer) do { \
    const cudaError_t strata_transfer_result_ = (x); \
    if (STRATA_TRANSFER_ACTIVE(owner)) STRATA_TRANSFER_OBSERVER_(owner, observer) \
    if (strata_transfer_result_ != cudaSuccess) { \
        err = std::string(#x) + ": " + cudaGetErrorString(strata_transfer_result_); return false; \
    } \
} while (0)

// Timed variant: `start` is the caller's existing time point, `counter` the
// existing statistic. Inactive: identical to `ECK(x); counter += now - start`.
// Active: the end time is taken before the observer, so observer time is not
// added; a failed call adds nothing in either branch.
#define STRATA_TRANSFER_TIMED_ECK(owner, x, start, counter, observer) do { \
    const cudaError_t strata_transfer_result_ = (x); \
    if (!STRATA_TRANSFER_ACTIVE(owner)) { \
        if (strata_transfer_result_ != cudaSuccess) { \
            err = std::string(#x) + ": " + cudaGetErrorString(strata_transfer_result_); return false; \
        } \
        (counter) += std::chrono::duration<double, std::milli>(STRATA_TRANSFER_NOW() - (start)).count(); \
    } else { \
        const auto strata_transfer_end_ = STRATA_TRANSFER_NOW(); \
        STRATA_TRANSFER_OBSERVER_(owner, observer) \
        if (strata_transfer_result_ != cudaSuccess) { \
            err = std::string(#x) + ": " + cudaGetErrorString(strata_transfer_result_); return false; \
        } \
        (counter) += std::chrono::duration<double, std::milli>(strata_transfer_end_ - (start)).count(); \
    } \
} while (0)

// Expression form for call sites that have no `err` and cannot return, such as
// reset_sequence(): note(STRATA_TRANSFER_OBSERVE(*this, cudaStreamSynchronize(st), ...)).
// Evaluates x once and yields its unchanged cudaError_t; nothing is thrown.
#define STRATA_TRANSFER_OBSERVE(owner, x, observer) \
    ([&]() noexcept -> cudaError_t { \
        const cudaError_t strata_transfer_result_ = (x); \
        if (STRATA_TRANSFER_ACTIVE(owner)) STRATA_TRANSFER_OBSERVER_(owner, observer) \
        return strata_transfer_result_; }())
