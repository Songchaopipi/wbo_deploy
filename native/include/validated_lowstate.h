#pragma once

#include <unitree/dds_wrapper/robots/g1/g1_sub.h>
#include <unitree/dds_wrapper/common/crc.h>
#include <atomic>
#include <chrono>
#include "lowstate_integrity.h"

namespace wbc_deploy {

inline double monotonicSeconds()
{
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

class ValidatedLowState : public unitree::robot::g1::subscription::LowState
{
public:
    using SharedPtr = std::shared_ptr<ValidatedLowState>;
    double lastValidTime() const { return valid_time_.load(); }
    double lastProgressTime() const { return progress_time_.load(); }
    std::uint64_t crcErrors() const { return crc_errors_.load(); }

protected:
    void post_communication() override
    {
        const bool progressed = integrity_.accept(msg_);
        if (integrity_.validReceipt()) valid_time_.store(monotonicSeconds());
        if (!progressed) {
            crc_errors_.store(integrity_.crcErrors());
            msg_ = integrity_.last();
            return;
        }
        const double now = monotonicSeconds();
        progress_time_.store(now);
    }

private:
    LowStateIntegrity integrity_;
    std::atomic<double> valid_time_{0.0};
    std::atomic<double> progress_time_{0.0};
    std::atomic<std::uint64_t> crc_errors_{0};
};

}
