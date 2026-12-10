#pragma once

#include "unitree/dds_wrapper/robots/go2/go2.h"
#include "unitree/dds_wrapper/robots/g1/g1.h"
#include "validated_lowstate.h"
#include <functional>

class LowCmd_t : public unitree::robot::g1::publisher::LowCmd
{
public:
    void setOwnershipCheck(std::function<bool()> check) { permitted_ = std::move(check); }
    void unlockAndPublish() {
        if (permitted_ && !permitted_()) {
            unlock();
            stop();
            return;
        }
        unitree::robot::g1::publisher::LowCmd::unlockAndPublish();
    }
private:
    std::function<bool()> permitted_;
};
using LowState_t = wbc_deploy::ValidatedLowState;
