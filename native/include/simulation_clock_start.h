#pragma once
#include <cstdint>

// The loopback plant publishes CRC-valid nominal state at tick0 before its
// first active standing command. Permit that single startup handshake only;
// a later stalled/backward clock never reopens it, and hardware never arms it.
class SimulationClockStart {
public:
  void arm(bool simulation,double now,double deadline){pending_=simulation;start_=now;deadline_=deadline;}
  bool allow(std::uint32_t tick,double now,bool fresh_crc,bool nominal_ready_state) {
    if(tick!=0)pending_=false;
    return pending_ && tick==0 && fresh_crc && nominal_ready_state && now-start_<deadline_;
  }
private:
  bool pending_=false;double start_=0.,deadline_=0.;
};
