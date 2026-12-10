#include "simulation_start_sequence.h"
#include "simulation_clock_start.h"
#include <stdexcept>

int main()
{
  SimulationStartSequence sequence;
  bool rejected = false;
  try { sequence.arm(false); } catch (const std::runtime_error&) { rejected = true; }
  if (!rejected) return 1;
  sequence.arm(true);
  if (sequence.next("Passive", true, false, 1., 2.) != "FixStand") return 2;
  if (!sequence.next("FixStand", true, false, 2., 2.).empty()) return 3;
  if (sequence.next("FixStand", true, false, 3.2, 2.) != "Wbc_Tracking") return 4;
  if (!sequence.next("Passive", true, false, 10., 2.).empty()) return 5;
  SimulationStartSequence faulted;
  faulted.arm(true);
  if (!faulted.next("Passive", true, true, 1., 2.).empty()) return 6;
  if (!faulted.next("Passive", true, false, 10., 2.).empty()) return 7;
  SimulationStartSequence interrupted;
  interrupted.arm(true);
  interrupted.next("Passive", true, false, 1., 2.);
  interrupted.next("Passive", true, false, 1.1, 2.);
  if (!interrupted.next("FixStand", true, false, 5., 2.).empty()) return 8;
  SimulationStartSequence guarded;guarded.arm(true);
  guarded.next("Passive",true,false,1.,2.);
  if(!guarded.next("FixStand",true,false,4.,2.,false).empty())return 9;
  if(guarded.next("FixStand",true,false,5.,2.,true)!="Wbc_Tracking")return 10;
  // DDC now waits under active Holosoma feedback, just as on hardware.
  // Do not skip preparation when checking the native deployment lifecycle.
  SimulationStartSequence ddc;
  ddc.arm(true);
  if (ddc.next("Passive", true, false, 1., 2.) != "FixStand") return 16;
  if (!ddc.next("FixStand", true, false, 3.2, 2., false).empty()) return 17;
  if (ddc.next("FixStand", true, false, 3.3, 2., true) != "Wbc_Tracking") return 18;
  SimulationClockStart clock;clock.arm(true,1.,.5);
  if(!clock.allow(0,1.1,true,true))return 11;
  if(clock.allow(0,1.6,true,true))return 12;
  if(clock.allow(1,1.2,true,true))return 13;
  if(clock.allow(0,1.3,true,true))return 14;
  SimulationClockStart hardware;hardware.arm(false,1.,.5);
  if(hardware.allow(0,1.1,true,true))return 15;
  return 0;
}
