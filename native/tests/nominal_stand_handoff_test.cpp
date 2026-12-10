#include "nominal_stand_handoff.h"
#include <cassert>
#include <iostream>
int main() {
  wbc_deploy::NominalStandHandoff gate;gate.dwell_s=.06;
  std::vector<float> q(29,0.f),dq(29,0.f),gyro(3,0.f),quat{1,0,0,0},nominal(29,0.f);
  for(int i=0;i<10;++i)assert(!gate.update(q,dq,gyro,quat,nominal,false,true,.02));
  q[18]=.2;assert(!gate.update(q,dq,gyro,quat,nominal,true,true,.02));q[18]=0;
  dq[3]=.5;assert(!gate.update(q,dq,gyro,quat,nominal,true,true,.02));dq[3]=0;
  assert(!gate.update(q,dq,gyro,quat,nominal,true,false,.02));
  assert(!gate.update(q,dq,gyro,quat,nominal,true,true,.02));
  assert(!gate.update(q,dq,gyro,quat,nominal,true,true,.02));
  assert(gate.update(q,dq,gyro,quat,nominal,true,true,.02));
  std::vector<float> policy(29,.04f);auto a=gate.target(policy,nominal,.02);auto b=gate.target(policy,nominal,.02);
  for(int i=0;i<29;++i){assert(a[i]==policy[i]);assert(b[i]==policy[i]);}
  assert(gate.nominalControl());
  assert(!gate.update(q,dq,gyro,quat,nominal,false,true,.02));assert(!gate.ready());
  std::cout<<"Nominal stand: all29/rates/support/dwell required; active policy support residual preserved\n";
}
