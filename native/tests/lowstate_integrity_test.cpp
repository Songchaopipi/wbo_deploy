#include "lowstate_integrity.h"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void require(bool condition, const char* message)
{
  if (!condition) {
    throw std::runtime_error(message);
  }
}

wbc_deploy::LowStateIntegrity::Msg makeMessage(std::uint32_t tick, float position)
{
  wbc_deploy::LowStateIntegrity::Msg message{};
  message.tick() = tick;
  message.motor_state()[0].q() = position;
  message.crc() = crc32_core(
    reinterpret_cast<std::uint32_t*>(&message), (sizeof(message) >> 2) - 1);
  return message;
}

}  // namespace

int main()
{
  try {
    wbc_deploy::LowStateIntegrity integrity;
    require(!integrity.seen(), "new monitor already has a sample");
    require(integrity.crcErrors() == 0, "new monitor has CRC errors");
    auto corrupt = makeMessage(50, 0.5f);
    corrupt.motor_state()[0].q() = 99.0f;
    require(!integrity.accept(corrupt), "first corrupt sample accepted");
    require(!integrity.validReceipt(), "corrupt packet refreshed CRC receipt freshness");
    require(!integrity.seen(), "corrupt sample marked monitor as seen");
    require(integrity.crcErrors() == 1, "corrupt sample not counted");

    require(integrity.accept(makeMessage(100, 1.0f)), "first valid sample rejected");
    require(integrity.validReceipt(), "accepted packet did not refresh CRC receipt freshness");
    require(integrity.seen(), "valid sample not marked seen");
    require(integrity.last().tick() == 100, "wrong first sample retained");
    require(integrity.accept(makeMessage(101, 2.0f)), "normal tick advance rejected");
    require(integrity.last().motor_state()[0].q() == 2.0f, "new payload not retained");

    require(!integrity.accept(makeMessage(101, 3.0f)), "duplicate tick accepted");
    require(integrity.validReceipt(), "valid duplicate packet did not refresh CRC receipt freshness");
    require(integrity.last().motor_state()[0].q() == 2.0f, "duplicate tick replaced payload");
    require(!integrity.accept(makeMessage(100, 4.0f)), "reordered old tick accepted");
    require(!integrity.validReceipt(), "backward packet refreshed CRC receipt freshness");
    require(!integrity.accept(makeMessage(0, 5.0f)), "robot restart tick rollback accepted");
    require(integrity.last().tick() == 101, "rollback overwrote last good tick");
    require(integrity.last().motor_state()[0].q() == 2.0f, "rollback overwrote last good payload");
    require(integrity.crcErrors() == 1, "valid stale packets counted as CRC errors");

    corrupt = makeMessage(102, 6.0f);
    corrupt.crc() ^= 1;
    require(!integrity.accept(corrupt), "corrupt progressing sample accepted");
    require(!integrity.validReceipt(), "corrupt advancing packet refreshed CRC receipt freshness");
    require(integrity.last().tick() == 101, "corrupt sample advanced last tick");
    require(integrity.crcErrors() == 2, "second CRC error not counted");
    require(integrity.accept(makeMessage(103, 7.0f)), "valid packet after dropped packets rejected");

    wbc_deploy::LowStateIntegrity wrap;
    const auto maximum = std::numeric_limits<std::uint32_t>::max();
    require(wrap.accept(makeMessage(maximum - 1, 1.0f)), "near-wrap first tick rejected");
    require(wrap.accept(makeMessage(maximum, 2.0f)), "last tick before wrap rejected");
    require(wrap.accept(makeMessage(0, 3.0f)), "UINT32 wrap rejected");
    require(wrap.accept(makeMessage(2, 4.0f)), "advance after wrap rejected");
    require(!wrap.accept(makeMessage(maximum, 5.0f)), "old pre-wrap tick accepted");
    require(!wrap.accept(makeMessage(0x80000002u, 6.0f)), "ambiguous half-range advance accepted");
    require(wrap.last().tick() == 2 && wrap.last().motor_state()[0].q() == 4.0f,
      "rejected wrap packets replaced accepted state");

    wbc_deploy::LowStateIntegrity zero_start;
    require(zero_start.accept(makeMessage(0, 0.0f)), "zero initial tick rejected");
    require(!zero_start.accept(makeMessage(0, 0.0f)), "paused tick incorrectly counted as progress");
    require(zero_start.validReceipt(), "CRC-valid paused startup clock lost receipt freshness");
    require(zero_start.last().tick() == 0, "paused startup changed accepted tick");
    require(zero_start.accept(makeMessage(1, 1.0f)), "zero initial tick prevented normal progress");
    std::cout << "LowState integrity fault injection checks passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
