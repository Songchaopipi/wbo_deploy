#pragma once

#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/dds_wrapper/common/crc.h>

#include <cstdint>

namespace wbc_deploy {

class LowStateIntegrity
{
public:
  using Msg = unitree_hg::msg::dds_::LowState_;

  bool accept(const Msg& message)
  {
    valid_receipt_ = false;
    const auto calculated = crc32_core(
      const_cast<std::uint32_t*>(reinterpret_cast<const std::uint32_t*>(&message)),
      (sizeof(Msg) >> 2) - 1);
    if (calculated != message.crc()) {
      ++crc_errors_;
      return false;
    }
    if (seen_) {
      const std::uint32_t advance = message.tick() - message_.tick();
      if (advance == 0) {
        // A CRC-correct duplicate proves the DDS connection is alive, but
        // must neither replace the accepted payload nor count as time progress.
        valid_receipt_ = true;
        return false;
      }
      if (advance >= 0x80000000u) {
        return false;
      }
    }
    message_ = message;
    seen_ = true;
    valid_receipt_ = true;
    return true;
  }

  const Msg& last() const { return message_; }
  bool seen() const { return seen_; }
  bool validReceipt() const { return valid_receipt_; }
  std::uint64_t crcErrors() const { return crc_errors_; }

private:
  Msg message_{};
  bool seen_ = false;
  bool valid_receipt_ = false;
  std::uint64_t crc_errors_ = 0;
};

}  // namespace wbc_deploy
