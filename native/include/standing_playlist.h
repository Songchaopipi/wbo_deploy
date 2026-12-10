#pragma once

#include "WbcMotionLoader.h"
#include <memory>
#include <string>
#include <vector>

namespace wbc_deploy {
// Preflight verifies the poses and loads the clips before DDS starts.
// Only the FSM control thread changes the selection after initialization.
struct StandingPlaylist {
    struct Entry {
        std::string name;
        std::vector<float> pose;
        std::shared_ptr<WbcMotionLoader> motion;
    };
    std::vector<Entry> entries;
    size_t selected = 0;
    const Entry& current() const { return entries.at(selected); }
    void next() { selected = (selected + 1) % entries.size(); }
};

inline StandingPlaylist& standingPlaylist() {
    static StandingPlaylist playlist;
    return playlist;
}
}
