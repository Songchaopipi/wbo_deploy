#pragma once

#include <dds/dds.h>
#include <dds/dds.hpp>
#include <unitree/idl/go2/Error_.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/robot/go2/robot_state/robot_state_client.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <atomic>
#include <array>
#include <map>
#include <set>
#include <mutex>
#include <thread>
#include <chrono>
#include <functional>
#include <stdexcept>
#include <iostream>
#include <sstream>
#include <unistd.h>
#include <fcntl.h>
#include <sys/file.h>
#include <algorithm>
#include "validated_lowstate.h"

namespace wbc_deploy {

// Hardware-only guard. The controller retains the SDK publisher; this
// additional participant observes external messages and live endpoint identity.
class FirmwareOwnership
{
    using Guid = std::array<uint8_t, 16>;
    struct Participant {
        std::string process, host, addresses, pid;
    };
    struct Endpoint {
        Guid participant;
        std::string topic, type;
        dds_instance_handle_t handle;
        bool reliable;
    };
    static Guid guid(const dds_guid_t& v) {
        Guid a{};
        std::copy(std::begin(v.v), std::end(v.v), a.begin());
        return a;
    }
    static std::string prop(const dds_qos_t* q, const char* key) {
        char* v = nullptr;
        if (!q || !dds_qget_prop(q, key, &v)) return {};
        std::string value(v);
        dds_free(v);
        return value;
    }
    static bool sameRobot(const Participant& a, const Participant& b) {
        if (a.host.empty() || a.host != b.host) return false;
        std::istringstream addresses(a.addresses);
        for (std::string item; std::getline(addresses, item, ',');) {
            if (item.rfind("udp/", 0) != 0) continue;
            const auto end = item.find(':');
            const std::string ip = item.substr(4, end == std::string::npos ? end : end - 4);
            if (ip == "192.168.123.161" && b.addresses.find("udp/" + ip + ":") != std::string::npos)
                return true;
        }
        return false;
    }
    static dds_entity_t valid(dds_entity_t handle) {
        if (handle <= 0) throw std::runtime_error("Firmware DDS discovery initialization failed");
        return handle;
    }
    template<class T, class Value, class Convert>
    static void update(dds_entity_t rd, std::map<Guid, Value>& cache, Convert convert) {
        std::array<void*, 512> samples{};
        std::array<dds_sample_info_t, 512> info{};
        for (int batch = 0; batch < 8; ++batch) {
            const auto n = dds_take(rd, samples.data(), info.data(), samples.size(), samples.size());
            if (n < 0) throw std::runtime_error("Firmware DDS discovery read failed");
            if (!n) return;
            for (int i = 0; i < n; ++i) {
                auto* sample = static_cast<T*>(samples[i]);
                if (info[i].valid_data && info[i].instance_state == DDS_IST_ALIVE)
                    cache[guid(sample->key)] = convert(*sample, info[i]);
                else
                    cache.erase(guid(sample->key));
            }
            dds_return_loan(rd, samples.data(), n);
            samples.fill(nullptr);
            if (n < static_cast<int>(samples.size())) return;
        }
        throw std::runtime_error("Firmware DDS discovery did not drain");
    }
    static Endpoint endpoint(const dds_builtintopic_endpoint_t& e, const dds_sample_info_t& si) {
        dds_reliability_kind_t reliability = DDS_RELIABILITY_BEST_EFFORT;
        dds_duration_t blocking = 0;
        if (e.qos) dds_qget_reliability(e.qos, &reliability, &blocking);
        return {guid(e.participant_key), e.topic_name ? e.topic_name : "",
                e.type_name ? e.type_name : "", si.instance_handle, reliability == DDS_RELIABILITY_RELIABLE};
    }
    static bool matched(dds_entity_t reader, dds_instance_handle_t expected) {
        dds_instance_handle_t handles[128];
        const auto n = dds_get_matched_publications(reader, handles, 128);
        return n > 0 && n <= 128 && std::find(handles, handles+n, expected) != handles+n;
    }

public:
    explicit FirmwareOwnership(int domain)
        : domain_(domain), dp_(domain), cmd_topic_(dp_, "rt/lowcmd"), estop_topic_(dp_, "rt/lf/emergency_stop") {
        if (domain_ == 0) lock_fd_ = open("/run/lock/nwbo-g1-h1.lock", O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
        if (domain_ == 0 && (lock_fd_ < 0 || flock(lock_fd_, LOCK_EX | LOCK_NB) != 0)) {
            if (lock_fd_ >= 0) close(lock_fd_);
            throw std::runtime_error("Another NWBO controller holds the local instance lock");
        }
        const auto dp = dp_.delegate()->get_ddsc_entity();
        publications_ = valid(dds_create_reader(dp, DDS_BUILTIN_TOPIC_DCPSPUBLICATION, nullptr, nullptr));
        subscriptions_ = valid(dds_create_reader(dp, DDS_BUILTIN_TOPIC_DCPSSUBSCRIPTION, nullptr, nullptr));
        participants_ = valid(dds_create_reader(dp, DDS_BUILTIN_TOPIC_DCPSPARTICIPANT, nullptr, nullptr));
        auto qos = dds_create_qos();
        dds_qset_ignorelocal(qos, DDS_IGNORELOCAL_PROCESS);
        dds_qset_reliability(qos, DDS_RELIABILITY_BEST_EFFORT, DDS_MSECS(100));
        auto listener = dds_create_listener(this);
        dds_lset_data_available(listener, [](dds_entity_t, void* p) {
            static_cast<FirmwareOwnership*>(p)->external_data_.store(true);
        });
        dds_lset_subscription_matched(listener, [](dds_entity_t, dds_subscription_matched_status_t s, void* p) {
            auto* self = static_cast<FirmwareOwnership*>(p);
            if (s.current_count_change > 0) {
                std::lock_guard<std::mutex> lock(self->match_mutex_);
                self->matches_.insert(s.last_publication_handle);
                if (s.current_count_change != 1) self->ambiguous_.store(true);
            }
        });
        commands_ = valid(dds_create_reader(dp, cmd_topic_.delegate()->get_ddsc_entity(), qos, listener));
        dds_delete_listener(listener);
        listener = dds_create_listener(this);
        dds_lset_data_available(listener, [](dds_entity_t, void* p) {
            static_cast<FirmwareOwnership*>(p)->estop_data_.store(true);
        });
        dds_qset_reliability(qos, DDS_RELIABILITY_RELIABLE, DDS_MSECS(100));
        estop_ = valid(dds_create_reader(dp, estop_topic_.delegate()->get_ddsc_entity(), qos, listener));
        dds_delete_listener(listener);
        dds_delete_qos(qos);
    }

    ~FirmwareOwnership() {
        stop_monitor_.store(true);
        if (thread_.joinable()) thread_.join();
        if (commands_ > 0) dds_delete(commands_);
        if (estop_ > 0) dds_delete(estop_);
        if (publications_ > 0) dds_delete(publications_);
        if (subscriptions_ > 0) dds_delete(subscriptions_);
        if (participants_ > 0) dds_delete(participants_);
        if (lock_fd_ >= 0) close(lock_fd_);
    }

    void authorize() {
        std::this_thread::sleep_for(std::chrono::seconds(3));
        refresh();
        if (safety_count_ == 1) approveService();
        validate(false);
        verifyMode();
        std::cout << "Hoist bearing load, area clear, debug/release verified. Type H1: " << std::flush;
        std::string confirmation;
        if (!std::getline(std::cin, confirmation) || confirmation != "H1")
            throw std::runtime_error("Operator cancelled native ownership handoff");
        verifyMode();
        if (safety_count_ == 1) approveService();
        validate(false);
    }
    void startMonitor() {
        // Wait for the SDK writer to be discovered before allowing the first frame.
        const double deadline = monotonicSeconds() + 2.0;
        do {
            refreshLocal();
            refresh();
            if (local_count_ == 1) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } while (monotonicSeconds() < deadline);
        validate(true);
        last_check_.store(monotonicSeconds());
        thread_ = std::thread([this] {
            try {
                while (!stop_monitor_.load()) {
                    validate(true);
                    last_check_.store(monotonicSeconds());
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
            } catch (const std::exception& e) {
                failed_.store(true);
                std::cerr << "Firmware ownership stopped: " << e.what() << std::endl;
            }
        });
    }
    bool permitted() const {
        if (failed_.load() || external_data_.load() || estop_data_.load() || ambiguous_.load()
            || monotonicSeconds() - last_check_.load() > .2) return false;
        std::lock_guard<std::mutex> lock(match_mutex_);
        for (auto h : matches_) if (h != approved_handle_) return false;
        return true;
    }

private:
    void refresh() {
        update<dds_builtintopic_participant_t>(participants_, part_, [](const auto& p, const auto&) {
            return Participant{prop(p.qos, "__ProcessName"), prop(p.qos, "__Hostname"),
                               prop(p.qos, "__NetworkAddresses"), prop(p.qos, "__Pid")};
        });
        update<dds_builtintopic_endpoint_t>(publications_, pubs_, endpoint);
        update<dds_builtintopic_endpoint_t>(subscriptions_, subs_, endpoint);
        safety_count_ = local_count_ = unknown_count_ = state_count_ = reader_count_ = 0;
        Guid state{};
        for (const auto& [g,e] : pubs_) if (e.topic == "rt/lowstate" && e.type == "unitree_hg::msg::dds_::LowState_") {
            state = e.participant;
            ++state_count_;
        }
        expected_readers_.clear();
        for (const auto& [g,e] : subs_) if (e.topic == "rt/lowcmd" && e.participant == state &&
                                            e.type == "unitree_hg::msg::dds_::LowCmd_" && !e.reliable) {
            ++reader_count_;
            expected_readers_.insert(e.handle);
        }
        candidate_handle_ = candidate_report_ = 0;
        candidate_writer_ = {};
        for (const auto& [g,e] : pubs_) {
            if (e.topic != "rt/lowcmd") continue;
            auto p = part_.find(e.participant);
            auto s = part_.find(state);
            if (p != part_.end() && p->second.pid == std::to_string(getpid())
                && local_entities_.count(g)) {
                ++local_count_;
                local_writer_ = g;
                continue;
            }
            dds_instance_handle_t report = 0;
            int reports = 0, state_subs = 0;
            for (const auto& [k,r] : pubs_) if (r.participant == e.participant && r.topic == "rt/lf/emergency_stop" &&
                                               r.type == "unitree_go::msg::dds_::Error_" && r.reliable) {
                report = r.handle; ++reports;
            }
            for (const auto& [k,r] : subs_) if (r.participant == e.participant && r.topic == "rt/lowstate" &&
                                               r.type == "unitree_hg::msg::dds_::LowState_") ++state_subs;
            if (p != part_.end() && s != part_.end() && p->second.process == "emergency_stop"
                && s->second.process == "basic_service" && sameRobot(p->second, s->second)
                && e.type == "unitree_hg::msg::dds_::LowCmd_" && e.reliable && state_subs && reports == 1
                && e.participant != state) {
                ++safety_count_;
                candidate_handle_ = e.handle;
                candidate_writer_ = g;
                candidate_report_ = report;
            } else {
                ++unknown_count_;
            }
        }
    }

    void verifyMode() {
        unitree::robot::b2::MotionSwitcherClient c;
        c.SetTimeout(2.f); c.Init();
        std::string form, name;
        if (c.CheckMode(form, name) != 0 || !name.empty() || (form != "0" && !form.empty()))
            throw std::runtime_error("MotionSwitcher has not confirmed release; first complete official handoff");
    }

    void approveService() {
        unitree::robot::go2::RobotStateClient c;
        c.SetTimeout(2.f); c.Init();
        std::vector<unitree::robot::go2::ServiceState> states;
        if (c.ServiceList(states) != 0) throw std::runtime_error("Cannot verify firmware service states");
        for (const auto& [name, status] : std::map<std::string,int>{{"ai_sport",1},{"emergency_stop",0},
                                                                  {"robot_state",0},{"motion_switcher",0}}) {
            int count = 0;
            for (const auto& entry : states) if (entry.name == name && entry.status == status) ++count;
            if (count != 1) throw std::runtime_error("Unexpected firmware service state: "+name);
        }
        if (approved_handle_ && (approved_handle_ != candidate_handle_ || approved_report_ != candidate_report_ ||
                                 approved_writer_ != candidate_writer_))
            throw std::runtime_error("Firmware safety endpoint changed");
        approved_handle_ = candidate_handle_;
        approved_report_ = candidate_report_;
        approved_writer_ = candidate_writer_;
    }

    void collectLocal(dds_entity_t entity) {
        dds_guid_t g;
        if (dds_get_guid(entity, &g) == 0) local_entities_[guid(g)] = entity;
        dds_entity_t children[256];
        const auto n = dds_get_children(entity, children, 256);
        if (n > 256) throw std::runtime_error("Native DDS entity enumeration truncated");
        for (int i = 0; i < n; ++i) collectLocal(children[i]);
    }
    void refreshLocal() {
        dds_entity_t participants[128];
        const auto count = dds_lookup_participant(domain_, participants, 128);
        if (count <= 0 || count > 128) throw std::runtime_error("Cannot enumerate native local DDS participants");
        local_entities_.clear();
        for (int i = 0; i < count; ++i) collectLocal(participants[i]);
    }
    void validate(bool local_writer) {
        if (local_writer) refreshLocal();
        refresh();
        if (state_count_ != 1 || !reader_count_ || unknown_count_ || local_count_ != int(local_writer)
            || safety_count_ != int(approved_handle_ != 0)
            || (approved_handle_ && (candidate_handle_ != approved_handle_ || candidate_writer_ != approved_writer_ ||
                candidate_report_ != approved_report_ || !matched(estop_, approved_report_)))
            || external_data_.load() || estop_data_.load() || ambiguous_.load())
            throw std::runtime_error("DDS ownership conflict or firmware emergency-stop event");
        if (local_writer) {
            dds_instance_handle_t handles[128];
            const auto n = dds_get_matched_subscriptions(local_entities_.at(local_writer_), handles, 128);
            bool peer = false;
            if (n > 0 && n <= 128)
                for (int i = 0; i < n; ++i) if (expected_readers_.count(handles[i])) peer = true;
            if (!peer) throw std::runtime_error("Native LowCmd writer is not matched to the robot");
        }
        std::lock_guard<std::mutex> lock(match_mutex_);
        for (auto h : matches_) if (h != approved_handle_)
            throw std::runtime_error("Unexpected LowCmd writer matched");
    }

    int domain_;
    int lock_fd_ = -1;
    dds::domain::DomainParticipant dp_;
    dds::topic::Topic<unitree_hg::msg::dds_::LowCmd_> cmd_topic_;
    dds::topic::Topic<unitree_go::msg::dds_::Error_> estop_topic_;
    dds_entity_t publications_=0, subscriptions_=0, participants_=0, commands_=0, estop_=0;
    std::map<Guid, Participant> part_;
    std::map<Guid, Endpoint> pubs_, subs_;
    std::map<Guid,dds_entity_t> local_entities_;
    Guid local_writer_{};
    std::set<dds_instance_handle_t> expected_readers_;
    int safety_count_=0, local_count_=0, unknown_count_=0, state_count_=0, reader_count_=0;
    dds_instance_handle_t candidate_handle_=0, candidate_report_=0, approved_handle_=0, approved_report_=0;
    Guid candidate_writer_{}, approved_writer_{};
    mutable std::mutex match_mutex_;
    std::set<dds_instance_handle_t> matches_;
    std::atomic<bool> external_data_{false}, estop_data_{false}, ambiguous_{false}, failed_{false}, stop_monitor_{false};
    std::atomic<double> last_check_{0};
    std::thread thread_;
};
} // namespace wbc_deploy
