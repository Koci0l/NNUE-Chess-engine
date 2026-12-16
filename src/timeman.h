#pragma once

#include "chess.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>

struct TimeManager {
    int time_left_ms = 0;
    int increment_ms = 0;
    int movetime_ms = 0;
    int movestogo = 0;
    int soft_limit_ms = 0;
    int hard_limit_ms = 0;
    int64_t node_limit = 0;
    const std::atomic<uint64_t>* node_counter = nullptr;

    // Stop all search threads.
    std::atomic<bool> abort_search{false};
    std::chrono::high_resolution_clock::time_point start_time;
    chess::Move last_best_move;
    int stability_count = 0;

    double policy_scale = 1.0;
    double search_tm_scale = 1.0;

    static constexpr int MOVE_OVERHEAD_MS = 50;
    static constexpr int MIN_THINKING_TIME = 10;

    void init(int time_ms, int inc_ms, int mtg, int fixed_movetime, int ply);
    void set_node_limit(int64_t nodes, const std::atomic<uint64_t>* counter);
    void set_policy_time_scale(double scale);
    void set_search_tm_scale(double scale);
    int64_t elapsed_ms() const;
    // Check the clock every 2048 nodes.
    bool should_stop(uint64_t nodes) const;
    bool should_continue_depth(int depth, double last_depth_ms) const;
    void update_stability(chess::Move best_move);
    double stability_factor() const;
};