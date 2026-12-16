#pragma once

#include "chess.hpp"
#include "types.h"
#include "timeman.h"
#include "nnue.h"

extern bool g_silent;
extern bool g_use_policy;
extern bool g_chess960;
extern int g_threads;

// Parallel search tuning.
extern int g_smpBestThread;
extern int g_smpSkipMode;

void initLMR();
void updateAccumulatorForMove(AccumulatorStack& accStack, chess::Board& board, const chess::Move& move);

void smpSetThreads(int total);
void smpClearHelpers();
void smpShutdown();

int quiescence(chess::Board& board, int alpha, int beta,
               ThreadInfo& thread, int ply_from_root, SearchStats& stats,
               bool countNode = true, SearchStack* ss = nullptr);

int alphaBeta(chess::Board& board, int depth, int alpha, int beta, int ply_from_root,
              ThreadInfo& thread, const TimeManager* tm, SearchStats& stats, bool allow_null,
              chess::Move previous_move, SearchStack* ss,
              chess::Move excluded_move = chess::Move(),
              bool cutNode = false);

chess::Move search(chess::Board& board, int max_depth, ThreadInfo& thread, TimeManager& tm,
                   int64_t node_limit = 0, int* score_out = nullptr, uint64_t* nodes_out = nullptr);

std::vector<chess::Move> extractPV(chess::Board board, int max_depth);