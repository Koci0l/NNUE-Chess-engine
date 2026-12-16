#pragma once

#include "chess.hpp"
#include "config.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

class PawnHistory {
public:
    static constexpr int PAWN_HASH_SIZE = 1024;
    static constexpr int MAX_HISTORY = 16384;

    PawnHistory() { clear(); }

    void clear() {
        std::memset(table, 0, sizeof(table));
    }

    void age() {
        for (int h = 0; h < PAWN_HASH_SIZE; ++h)
            for (int p = 0; p < 12; ++p)
                for (int s = 0; s < 64; ++s)
                    table[h][p][s] /= 2;
    }

    int get(uint64_t pawn_key, chess::Piece piece, chess::Square to) const {
        if (piece == chess::Piece::NONE) return 0;
        int idx = static_cast<int>(pawn_key & (PAWN_HASH_SIZE - 1));
        return table[idx][pieceIndex(piece)][to.index()];
    }

    void update(uint64_t pawn_key, chess::Piece piece, chess::Square to, int bonus) {
        if (piece == chess::Piece::NONE) return;
        int clamped = std::clamp(bonus, -MAX_HISTORY, MAX_HISTORY);
        int idx = static_cast<int>(pawn_key & (PAWN_HASH_SIZE - 1));
        int16_t& entry = table[idx][pieceIndex(piece)][to.index()];
        int cur = entry;
        entry = static_cast<int16_t>(cur + clamped - cur * std::abs(clamped) / MAX_HISTORY);
    }

private:
    static inline int pieceIndex(chess::Piece piece) {
        int c = (piece.color() == chess::Color::WHITE) ? 0 : 1;
        int pt = static_cast<int>(piece.type());
        return c * 6 + pt;
    }

    int16_t table[PAWN_HASH_SIZE][12][64];
};

struct ButterflyHistory {
    static constexpr int HISTORY_MAX = 16384;
    static constexpr int HISTORY_GRAVITY = HISTORY_MAX;

    int16_t table[2][64][64];

    ButterflyHistory() { clear(); }

    void clear() { std::memset(table, 0, sizeof(table)); }

    int get(chess::Color color, chess::Square from, chess::Square to) const {
        return table[static_cast<int>(color)][from.index()][to.index()];
    }

    void update(chess::Color color, chess::Square from, chess::Square to, int bonus) {
        int c = static_cast<int>(color);
        int f = from.index();
        int t = to.index();
        int cur = table[c][f][t];
        int delta = bonus - (cur * std::abs(bonus)) / HISTORY_GRAVITY;
        int next = std::clamp(cur + delta, -HISTORY_MAX, HISTORY_MAX);
        table[c][f][t] = static_cast<int16_t>(next);
    }

    void age();
    bool should_age() const;
};

struct KillerMoves {
    chess::Move killers[MAX_PLY][2];

    KillerMoves() { clear(); }

    void clear();
    void store(int ply, chess::Move move);
    bool is_killer(int ply, chess::Move move) const;
    int get_killer_score(int ply, chess::Move move) const;

    chess::Move get_killer(int ply, int slot) const {
        if (ply >= MAX_PLY || slot < 0 || slot > 1) return chess::Move();
        return killers[ply][slot];
    }
};

struct CounterMoveHistory {
    chess::Move table[64][64];

    CounterMoveHistory() { clear(); }

    void clear();
    void update(chess::Move previous_move, chess::Move counter_move);
    chess::Move get(chess::Move previous_move) const;
    bool is_counter(chess::Move previous_move, chess::Move move) const;
};

struct CaptureHistory {
    static constexpr int HISTORY_MAX = 16384;
    static constexpr int HISTORY_GRAVITY = HISTORY_MAX;

    int16_t table[6][64][6];

    CaptureHistory() { clear(); }

    void clear() { std::memset(table, 0, sizeof(table)); }

    int get(int piece, int to, int captured) const {
        if (piece < 0 || piece >= 6 || to < 0 || to >= 64 || captured < 0 || captured >= 6) {
            return 0;
        }
        return table[piece][to][captured];
    }

    void update(int piece, int to, int captured, int bonus) {
        if (piece < 0 || piece >= 6 || to < 0 || to >= 64 || captured < 0 || captured >= 6) {
            return;
        }

        int cur = table[piece][to][captured];
        int delta = bonus - (cur * std::abs(bonus)) / HISTORY_GRAVITY;
        int next = std::clamp(cur + delta, -HISTORY_MAX, HISTORY_MAX);
        table[piece][to][captured] = static_cast<int16_t>(next);
    }
    void age() {
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 64; ++j)
                for (int k = 0; k < 6; ++k)
                    table[i][j][k] /= 2;
    }
};

struct ContinuationHistory {
    static constexpr int HISTORY_MAX = 16384;
    static constexpr int HISTORY_GRAVITY = HISTORY_MAX;
    static constexpr int NUM_PIECES = 12;
    static constexpr int NUM_SQUARES = 64;

    int16_t table[NUM_PIECES * NUM_SQUARES][NUM_PIECES * NUM_SQUARES];

    ContinuationHistory() { clear(); }

    void clear() { std::memset(table, 0, sizeof(table)); }

    static int pieceIndex(chess::Piece p) {
        return static_cast<int>(p.type()) * 2 + static_cast<int>(p.color());
    }

    int get(chess::Piece prev_piece, chess::Square prev_to,
            chess::Piece cur_piece, chess::Square cur_to) const {
        if (prev_piece == chess::Piece::NONE || cur_piece == chess::Piece::NONE) return 0;

        int prev_idx = pieceIndex(prev_piece) * NUM_SQUARES + prev_to.index();
        int cur_idx = pieceIndex(cur_piece) * NUM_SQUARES + cur_to.index();
        return table[prev_idx][cur_idx];
    }

    void update(chess::Piece prev_piece, chess::Square prev_to,
                chess::Piece cur_piece, chess::Square cur_to, int bonus) {
        if (prev_piece == chess::Piece::NONE || cur_piece == chess::Piece::NONE) return;

        int prev_idx = pieceIndex(prev_piece) * NUM_SQUARES + prev_to.index();
        int cur_idx = pieceIndex(cur_piece) * NUM_SQUARES + cur_to.index();

        int16_t& entry = table[prev_idx][cur_idx];
        int clamped = std::clamp(bonus, -HISTORY_MAX, HISTORY_MAX);
        int delta = clamped - (entry * std::abs(clamped)) / HISTORY_GRAVITY;
        entry = static_cast<int16_t>(std::clamp(int(entry) + delta, -HISTORY_MAX, HISTORY_MAX));
    }

    void age() {
        for (int i = 0; i < NUM_PIECES * NUM_SQUARES; ++i) {
            for (int j = 0; j < NUM_PIECES * NUM_SQUARES; ++j) {
                table[i][j] /= 2;
            }
        }
    }
};

struct CorrectionHistory {
    static constexpr int TABLE_SIZE = 16384;
    static constexpr int SCALE = 16;
    static constexpr int MAX = 512; // +/- 32 cp after scaling

    int16_t table[2][TABLE_SIZE];

    CorrectionHistory() { clear(); }

    void clear() { std::memset(table, 0, sizeof(table)); }

    int get(chess::Color color, uint64_t key) const {
        int idx = static_cast<int>(key & (TABLE_SIZE - 1));
        return table[static_cast<int>(color)][idx] / SCALE;
    }

    void update(chess::Color color, uint64_t key, int diff, int depth) {
        int c = static_cast<int>(color);
        int idx = static_cast<int>(key & (TABLE_SIZE - 1));
        int cur = table[c][idx];

        int bonus = std::clamp((diff * depth) / 8, -4 * SCALE, 4 * SCALE);
        int delta = bonus - (cur * std::abs(bonus)) / MAX;
        int next = std::clamp(cur + delta, -MAX, MAX);
        table[c][idx] = static_cast<int16_t>(next);
    }

    void age();
};

struct CorrectionContinuationHistory {
    static constexpr int NUM_PIECES = 6;
    static constexpr int NUM_SQUARES = 64;
    static constexpr int SCALE = CorrectionHistory::SCALE;
    static constexpr int MAX = CorrectionHistory::MAX;

    int16_t table[2][NUM_PIECES][NUM_SQUARES][NUM_PIECES][NUM_SQUARES];

    CorrectionContinuationHistory() { clear(); }

    void clear() { std::memset(table, 0, sizeof(table)); }

    int get(chess::Color side,
            chess::PieceType prev_piece, chess::Square prev_to,
            chess::PieceType cur_piece, chess::Square cur_to) const {
        if (prev_piece == chess::PieceType::NONE || cur_piece == chess::PieceType::NONE) return 0;
        if (prev_to.index() < 0 || prev_to.index() >= NUM_SQUARES) return 0;
        if (cur_to.index() < 0 || cur_to.index() >= NUM_SQUARES) return 0;

        const int side_idx = static_cast<int>(side);
        const int prev_piece_idx = static_cast<int>(prev_piece);
        const int cur_piece_idx = static_cast<int>(cur_piece);
        return table[side_idx][prev_piece_idx][prev_to.index()]
                    [cur_piece_idx][cur_to.index()] / SCALE;
    }

    void update(chess::Color side,
                chess::PieceType prev_piece, chess::Square prev_to,
                chess::PieceType cur_piece, chess::Square cur_to,
                int diff, int depth) {
        if (prev_piece == chess::PieceType::NONE || cur_piece == chess::PieceType::NONE) return;
        if (prev_to.index() < 0 || prev_to.index() >= NUM_SQUARES) return;
        if (cur_to.index() < 0 || cur_to.index() >= NUM_SQUARES) return;

        const int side_idx = static_cast<int>(side);
        const int prev_piece_idx = static_cast<int>(prev_piece);
        const int cur_piece_idx = static_cast<int>(cur_piece);
        int16_t& entry = table[side_idx][prev_piece_idx][prev_to.index()]
                              [cur_piece_idx][cur_to.index()];

        const int cur = entry;
        const int bonus = std::clamp((diff * depth) / 8, -4 * SCALE, 4 * SCALE);
        const int delta = bonus - (cur * std::abs(bonus)) / MAX;
        const int next = std::clamp(cur + delta, -MAX, MAX);
        entry = static_cast<int16_t>(next);
    }
};

// Per-thread history tables.
struct HistoryTables {
    ButterflyHistory    butterfly;
    KillerMoves         killer;
    CounterMoveHistory  counter;
    CaptureHistory      capture;
    ContinuationHistory contHist1;
    ContinuationHistory contHist2;
    CorrectionHistory   correction;
    CorrectionHistory   pawnCorrection;
    CorrectionHistory   materialCorrection;
    CorrectionHistory   majorCorrection[2];
    CorrectionContinuationHistory correctionContinuation;
    PawnHistory         pawn;

    void clear() {
        butterfly.clear();
        killer.clear();
        counter.clear();
        capture.clear();
        contHist1.clear();
        contHist2.clear();
        correction.clear();
        pawnCorrection.clear();
        materialCorrection.clear();
        majorCorrection[0].clear();
        majorCorrection[1].clear();
        correctionContinuation.clear();
        pawn.clear();
    }

    bool shouldAge() const { return butterfly.should_age(); }

    void age() {
        butterfly.age();
        contHist1.age();
        contHist2.age();
        correction.age();
    }
};