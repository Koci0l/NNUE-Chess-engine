#include "search.h"
#include "tt.h"
#include "history.h"
#include "movepick.h"
#include "see.h"
#include "zobrist.h"
#include "policy.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <vector>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <array>

bool g_silent = false;
bool g_use_policy = true;
bool g_chess960 = false;
int g_threads = 1;
int g_smpBestThread = 0;
int g_smpSkipMode = 0;

constexpr int LMR_SCALE = 256;

static int lmr_table[64][64];

// Rounded tuned values
constexpr double LMR_BASE = 0.6037;
constexpr double LMR_DIVISOR = 2.5755;
constexpr int RFP_IMPROVING_MARGIN = 59;
constexpr int RFP_NO_IMPROVING_MARGIN = 92;
constexpr int FUTILITY_BASE_MARGIN = 102;
constexpr int FUTILITY_PER_DEPTH_MARGIN = 85;
constexpr int SEE_NOISY_MARGIN = 63;
constexpr int SEE_QUIET_MARGIN = 56;
constexpr int ASP_DELTA = 20;

constexpr int ASP_DELTA_FULL = 250;

// Extra LMR ply on predicted cut nodes
constexpr int LMR_CUTNODE_EXTRA = 1;

void initLMR() {
    for (int depth = 1; depth < 64; ++depth) {
        for (int move_num = 1; move_num < 64; ++move_num) {
            double reduction = LMR_BASE + std::log(depth) * std::log(move_num) / LMR_DIVISOR;
            lmr_table[depth][move_num] = static_cast<int>(LMR_SCALE * reduction);
        }
    }
}

constexpr int SE_MIN_DEPTH = 5;
constexpr int SE_DEPTH_TOL = 3;
constexpr int SE_MARGIN_PER_DEPTH = 2;
constexpr int SE_DOUBLE_BIAS = 55;
constexpr int SE_TRIPLE_BIAS = 120;

constexpr int PROBCUT_MIN_DEPTH = 5;
constexpr int PROBCUT_BETA_MARGIN = 150;
constexpr int PROBCUT_DEPTH_SUBTRACTOR = 2;
constexpr int PROBCUT_IMPROVING_DEPTH_SUBTRACTOR = 4;
constexpr int PROBCUT_IMPROVING_MARGIN = 30;
constexpr int PROBCUT_SEE_THRESHOLD = 100;
constexpr int PROBCUT_MAX_MOVES = 3;

constexpr int SPROBCUT_BETA_MARGIN = 350;
constexpr int SPROBCUT_TT_DEPTH_SUBTRACTOR = 4;

constexpr int MAX_QUIETS_TRACKED = 64;
constexpr int MAX_CAPTURES_TRACKED = 32;

constexpr int RAZOR_MARGIN_D1 = 300;
constexpr int RAZOR_MARGIN_D2 = 500;
constexpr int RAZOR_MARGIN_D3 = 700;

inline int scaleNNUE(int raw_score, const chess::Board& board) {
    int hmc = board.halfMoveClock();
    if (std::abs(raw_score) >= MATE_SCORE - 200)
        return raw_score;

    // Half-move clock scaling.
    int score = raw_score * (200 - hmc) / 200;

    // Material scaling.
    int npm = 0;
    for (int c = 0; c < 2; ++c) {
        chess::Color color = (c == 0) ? chess::Color::WHITE : chess::Color::BLACK;
        npm += 3 * board.pieces(chess::PieceType::KNIGHT, color).count();
        npm += 3 * board.pieces(chess::PieceType::BISHOP, color).count();
        npm += 5 * board.pieces(chess::PieceType::ROOK, color).count();
        npm += 9 * board.pieces(chess::PieceType::QUEEN, color).count();
    }
    score = score * (650 + npm * 6) / 1024;

    return score;
}

static inline uint64_t getPawnKey(const chess::Board& board) {
    uint64_t wp = board.pieces(chess::PieceType::PAWN, chess::Color::WHITE).getBits();
    uint64_t bp = board.pieces(chess::PieceType::PAWN, chess::Color::BLACK).getBits();
    uint64_t h = wp * 0x9E3779B97F4A7C15ULL;
    h ^= bp * 0x517CC1B727220A95ULL;
    h ^= h >> 32;
    h *= 0x6C62272E07BB0142ULL;
    h ^= h >> 32;
    h *= 0x62B821756295C58DULL;
    h ^= h >> 28;
    return h;
}

static inline uint64_t getMaterialKey(const chess::Board& board) {
    constexpr chess::PieceType pts[5] = {
        chess::PieceType::PAWN, chess::PieceType::KNIGHT,
        chess::PieceType::BISHOP, chess::PieceType::ROOK,
        chess::PieceType::QUEEN
    };
    constexpr chess::Color cols[2] = {chess::Color::WHITE, chess::Color::BLACK};
    uint64_t h = 0;
    for (int c = 0; c < 2; ++c) {
        for (int pt = 0; pt < 5; ++pt) {
            int cnt = board.pieces(pts[pt], cols[c]).count();
            h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(cnt + 1 + pt * 16 + c * 128);
        }
    }
    h ^= h >> 32;
    return h;
}

static inline uint64_t correctionZobristPiece(chess::Piece piece, int square) {
    static const auto table = []() {
        std::array<std::array<uint64_t, 64>, 12> keys{};
        uint64_t state = 0x9E3779B97F4A7C15ULL;

        auto splitmix64 = [&state]() {
            uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };

        for (int p = 0; p < 12; ++p)
            for (int sq = 0; sq < 64; ++sq)
                keys[p][sq] = splitmix64();
        return keys;
    }();

    return table[static_cast<int>(piece)][square];
}

static inline uint64_t getMajorKey(const chess::Board& board, chess::Color color) {
    uint64_t h = 0;

    // major-piece key: actual Zobrist keys for every non-pawn,
    // non-empty piece, including the king, keyed separately for each color.
    for (int pt = static_cast<int>(chess::PieceType::KNIGHT);
         pt <= static_cast<int>(chess::PieceType::KING); ++pt) {
        chess::PieceType piece_type(static_cast<chess::PieceType::underlying>(pt));
        chess::Bitboard pieces = board.pieces(piece_type, color);

        while (!pieces.empty()) {
            const int sq = pieces.lsb();
            pieces.clear(sq);
            chess::Piece piece(piece_type, color);
            h ^= correctionZobristPiece(piece, sq);
        }
    }

    return h;
}

struct CorrectionKeys {
    uint64_t pawn_key = 0;
    uint64_t material_key = 0;
    uint64_t major_key[2] = {0, 0};
};

static inline CorrectionKeys getCorrectionKeys(const chess::Board& board) {
    CorrectionKeys keys;
    keys.pawn_key = getPawnKey(board);
    keys.material_key = getMaterialKey(board);
    keys.major_key[static_cast<int>(chess::Color::WHITE)] =
        getMajorKey(board, chess::Color(chess::Color::WHITE));
    keys.major_key[static_cast<int>(chess::Color::BLACK)] =
        getMajorKey(board, chess::Color(chess::Color::BLACK));
    return keys;
}

static inline bool getCorrectionContinuationKeys(int ply_from_root, const SearchStack* ss,
                                                 chess::PieceType& our_previous_piece,
                                                 chess::Square& our_previous_target,
                                                 chess::PieceType& their_previous_piece,
                                                 chess::Square& their_previous_target) {
    if (ply_from_root < 2 || ss == nullptr) return false;

    const SearchStack& our_previous = ss[ply_from_root - 2];
    const SearchStack& their_previous = ss[ply_from_root - 1];

    if (our_previous.current_move == chess::Move() ||
        their_previous.current_move == chess::Move()) return false;
    if (our_previous.moved_piece == chess::Piece::NONE ||
        their_previous.moved_piece == chess::Piece::NONE) return false;

    our_previous_piece = our_previous.moved_piece.type();
    our_previous_target = our_previous.current_move.to();
    their_previous_piece = their_previous.moved_piece.type();
    their_previous_target = their_previous.current_move.to();
    return true;
}

static inline int correctedEval(int raw_eval, chess::Color side, const CorrectionKeys& keys,
                                const HistoryTables& hist,
                                int ply_from_root = 0, const SearchStack* ss = nullptr) {
    const int major_white = static_cast<int>(chess::Color::WHITE);
    const int major_black = static_cast<int>(chess::Color::BLACK);

    int corr = hist.correction.get(side, keys.pawn_key)
             + hist.materialCorrection.get(side, keys.material_key)
             + hist.majorCorrection[major_white].get(side, keys.major_key[major_white])
             + hist.majorCorrection[major_black].get(side, keys.major_key[major_black]);

    chess::PieceType our_previous_piece;
    chess::Square our_previous_target;
    chess::PieceType their_previous_piece;
    chess::Square their_previous_target;
    if (getCorrectionContinuationKeys(ply_from_root, ss,
                                      our_previous_piece, our_previous_target,
                                      their_previous_piece, their_previous_target)) {
        corr += hist.correctionContinuation.get(side,
                    our_previous_piece, our_previous_target,
                    their_previous_piece, their_previous_target);
    }

    return std::clamp(raw_eval + corr, -MATE_SCORE + 1, MATE_SCORE - 1);
}

static inline void updateCorrection(chess::Color side, const CorrectionKeys& keys,
                                    int depth, int raw_static_eval, int score,
                                    HistoryTables& hist,
                                    int ply_from_root = 0, const SearchStack* ss = nullptr) {
    if (depth < 4) return;
    if (std::abs(raw_static_eval) >= MATE_SCORE - 200) return;
    if (std::abs(score) >= MATE_SCORE - 200) return;

    // Correction history has changed while searching this node's subtree.
    // Reapply it to the unchanged raw evaluation before measuring the residual.
    const int corrected_eval = correctedEval(raw_static_eval, side, keys, hist,
                                             ply_from_root, ss);
    const int diff = score - corrected_eval;

    hist.correction.update(side, keys.pawn_key, diff, depth);
    hist.materialCorrection.update(side, keys.material_key, diff, depth);

    const int major_white = static_cast<int>(chess::Color::WHITE);
    const int major_black = static_cast<int>(chess::Color::BLACK);
    hist.majorCorrection[major_white].update(side, keys.major_key[major_white], diff, depth);
    hist.majorCorrection[major_black].update(side, keys.major_key[major_black], diff, depth);

    chess::PieceType our_previous_piece;
    chess::Square our_previous_target;
    chess::PieceType their_previous_piece;
    chess::Square their_previous_target;
    if (getCorrectionContinuationKeys(ply_from_root, ss,
                                      our_previous_piece, our_previous_target,
                                      their_previous_piece, their_previous_target)) {
        hist.correctionContinuation.update(side,
            our_previous_piece, our_previous_target,
            their_previous_piece, their_previous_target, diff, depth);
    }
}

bool isDrawByRepetition(const chess::Board& board) {
    return board.isRepetition(1);
}

bool isDrawByFiftyMove(const chess::Board& board) {
    return board.halfMoveClock() >= 100;
}

int getDrawScore(int) {
    return CONTEMPT;
}

struct CaptureSearchInfo {
    chess::Move move;
    int piece_type;
    int to_sq;
    int captured_type;
};

static inline bool extractCaptureInfo(const chess::Board& board,
                                      const chess::Move& move,
                                      CaptureSearchInfo& info) {
    // Castling is quiet; its to() is own rook, must not pollute capture history.
    if (move.typeOf() == chess::Move::CASTLING) return false;
    chess::Piece attacker = board.at(move.from());
    chess::Piece captured;
    if (move.typeOf() == chess::Move::ENPASSANT) {
        chess::Square capSq(move.to().file(), move.from().rank());
        captured = board.at(capSq);
    } else {
        captured = board.at(move.to());
    }
    if (captured == chess::Piece::NONE) return false;
    info.move = move;
    info.piece_type = static_cast<int>(attacker.type());
    info.to_sq = move.to().index();
    info.captured_type = static_cast<int>(captured.type());
    return true;
}

// Helper to detect if a move changes Horizontal Mirroring state
static inline bool isHmChanging(const chess::Board& board, const chess::Move& move) {
    chess::Piece piece = board.at(move.from());
    if (piece.type() == chess::PieceType::KING) {
        chess::Square old_ksq = move.from();
        chess::Square new_ksq = move.to();
        if (move.typeOf() == chess::Move::CASTLING) {
            bool king_side = move.to().index() > move.from().index();
            new_ksq = chess::Square::castling_king_square(king_side, piece.color());
        }
        // Check if crossing the D/E file boundary
        if (((old_ksq.index() % 8) > 3) != ((new_ksq.index() % 8) > 3)) {
            return true;
        }
    }
    return false;
}

void updateAccumulatorForMove(AccumulatorStack& accStack, chess::Board& board,
                              const chess::Move& move) {
    auto moveType = move.typeOf();

    chess::Square wk = board.kingSq(chess::Color::WHITE);
    chess::Square bk = board.kingSq(chess::Color::BLACK);

    chess::Piece piece = board.at(move.from());
    if (piece.type() == chess::PieceType::KING) {
        chess::Square new_ksq = move.to();
        if (moveType == chess::Move::CASTLING) {
            bool king_side = move.to().index() > move.from().index();
            new_ksq = chess::Square::castling_king_square(king_side, piece.color());
        }
        if (piece.color() == chess::Color::WHITE) wk = new_ksq;
        else bk = new_ksq;
    }

    if (moveType == chess::Move::NORMAL) {
        chess::Piece piece = board.at(move.from());
        chess::Piece captured = board.at(move.to());
        if (captured != chess::Piece::NONE)
            accStack.current().remove_piece(captured, move.to(), wk, bk);
        accStack.current().move_piece(piece, move.from(), move.to(), wk, bk);
    } else if (moveType == chess::Move::PROMOTION) {
        chess::Piece pawn = board.at(move.from());
        chess::Piece captured = board.at(move.to());
        chess::Piece promotedPiece = chess::Piece(move.promotionType(), pawn.color());
        if (captured != chess::Piece::NONE)
            accStack.current().remove_piece(captured, move.to(), wk, bk);
        accStack.current().remove_piece(pawn, move.from(), wk, bk);
        accStack.current().add_piece(promotedPiece, move.to(), wk, bk);
    } else if (moveType == chess::Move::ENPASSANT) {
        chess::Piece pawn = board.at(move.from());
        chess::Square capturedPawnSq(move.to().file(), move.from().rank());
        chess::Piece capturedPawn = board.at(capturedPawnSq);
        accStack.current().remove_piece(capturedPawn, capturedPawnSq, wk, bk);
        accStack.current().move_piece(pawn, move.from(), move.to(), wk, bk);
    } else if (moveType == chess::Move::CASTLING) {
        chess::Square king_from = move.from();
        chess::Square rook_from = move.to();
        bool king_side = rook_from > king_from;
        chess::Color c = board.at(king_from).color();
        chess::Square king_to = chess::Square::castling_king_square(king_side, c);
        chess::Square rook_to = chess::Square::castling_rook_square(king_side, c);
        chess::Piece king_piece = chess::Piece(chess::PieceType::KING, c);
        chess::Piece rook_piece = chess::Piece(chess::PieceType::ROOK, c);
        accStack.current().remove_piece(king_piece, king_from, wk, bk);
        accStack.current().remove_piece(rook_piece, rook_from, wk, bk);
        accStack.current().add_piece(king_piece, king_to, wk, bk);
        accStack.current().add_piece(rook_piece, rook_to, wk, bk);
    }
}

struct SEResult {
    int ext = 0;
    bool multicut = false;
    int mcScore = 0;
};

static inline void updateContHist(int ply_from_root, const SearchStack* ss,
                                  chess::Piece piece, chess::Square to, int bonus,
                                  HistoryTables& hist) {
    if (ply_from_root >= 1 &&
        ss[ply_from_root - 1].moved_piece != chess::Piece::NONE) {
        hist.contHist1.update(ss[ply_from_root - 1].moved_piece,
                              ss[ply_from_root - 1].current_move.to(),
                              piece, to, bonus);
    }
    if (ply_from_root >= 2 &&
        ss[ply_from_root - 2].moved_piece != chess::Piece::NONE) {
        hist.contHist2.update(ss[ply_from_root - 2].moved_piece,
                              ss[ply_from_root - 2].current_move.to(),
                              piece, to, bonus);
    }
}

static inline int getCombinedHist(chess::Color side,
                                  const chess::Move& move, chess::Piece piece,
                                  int ply_from_root, const SearchStack* ss,
                                  const HistoryTables& hist) {
    int h = hist.butterfly.get(side, move.from(), move.to());
    if (ply_from_root >= 1 &&
        ss[ply_from_root - 1].moved_piece != chess::Piece::NONE) {
        h += hist.contHist1.get(ss[ply_from_root - 1].moved_piece,
                                ss[ply_from_root - 1].current_move.to(),
                                piece, move.to());
    }
    if (ply_from_root >= 2 &&
        ss[ply_from_root - 2].moved_piece != chess::Piece::NONE) {
        h += hist.contHist2.get(ss[ply_from_root - 2].moved_piece,
                                ss[ply_from_root - 2].current_move.to(),
                                piece, move.to());
    }
    return h;
}

SEResult probeSingularExtension(chess::Board& board, int depth, int beta, int ply_from_root,
                                ThreadInfo& thread, const TimeManager* tm, SearchStats& stats,
                                chess::Move tt_move, uint64_t hash,
                                bool is_pv_node, bool is_quiet_move, SearchStack* ss,
                                bool cutNode) {
    SEResult out;
    if (depth < SE_MIN_DEPTH || tt_move == chess::Move()) return out;

    TTEntry te;
    if (!peekTT(hash, te)) return out;
    if (chess::Move(te.best_move) != tt_move) return out;
    if (te.flag == TT_UPPER) return out;
    if (te.depth < depth - SE_DEPTH_TOL) return out;

    int tt_score = te.score;
    if (tt_score >= MATE_SCORE - 100) tt_score -= ply_from_root;
    else if (tt_score <= -MATE_SCORE + 100) tt_score += ply_from_root;
    if (std::abs(tt_score) >= MATE_SCORE - 100) return out;

    int singular_beta = std::max(-MATE_SCORE + 1, tt_score - depth * SE_MARGIN_PER_DEPTH);
    int seDepth = (depth - 1) / 2;
    if (seDepth <= 0) return out;

    int val = alphaBeta(board, seDepth, singular_beta - 1, singular_beta,
                        ply_from_root, thread, tm, stats, false, chess::Move(), ss,
                        tt_move, cutNode);

    if (val < singular_beta) {
        int ext = 1;
        if (!is_pv_node && val + SE_DOUBLE_BIAS < singular_beta)
            ext += 1;
        if (!is_pv_node && is_quiet_move && val + SE_TRIPLE_BIAS < singular_beta)
            ext += 1;
        out.ext = ext;
        return out;
    }

    if (singular_beta >= beta) {
        out.multicut = true;
        out.mcScore = singular_beta;
        return out;
    }

    if (tt_score >= beta)
        out.ext = -1;

    return out;
}

std::vector<chess::Move> extractPV(chess::Board board, int max_depth) {
    std::vector<chess::Move> pv;
    for (int i = 0; i < max_depth; ++i) {
        TTEntry entry;
        if (!peekTT(getZobristHash(board), entry) || entry.best_move == 0)
            break;
        chess::Move move = chess::Move(entry.best_move);

        chess::Movelist legal_moves;
        chess::movegen::legalmoves(legal_moves, board);

        bool is_legal = false;
        for (const auto& m : legal_moves) {
            if (m == move) {
                is_legal = true;
                break;
            }
        }
        if (!is_legal) break;

        pv.push_back(move);
        board.makeMove(move);

        if (board.isRepetition(1) || board.halfMoveClock() >= 100)
            break;

        chess::Movelist next_moves;
        chess::movegen::legalmoves(next_moves, board);
        if (next_moves.empty())
            break;
    }
    return pv;
}

int quiescence(chess::Board& board, int alpha, int beta,
               ThreadInfo& thread, int ply_from_root, SearchStats& stats,
               bool countNode, SearchStack* ss) {
    // The caller may already have counted this node.
    if (countNode) stats.addNode();

    if (stats.stopped)
        return alpha;

    // See if qs isnt taking too long.
    if ((stats.nodes & 255) == 0 && stats.abortFlag &&
        stats.abortFlag->load(std::memory_order_relaxed)) {
        stats.stopped = true;
        return alpha;
    }

    if (ply_from_root >= MAX_PLY) {
        int raw_eval = scaleNNUE(g_nnue.evaluate(board, thread), board);
        return correctedEval(raw_eval, board.sideToMove(), getCorrectionKeys(board),
                              (*thread.history), ply_from_root, ss);
    }

    if (isDrawByRepetition(board) || isDrawByFiftyMove(board))
        return getDrawScore(ply_from_root);

    bool in_check = board.inCheck();

    uint64_t hash = getZobristHash(board);
    TTEntry te;
    chess::Move tt_move = chess::Move();
    bool tt_hit = peekTT(hash, te);

    if (tt_hit) {
        tt_move = chess::Move(te.best_move);
        int tt_score = te.score;
        if (tt_score >= MATE_SCORE - 100) tt_score -= ply_from_root;
        else if (tt_score <= -MATE_SCORE + 100) tt_score += ply_from_root;

        if (te.depth >= 0) {
            if (te.flag == TT_EXACT) return tt_score;
            if (te.flag == TT_LOWER && tt_score >= beta) return tt_score;
            if (te.flag == TT_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    int original_alpha = alpha;
    int best_score;

    CorrectionKeys correction_keys;

    if (!in_check) {
        int raw_eval = scaleNNUE(g_nnue.evaluate(board, thread), board);
        correction_keys = getCorrectionKeys(board);
        best_score = correctedEval(raw_eval, board.sideToMove(), correction_keys,
                                    (*thread.history), ply_from_root, ss);
        if (best_score >= beta) {
            storeTT(hash, 0, best_score, chess::Move(), TT_LOWER, ply_from_root);
            return best_score;
        }
        if (best_score > alpha)
            alpha = best_score;
    } else {
        best_score = -MATE_SCORE + ply_from_root;
    }

    QSearchMovePicker mp(board, tt_move, in_check, &(*thread.history));
    chess::Move best_move;
    bool searched_any = false;

    while (true) {
        chess::Move move = mp.next();
        if (move == chess::Move()) break;
        searched_any = true;

        bool is_tactical = move.typeOf() != chess::Move::CASTLING &&
                           (board.at(move.to()) != chess::Piece::NONE ||
                            move.typeOf() == chess::Move::PROMOTION ||
                            move.typeOf() == chess::Move::ENPASSANT);

        if (!in_check && is_tactical && !chess::see::see_ge(board, move, 0))
            continue;

        chess::Piece moved_piece = board.at(move.from());
        chess::Move saved_current_move;
        chess::Piece saved_moved_piece = chess::Piece::NONE;
        if (ss != nullptr) {
            saved_current_move = ss[ply_from_root].current_move;
            saved_moved_piece = ss[ply_from_root].moved_piece;
            ss[ply_from_root].current_move = move;
            ss[ply_from_root].moved_piece = moved_piece;
        }

        thread.accumulatorStack.push();
        bool hm_changed = isHmChanging(board, move);
        if (hm_changed) {
            board.makeMove(move);
            thread.accumulatorStack.current().resetAccumulators(board);
        } else {
            updateAccumulatorForMove(thread.accumulatorStack, board, move);
            board.makeMove(move);
        }

        int eval = -quiescence(board, -beta, -alpha, thread, ply_from_root + 1, stats,
                               /*countNode=*/true, ss);

        board.unmakeMove(move);
        thread.accumulatorStack.pop();

        if (ss != nullptr) {
            ss[ply_from_root].current_move = saved_current_move;
            ss[ply_from_root].moved_piece = saved_moved_piece;
        }

        if (stats.stopped)
            return alpha;

        if (eval > best_score) {
            best_score = eval;
            best_move = move;
        }

        if (eval >= beta) {
            storeTT(hash, 0, best_score, best_move, TT_LOWER, ply_from_root);
            return best_score;
        }

        if (eval > alpha)
            alpha = eval;
    }

    if (in_check && !searched_any)
        return -MATE_SCORE + ply_from_root;

    TTFlag flag = (best_score > original_alpha) ? TT_EXACT : TT_UPPER;
    if (best_move != chess::Move() || !in_check)
        storeTT(hash, 0, best_score, best_move, flag, ply_from_root);

    return best_score;
}

int alphaBeta(chess::Board& board, int depth, int alpha, int beta, int ply_from_root,
              ThreadInfo& thread, const TimeManager* tm, SearchStats& stats, bool allow_null,
              chess::Move previous_move, SearchStack* ss, chess::Move excluded_move,
              bool cutNode) {
    stats.addNode();

    alpha = std::max(alpha, -MATE_SCORE + ply_from_root);
    beta  = std::min(beta,   MATE_SCORE - ply_from_root - 1);

    if (alpha >= beta) return alpha;

    if (ply_from_root >= MAX_PLY) {
        int raw_eval = scaleNNUE(g_nnue.evaluate(board, thread), board);
        return correctedEval(raw_eval, board.sideToMove(), getCorrectionKeys(board),
                              (*thread.history), ply_from_root, ss);
    }

    if (stats.stopped || (tm && tm->should_stop(stats.nodes))) {
        stats.stopped = true;
        return alpha;
    }

    bool in_check = board.inCheck();

    if (ply_from_root > 0) {
        if (isDrawByRepetition(board)) return getDrawScore(ply_from_root);
        if (isDrawByFiftyMove(board))  return getDrawScore(ply_from_root);
    }

    if (depth <= 0 && !in_check)
        return quiescence(board, alpha, beta, thread, ply_from_root, stats, /*countNode=*/false, ss);

    bool is_pv_node = (beta - alpha) > 1;
    if (is_pv_node)
        cutNode = false;

    bool in_singular_search = (excluded_move != chess::Move());

    uint64_t hash = getZobristHash(board);
    int tt_score = 0;
    chess::Move tt_move = chess::Move();
    int tt_depth = 0;
    TTFlag tt_flag = TT_EXACT;
    bool tt_hit = false;
    bool tt_pv = is_pv_node;

    if (!in_singular_search) {
        TTEntry te;
        tt_hit = peekTT(hash, te);
        if (tt_hit) {
            tt_move  = chess::Move(te.best_move);
            tt_depth = te.depth;
            tt_flag  = te.flag;
            tt_score = te.score;
            tt_pv    = tt_pv || te.pv;

            if (tt_score >= MATE_SCORE - 100) tt_score -= ply_from_root;
            else if (tt_score <= -MATE_SCORE + 100) tt_score += ply_from_root;

            if (!is_pv_node && ply_from_root > 0 && te.depth >= depth) {
                if (te.flag == TT_EXACT) return tt_score;
                if (te.flag == TT_LOWER && tt_score >= beta)  return tt_score;
                if (te.flag == TT_UPPER && tt_score <= alpha) return tt_score;
            }
        }
    }

    // IID reduction when no TT move
    if (!in_singular_search && !is_pv_node && depth >= 4 &&
        tt_move == chess::Move() && !in_check) {
        depth--;
    }

    int raw_static_eval = 0;
    int static_eval = 0;
    bool improving = false;
    uint64_t pawn_key = getPawnKey(board);
    CorrectionKeys correction_keys;
    correction_keys.pawn_key = pawn_key;

    if (!in_check) {
        correction_keys = getCorrectionKeys(board);
        pawn_key = correction_keys.pawn_key;
        raw_static_eval = scaleNNUE(g_nnue.evaluate(board, thread), board);
        static_eval = correctedEval(raw_static_eval, board.sideToMove(), correction_keys,
                                     (*thread.history), ply_from_root, ss);

        ss[ply_from_root].static_eval = static_eval;

        if (tt_hit && !in_singular_search && std::abs(tt_score) < MATE_SCORE - 100) {
            if (tt_flag == TT_EXACT ||
                (tt_flag == TT_LOWER && tt_score > static_eval) ||
                (tt_flag == TT_UPPER && tt_score < static_eval)) {
                static_eval = tt_score;
            }
        }

        if (ply_from_root >= 2 && ss[ply_from_root - 2].static_eval != -MATE_SCORE)
            improving = ss[ply_from_root].static_eval > ss[ply_from_root - 2].static_eval;
        else if (ply_from_root >= 4 && ss[ply_from_root - 4].static_eval != -MATE_SCORE)
            improving = ss[ply_from_root].static_eval > ss[ply_from_root - 4].static_eval;
    } else {
        ss[ply_from_root].static_eval = -MATE_SCORE;
    }

    int extension = in_check ? 1 : 0;

    // Reverse futility pruning
    int rfp_margin = (improving ? RFP_IMPROVING_MARGIN : RFP_NO_IMPROVING_MARGIN) * depth;
    if (!is_pv_node && !in_check && !in_singular_search &&
        depth <= 7 && depth >= 1 && std::abs(beta) < MATE_SCORE - 100) {
        if (static_eval - rfp_margin >= beta)
            return (static_eval + beta) / 2;
    }

    // Razoring
    if (!is_pv_node && !in_check && !in_singular_search && depth <= 3) {
        int razor_margin = (depth == 1) ? RAZOR_MARGIN_D1 :
                           (depth == 2) ? RAZOR_MARGIN_D2 : RAZOR_MARGIN_D3;
        if (static_eval + razor_margin <= alpha) {
            int razor_score = quiescence(board, alpha, beta, thread, ply_from_root, stats,
                                         /*countNode=*/true, ss);
            if (razor_score <= alpha)
                return razor_score;
        }
    }

    // Null move pruning
    if (allow_null && !in_check && !is_pv_node && !in_singular_search &&
        depth >= 3 && hasNonPawnMaterial(board) && static_eval >= beta + 30) {
        int R = 3 + depth / 3 + (improving ? 1 : 0);
        R = std::min(R, depth - 1);

        // A null move does not change pieces.
        board.makeNullMove();
        thread.accumulatorStack.push();

        ss[ply_from_root].current_move = chess::Move();
        ss[ply_from_root].moved_piece = chess::Piece::NONE;

        int null_score = -alphaBeta(board, depth - R - 1, -beta, -beta + 1,
                                    ply_from_root + 1, thread, tm, stats, false,
                                    chess::Move(), ss, chess::Move(), !cutNode);

        thread.accumulatorStack.pop();
        board.unmakeNullMove();

        if (stats.stopped)
            return alpha;

        if (null_score >= beta) {
            if (null_score >= MATE_SCORE - 100) return beta;
            return null_score;
        } else if (null_score >= beta - 60 && depth >= 2 && std::abs(beta) < MATE_SCORE - 100) {
            depth--;
        } //Eren`s idea, was like 17 elo on stc and ltc idk why everybody salty and saying it antyscales.
    }

    // ProbCut
    int probcut_beta = beta + PROBCUT_BETA_MARGIN - PROBCUT_IMPROVING_MARGIN * int(improving);
    if (!in_singular_search && !is_pv_node && !in_check &&
        depth >= PROBCUT_MIN_DEPTH && std::abs(beta) < MATE_SCORE - 200 &&
        hasNonPawnMaterial(board)) {

        bool tt_gate = true;
        if (tt_move != chess::Move() && tt_depth >= depth - 3 && tt_score < probcut_beta)
            tt_gate = false;

        if (tt_gate) {
            int probcut_depth = depth - (improving ? PROBCUT_IMPROVING_DEPTH_SUBTRACTOR : PROBCUT_DEPTH_SUBTRACTOR);

            chess::Movelist tactical_moves;
            chess::movegen::legalmoves<chess::movegen::MoveGenType::CAPTURE>(tactical_moves, board);

            struct ProbCutMove {
                chess::Move mv;
                int score;
            };
            constexpr size_t PROBCUT_MOVE_SLOTS = 64;
            ProbCutMove probcut_moves[PROBCUT_MOVE_SLOTS];
            size_t probcut_count = 0;

            for (const auto& mv : tactical_moves) {
                bool is_promotion = mv.typeOf() == chess::Move::PROMOTION;
                if (!chess::see::see_ge(board, mv, PROBCUT_SEE_THRESHOLD))
                    continue;

                int victim = 0;
                if (mv.typeOf() == chess::Move::ENPASSANT)
                    victim = pieceValue(chess::PieceType::PAWN);
                else if (board.at(mv.to()) != chess::Piece::NONE)
                    victim = pieceValue(board.at(mv.to()).type());

                int attacker = pieceValue(board.at(mv.from()).type());
                int move_score = victim * 10 - attacker + (is_promotion ? 500 : 0);
                if (probcut_count >= PROBCUT_MOVE_SLOTS)
                    break;
                probcut_moves[probcut_count].mv = mv;
                probcut_moves[probcut_count].score = move_score;
                ++probcut_count;
            }

            std::sort(probcut_moves, probcut_moves + probcut_count,
                      [](const ProbCutMove& a, const ProbCutMove& b) {
                          return a.score > b.score;
                      });

            for (size_t i = 0; i < std::min(probcut_count, size_t(PROBCUT_MAX_MOVES)); ++i) {
                const auto& move = probcut_moves[i].mv;
                chess::Piece pc_piece = board.at(move.from());

                thread.accumulatorStack.push();
                bool hm_changed = isHmChanging(board, move);
                if (hm_changed) {
                    board.makeMove(move);
                    thread.accumulatorStack.current().resetAccumulators(board);
                } else {
                    updateAccumulatorForMove(thread.accumulatorStack, board, move);
                    board.makeMove(move);
                }

                ss[ply_from_root].current_move = move;
                ss[ply_from_root].moved_piece = pc_piece;

                int probcut_value = -quiescence(board, -probcut_beta, -probcut_beta + 1,
                                                thread, ply_from_root + 1, stats,
                                                /*countNode=*/true, ss);

                if (probcut_value >= probcut_beta) {
                    probcut_value = -alphaBeta(board, probcut_depth,
                                               -probcut_beta, -probcut_beta + 1,
                                               ply_from_root + 1, thread, tm, stats, false,
                                               move, ss, chess::Move(), !cutNode);
                }

                board.unmakeMove(move);
                thread.accumulatorStack.pop();

                if (stats.stopped)
                    break;

                if (probcut_value >= probcut_beta) {
                    storeTT(hash, probcut_depth, probcut_value, move, TT_LOWER, ply_from_root);
                    return probcut_value;
                }

                if (tm && tm->should_stop(stats.nodes))
                    break;
            }
        }
    }

    // Small ProbCut via TT
    int small_probcut_beta = beta + SPROBCUT_BETA_MARGIN;
    if (!in_singular_search && !is_pv_node && tt_move != chess::Move() &&
        tt_flag == TT_LOWER && tt_depth >= depth - SPROBCUT_TT_DEPTH_SUBTRACTOR &&
        tt_score >= small_probcut_beta && std::abs(tt_score) < MATE_SCORE - 200 &&
        std::abs(beta) < MATE_SCORE - 200) {
        return small_probcut_beta;
    }

    chess::Move counter_move = thread.history->counter.get(previous_move);
    chess::Color side_to_move = board.sideToMove();
    MovePickerContext mpCtx(tt_move, counter_move, side_to_move, ply_from_root, ss, pawn_key,
                            &(*thread.history));

    MovePicker mp(board, mpCtx, depth, false, /*use_policy=*/g_use_policy);

    chess::Move best_move;
    int best_score = -MATE_SCORE;
    int original_alpha = alpha;

    auto tryUpdateCorrection = [&](int score, chess::Move mv, bool is_quiet_mv) {
        if (in_singular_search || in_check) return;

        // The correction history may have changed while searching this position's
        // subtree, so first do it to eval.
        const int recorrected_eval = correctedEval(raw_static_eval, side_to_move, correction_keys,
                                                   (*thread.history), ply_from_root, ss);

        if (score >= beta) {
            if (score > recorrected_eval && is_quiet_mv)
                updateCorrection(side_to_move, correction_keys, depth, raw_static_eval, score,
                                 (*thread.history), ply_from_root, ss);
        } else if (score <= original_alpha) {
            if (score < recorrected_eval && (mv == chess::Move() || is_quiet_mv))
                updateCorrection(side_to_move, correction_keys, depth, raw_static_eval, score,
                                 (*thread.history), ply_from_root, ss);
        } else {
            if (mv != chess::Move() && is_quiet_mv)
                updateCorrection(side_to_move, correction_keys, depth, raw_static_eval, score,
                                 (*thread.history), ply_from_root, ss);
        }
    };

    chess::Move quiets_searched[MAX_QUIETS_TRACKED];
    int quiets_count = 0;
    CaptureSearchInfo captures_searched[MAX_CAPTURES_TRACKED];
    int captures_count = 0;
    int move_count = 0;
    bool had_non_excluded_move = false;

    while (true) {
        bool is_quiet = false;
        chess::Move move = mp.next(is_quiet);
        if (move == chess::Move()) break;

        if (move == excluded_move) continue;
        had_non_excluded_move = true;

        bool is_noisy = !is_quiet;

        // SEE pruning for noisy moves
        if (!is_pv_node && !in_check && is_noisy && depth <= 8 &&
            best_score > -MATE_SCORE + 100 &&
            !chess::see::see_ge(board, move, -SEE_NOISY_MARGIN * depth)) {
            continue;
        }

        // SEE pruning for quiets: skip shallow quiet moves that lose material
        // by moving onto an already-defended square.
        if (!is_pv_node && !in_check && depth <= 8 &&
            is_quiet && move != tt_move && best_score > -MATE_SCORE + 100 &&
            !chess::see::see_ge(board, move, -SEE_QUIET_MARGIN * depth)) {
            continue;
        }

        // Late move pruning
        const int lmp_limit = (3 + depth * depth) / (improving ? 1 : 2);
        if (!is_pv_node && !in_check && depth <= 8 &&
            is_quiet && move != tt_move && best_score > -MATE_SCORE + 100 &&
            move_count >= lmp_limit) {
            mp.skipQuiets();
            continue;
        }

        chess::Piece moved_piece = board.at(move.from());
        int combined_hist = is_quiet
            ? getCombinedHist(side_to_move, move, moved_piece, ply_from_root, ss, (*thread.history))
            : 0;

        // History pruning
        if (!is_pv_node && !in_check && depth <= 4 &&
            is_quiet && move_count >= 3 && move != tt_move && best_score > -MATE_SCORE + 100) {
            if (combined_hist < -2000 * depth)
                continue;
        }

        // Singular extension
        int se_ext = 0;
        if (!in_singular_search && move == tt_move && !in_check) {
            auto se = probeSingularExtension(board, depth, beta, ply_from_root,
                                             thread, tm, stats, tt_move, hash,
                                             is_pv_node, is_quiet, ss, cutNode);
            if (stats.stopped)
                return alpha;
            if (se.multicut)
                return se.mcScore;
            se_ext = std::clamp(se.ext, -1, 3);
        }

        move_count++;

        int check_cache = -1; // -1 unknown, 0 no check, 1 check
        auto givesCheck = [&]() -> bool {
            if (in_check) return false;
            if (check_cache < 0) {
                check_cache =
                    (board.givesCheck(move) != chess::CheckType::NO_CHECK) ? 1 : 0;
            }
            return check_cache == 1;
        };
        // Futility pruning
        if (!is_pv_node && !in_check &&
            depth <= 7 && is_quiet && move != tt_move && best_score > -MATE_SCORE + 100 &&
            std::abs(alpha) < MATE_SCORE - 100) {
            int futility_margin = FUTILITY_BASE_MARGIN
                                + FUTILITY_PER_DEPTH_MARGIN * depth
                                + combined_hist / 64;
            if (static_eval + futility_margin <= alpha && !givesCheck()) {
                continue;
            }
        }

        int local_extension = extension + se_ext;
        int new_depth = depth + local_extension - 1;

        bool can_reduce_capture = false;
        int capture_reduction = 0;
        if (!in_check && is_noisy && move != tt_move && move_count > 1 &&
            depth >= 3 && new_depth > 1 && move.typeOf() != chess::Move::PROMOTION &&
            (!tt_pv || cutNode) && !givesCheck()) {
            CaptureSearchInfo ci;
            if (extractCaptureInfo(board, move, ci)) {
                int captured_val = pieceValue(chess::PieceType(static_cast<chess::PieceType::underlying>(ci.captured_type)));
                bool unlikely_to_beat_alpha = (static_eval + captured_val <= alpha);
                bool see_good = chess::see::see_ge(board, move, 0);
                if (unlikely_to_beat_alpha || !see_good || cutNode) {
                    int cap_idx = std::min(captures_count + 1, 63);
                    capture_reduction = lmr_table[std::min(depth, 63)][cap_idx] / 2;
                    if (!tt_pv)
                        capture_reduction += LMR_SCALE;
                    if (!improving)
                        capture_reduction += LMR_SCALE / 2;
                    if (cutNode)
                        capture_reduction += LMR_SCALE;
                    if (see_good)
                        capture_reduction -= LMR_SCALE;

                    int cap_hist = thread.history->capture.get(ci.piece_type, ci.to_sq, ci.captured_type);
                    const int hist_scale = std::min(depth, 8);
                    capture_reduction -= std::clamp(cap_hist * LMR_SCALE * hist_scale / (4096 * 8),
                                                    -LMR_SCALE, LMR_SCALE);
                    capture_reduction = std::clamp(capture_reduction / LMR_SCALE, 0, new_depth - 1);
                    if (capture_reduction > 0)
                        can_reduce_capture = true;
                }
            }
        }

        thread.accumulatorStack.push();
        bool hm_changed = isHmChanging(board, move);
        if (hm_changed) {
            board.makeMove(move);
            thread.accumulatorStack.current().resetAccumulators(board);
        } else {
            updateAccumulatorForMove(thread.accumulatorStack, board, move);
            board.makeMove(move);
        }

        ss[ply_from_root].current_move = move;
        ss[ply_from_root].moved_piece = moved_piece;

        int eval;

        bool can_reduce = can_reduce_capture ||
                          (!in_check && is_quiet && move_count > 1 &&
                           depth >= 3 &&
                           new_depth > 1 && !givesCheck());

        if (can_reduce) {
            int reduction;
            if (can_reduce_capture) {
                reduction = capture_reduction;
            } else {
                reduction = lmr_table[std::min(depth, 63)][std::min(move_count, 63)];
                if (move == tt_move) reduction = 0;
                else if (move_count <= 3) reduction = std::max(0, reduction - LMR_SCALE);
                if (!tt_pv)
                    reduction += LMR_SCALE;
                else if (!is_pv_node && tt_hit && tt_flag == TT_UPPER)
                    reduction += LMR_SCALE;
                if (!improving) reduction += LMR_SCALE;
                if (cutNode) reduction += LMR_CUTNODE_EXTRA * LMR_SCALE;

                int pawn_hist = thread.history->pawn.get(pawn_key, moved_piece, move.to());

                // Scale history adjustments with depth.
                const int hist_scale = std::min(depth, 8);
                reduction -= std::clamp(combined_hist * LMR_SCALE * hist_scale / (4096 * 8),
                                        -2 * LMR_SCALE, 2 * LMR_SCALE);
                reduction -= std::clamp(pawn_hist * LMR_SCALE * hist_scale / (4400 * 8),
                                        -LMR_SCALE, LMR_SCALE);
                reduction = std::clamp(reduction / LMR_SCALE, 0, new_depth - 1);
            }

            if (reduction > 0) {
                eval = -alphaBeta(board, new_depth - reduction, -alpha - 1, -alpha,
                                  ply_from_root + 1, thread, tm, stats, true, move, ss,
                                  chess::Move(), true);
                if (eval > alpha) {
                    eval = -alphaBeta(board, new_depth, -alpha - 1, -alpha,
                                      ply_from_root + 1, thread, tm, stats, true, move, ss,
                                      chess::Move(), !cutNode);
                }
            } else {
                eval = -alphaBeta(board, new_depth, -alpha - 1, -alpha,
                                  ply_from_root + 1, thread, tm, stats, true, move, ss,
                                  chess::Move(), !cutNode);
            }

            if (eval > alpha && eval < beta) {
                eval = -alphaBeta(board, new_depth, -beta, -alpha,
                                  ply_from_root + 1, thread, tm, stats, true, move, ss,
                                  chess::Move(), false);
            }
        } else {
            if (move_count == 1) {
                eval = -alphaBeta(board, new_depth, -beta, -alpha,
                                  ply_from_root + 1, thread, tm, stats, true, move, ss,
                                  chess::Move(), is_pv_node ? false : !cutNode);
            } else {
                eval = -alphaBeta(board, new_depth, -alpha - 1, -alpha,
                                  ply_from_root + 1, thread, tm, stats, true, move, ss,
                                  chess::Move(), true);
                if (eval > alpha && eval < beta) {
                    eval = -alphaBeta(board, new_depth, -beta, -alpha,
                                      ply_from_root + 1, thread, tm, stats, true, move, ss,
                                      chess::Move(), false);
                }
            }
        }

        board.unmakeMove(move);
        thread.accumulatorStack.pop();

        if (stats.stopped)
            return alpha;

        if (eval > best_score) {
            best_score = eval;
            best_move = move;
        }

        if (eval >= beta) {
            if (is_quiet) {
                thread.history->killer.store(ply_from_root, move);
                thread.history->counter.update(previous_move, move);
                bool failed_low = !in_check && static_eval <= alpha;
                int bonus_depth = depth + (failed_low ? 1 : 0);
                int bonus = std::min(1600, 32 * bonus_depth * bonus_depth);
                thread.history->butterfly.update(side_to_move, move.from(), move.to(), bonus);

                chess::Piece cut_piece = board.at(move.from());
                thread.history->pawn.update(pawn_key, cut_piece, move.to(), bonus);
                updateContHist(ply_from_root, ss, cut_piece, move.to(), bonus, (*thread.history));

                for (int q = 0; q < quiets_count; ++q) {
                    thread.history->butterfly.update(side_to_move, quiets_searched[q].from(),
                                                   quiets_searched[q].to(), -bonus / 2);
                    chess::Piece qp = board.at(quiets_searched[q].from());
                    thread.history->pawn.update(pawn_key, qp, quiets_searched[q].to(), -bonus);
                    updateContHist(ply_from_root, ss, qp, quiets_searched[q].to(), -bonus / 2,
                                   (*thread.history));
                }
            } else {
                int bonus = std::min(1600, 32 * depth * depth);
                CaptureSearchInfo ci;
                if (extractCaptureInfo(board, move, ci))
                    thread.history->capture.update(ci.piece_type, ci.to_sq, ci.captured_type, bonus);
            }

            {
                int malus = std::min(1600, 32 * depth * depth);
                for (int c = 0; c < captures_count; ++c) {
                    thread.history->capture.update(captures_searched[c].piece_type,
                                                  captures_searched[c].to_sq,
                                                  captures_searched[c].captured_type,
                                                  -malus);
                }
            }

            if (std::abs(best_score) < MATE_SCORE - 100 && std::abs(original_alpha) < MATE_SCORE - 100) {
                best_score = (best_score * (depth + 4) + beta) / (depth + 5);
            }

            tryUpdateCorrection(best_score, move, is_quiet);

            if (!in_singular_search) {
                storeTT(hash, depth, best_score, best_move, TT_LOWER, ply_from_root, tt_pv);
            }
            return best_score;
        }

        if (eval > alpha)
            alpha = eval;

        if (is_quiet && quiets_count < MAX_QUIETS_TRACKED)
            quiets_searched[quiets_count++] = move;

        if (is_noisy && captures_count < MAX_CAPTURES_TRACKED) {
            CaptureSearchInfo ci;
            if (extractCaptureInfo(board, move, ci))
                captures_searched[captures_count++] = ci;
        }
    }

    if (!had_non_excluded_move) {
        if (in_check) return -MATE_SCORE + ply_from_root;
        return getDrawScore(ply_from_root);
    }

    // PV-node history bonus
    if (best_score > original_alpha && best_move != chess::Move()) {
        if (isQuietMove(board, best_move)) {
            int bonus = std::min(800, 8 * depth * depth);
            thread.history->butterfly.update(side_to_move, best_move.from(), best_move.to(), bonus);

            chess::Piece pv_piece = board.at(best_move.from());
            updateContHist(ply_from_root, ss, pv_piece, best_move.to(), bonus, (*thread.history));

            for (int q = 0; q < quiets_count; ++q) {
                if (quiets_searched[q] != best_move) {
                    thread.history->butterfly.update(side_to_move, quiets_searched[q].from(),
                                                   quiets_searched[q].to(), -bonus / 4);
                    chess::Piece qp = board.at(quiets_searched[q].from());
                    updateContHist(ply_from_root, ss, qp, quiets_searched[q].to(), -bonus / 4,
                                   (*thread.history));
                }
            }
        } else {
            int bonus = std::min(800, 8 * depth * depth);
            CaptureSearchInfo ci;
            if (extractCaptureInfo(board, best_move, ci))
                thread.history->capture.update(ci.piece_type, ci.to_sq, ci.captured_type, bonus);
        }

        {
            int malus = std::min(800, 8 * depth * depth);
            for (int c = 0; c < captures_count; ++c) {
                if (captures_searched[c].move != best_move) {
                    thread.history->capture.update(captures_searched[c].piece_type,
                                                  captures_searched[c].to_sq,
                                                  captures_searched[c].captured_type,
                                                  -malus);
                }
            }
        }
    }

    bool best_is_quiet = (best_move != chess::Move()) && isQuietMove(board, best_move);
    tryUpdateCorrection(best_score, best_move, best_is_quiet);

    if (!in_singular_search) {
        TTFlag flag = (best_score > original_alpha) ? TT_EXACT : TT_UPPER;
        storeTT(hash, depth, best_score, best_move, flag, ply_from_root, tt_pv);
    }

    return best_score;
}

// Root move handling.

struct RootMoveEntry {
    chess::Move move;
    int score = 0;
    bool is_quiet = false;
};

// Shared root search state. Fuhhh
struct RootSearchCtx {
    chess::Board* board = nullptr;
    ThreadInfo* thread = nullptr;
    SearchStack* ss = nullptr;
    SearchStats* stats = nullptr;
    const TimeManager* tm = nullptr;
    const RootPolicy* policy = nullptr;

    // Stop when this counter changes.
    const std::atomic<int>* abortCounter = nullptr;
    int abortValue = 0;

    int depth = 0;
    int alpha = -MATE_SCORE;
    int beta = MATE_SCORE;
    bool rootInCheck = false;
    bool rootLmrEnabled = false;
    chess::Move prevBest;
    uint64_t (*rootMoveNodes)[64] = nullptr;
};

struct RootSearchResult {
    int score = -MATE_SCORE;
    chess::Move move;
    bool stopped = false;
};

// Keep root ordering consistent across workers.
static int scoreRootMove(const chess::Board& board, const chess::Move& move,
                         bool& is_quiet_out, chess::Move best_move,
                         const RootPolicy& rootPolicy, const HistoryTables& hist) {
    if (move == best_move && best_move != chess::Move()) {
        is_quiet_out = isQuietMove(board, move);
        return 3000000;
    }

    bool is_capture = move.typeOf() != chess::Move::CASTLING &&
                      (board.at(move.to()) != chess::Piece::NONE ||
                       move.typeOf() == chess::Move::ENPASSANT);
    bool is_promo = move.typeOf() == chess::Move::PROMOTION;
    is_quiet_out = !is_capture && !is_promo;

    if (is_capture || is_promo) {
        chess::Piece attacker_piece = board.at(move.from());
        chess::Piece captured_piece = chess::Piece::NONE;
        if (move.typeOf() == chess::Move::ENPASSANT) {
            chess::Square capSq(move.to().file(), move.from().rank());
            captured_piece = board.at(capSq);
        } else {
            captured_piece = board.at(move.to());
        }

        int victim = 0;
        if (captured_piece != chess::Piece::NONE)
            victim = pieceValue(captured_piece.type());
        int attacker = pieceValue(attacker_piece.type());

        int tactical = victim * 10 - attacker;
        if (is_promo)
            tactical += 600000 + pieceValue(move.promotionType());

        if (captured_piece != chess::Piece::NONE) {
            tactical += hist.capture.get(
                            static_cast<int>(attacker_piece.type()),
                            move.to().index(),
                            static_cast<int>(captured_piece.type())) / 16;
        }

        if (chess::see::see_ge(board, move, 0))
            return 2000000 + tactical;

        return -1000000 + tactical;
    }

    int sc = 0;
    if (hist.killer.is_killer(0, move))
        sc += 1500000;
    sc += hist.butterfly.get(board.sideToMove(), move.from(), move.to());

    if (rootPolicy.ok) {
        int idx = rootPolicy.find(move);
        if (idx >= 0 && rootPolicy.quiet_rank[idx] >= 0) {
            float rel = rootPolicy.rel[idx];
            float sharp = rootPolicy.quiet_sharpness;
            int policy_bonus = int(1600.0f * rel * sharp);
            policy_bonus = std::clamp(policy_bonus, -5000, 8000);

            int r = rootPolicy.quiet_rank[idx];
            int rank_bonus = 0;
            if (r == 0) rank_bonus = 6000;
            else if (r == 1) rank_bonus = 3500;
            else if (r <= 2) rank_bonus = 2000;
            else if (r <= 5) rank_bonus = 900;
            else if (r <= 10) rank_bonus = 250;

            policy_bonus += int(rank_bonus * sharp);
            sc += policy_bonus;
        }
    }
    return sc;
}

static void buildRootMoveOrder(const chess::Board& board, const chess::Movelist& moves,
                               chess::Move best_move, const RootPolicy& rootPolicy,
                               const HistoryTables& hist, std::vector<RootMoveEntry>& out) {
    out.clear();
    out.reserve(moves.size());

    for (const auto& move : moves) {
        bool q = false;
        int s = scoreRootMove(board, move, q, best_move, rootPolicy, hist);
        out.push_back({move, s, q});
    }

    std::stable_sort(out.begin(), out.end(),
                     [](const RootMoveEntry& a, const RootMoveEntry& b) {
                         return a.score > b.score;
                     });
}

// Search one root move.
static int searchRootMove(const RootSearchCtx& ctx, const RootMoveEntry& rm, int moveIndex,
                          int& alpha, int beta) {
    chess::Board& board = *ctx.board;
    ThreadInfo& thread = *ctx.thread;
    SearchStack* ss = ctx.ss;
    SearchStats& stats = *ctx.stats;
    const TimeManager* tm = ctx.tm;
    const RootPolicy& rootPolicy = *ctx.policy;

    const int depth = ctx.depth;
    const bool rootInCheck = ctx.rootInCheck;
    const bool rootLmrEnabled = ctx.rootLmrEnabled;

    const chess::Move move = rm.move;
    const bool rootIsQuiet = rm.is_quiet;

    chess::Piece root_piece = board.at(move.from());

    thread.accumulatorStack.push();
    bool hm_changed = isHmChanging(board, move);
    if (hm_changed) {
        board.makeMove(move);
        thread.accumulatorStack.current().resetAccumulators(board);
    } else {
        updateAccumulatorForMove(thread.accumulatorStack, board, move);
        board.makeMove(move);
    }

    ss[0].current_move = move;
    ss[0].moved_piece = root_piece;

    bool gives_check = board.inCheck();
    int eval;

    bool is_draw_move = isDrawByRepetition(board) || isDrawByFiftyMove(board);
    if (is_draw_move) {
        eval = -getDrawScore(1);
    } else if (moveIndex == 0) {
        eval = -alphaBeta(board, depth - 1, -beta, -alpha, 1,
                          thread, tm, stats, true, move, ss);
    } else {
        int new_depth = depth - 1;
        int reduction = 0;

        bool can_reduce_root = rootLmrEnabled && !rootInCheck &&
                               !gives_check && rootIsQuiet &&
                               move != ctx.prevBest && new_depth > 1;

        if (can_reduce_root) {
            int move_no = moveIndex + 1;
            reduction = lmr_table[std::min(depth, 63)]
                                [std::min(move_no, 63)];

            if (rootPolicy.ok) {
                int pidx = rootPolicy.find(move);
                if (pidx >= 0 && rootPolicy.quiet_rank[pidx] >= 0) {
                    float rel = rootPolicy.rel[pidx];
                    float sharp = rootPolicy.quiet_sharpness;
                    float adj = -0.85f * rel;
                    adj = std::clamp(adj, -2.0f, 3.0f);
                    adj *= sharp;
                    reduction += int(std::lround(adj)) * LMR_SCALE;
                }
            }
            reduction = std::clamp(reduction / LMR_SCALE, 0,
                                   std::max(0, new_depth - 1));
        }

        eval = -alphaBeta(board, new_depth - reduction, -alpha - 1, -alpha, 1,
                          thread, tm, stats, true, move, ss,
                          chess::Move(), true);

        if (reduction > 0) {
            bool policy_protected =
                rootPolicy.ok && rootPolicy.protected_quiet(move);
            int verify_margin = policy_protected ? 20 : 0;

            if (eval > alpha - verify_margin) {
                eval = -alphaBeta(board, new_depth, -alpha - 1, -alpha, 1,
                                  thread, tm, stats, true, move, ss,
                                  chess::Move(), false);
            }
        }

        if (eval > alpha && eval < beta) {
            eval = -alphaBeta(board, new_depth, -beta, -alpha, 1,
                              thread, tm, stats, true, move, ss,
                              chess::Move(), false);
        }
    }

    board.unmakeMove(move);
    thread.accumulatorStack.pop();

    if (eval > alpha)
        alpha = eval;

    return eval;
}

// Search this worker's root moves.
static RootSearchResult searchRootMoves(const RootSearchCtx& ctx,
                                         const std::vector<RootMoveEntry>& moves,
                                         int workerId, int numWorkers) {
    RootSearchResult res;
    res.score = -MATE_SCORE;
    res.move = ctx.prevBest;

    chess::Board& board = *ctx.board;
    ThreadInfo& thread = *ctx.thread;
    SearchStats& stats = *ctx.stats;
    const TimeManager* tm = ctx.tm;

    const int depth = ctx.depth;
    const int beta = ctx.beta;

    int alpha = ctx.alpha;
    int score = -MATE_SCORE;
    chess::Move depthBestMove = ctx.prevBest;

    for (size_t idx = static_cast<size_t>(workerId);
         idx < moves.size();
         idx += static_cast<size_t>(numWorkers)) {

        if (stats.stopped) {
            res.stopped = true;
            break;
        }

        if (depth > 1 && tm && tm->should_stop(stats.nodes)) {
            stats.stopped = true;
            res.stopped = true;
            break;
        }

        if (ctx.abortCounter &&
            ctx.abortCounter->load(std::memory_order_relaxed) != ctx.abortValue) {
            break;
        }

        const chess::Move move = moves[idx].move;
        const bool rootIsQuiet = moves[idx].is_quiet;
        const int moveIndex = static_cast<int>(idx);

        uint64_t nodes_before = stats.nodes;
        int eval = searchRootMove(ctx, moves[idx], moveIndex, alpha, beta);
        uint64_t nodes_after = stats.nodes;

        if (ctx.rootMoveNodes != nullptr) {
            ctx.rootMoveNodes[move.from().index()][move.to().index()] +=
                (nodes_after - nodes_before);
        }

        if (stats.stopped) {
            res.stopped = true;
            break;
        }

        if (eval > score) {
            score = eval;
            depthBestMove = moves[idx].move;
        }

        if (eval >= beta)
            break;
    }

    res.score = score;
    res.move = depthBestMove;
    return res;
}

// Parallel search.

// Helpers skip depths to vary their search trees.
constexpr int SkipSize[20]  = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
constexpr int SkipPhase[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

struct SmpWorker {
    ThreadInfo* thread = nullptr;
    chess::Board board;
    SearchStack ss[MAX_PLY + 10];
    SearchStats stats;

    // Last completed iteration.
    int completedDepth = 0;
    int completedScore = -MATE_SCORE;
    chess::Move completedMove;
    bool idle = true;
};

// Work passed to helpers.
struct SmpJob {
    chess::Board board;
    chess::Movelist legalMoves;
    const RootPolicy* policy = nullptr;
    int maxDepth = 0;
    TimeManager* tm = nullptr;
    std::atomic<uint64_t>* sharedNodes = nullptr;
};

class SmpPool {
public:
    ~SmpPool() { shutdown(); }

    // Reuse workers and history when the thread count is unchanged.
    void setThreadCount(int total) {
        const int helpers = std::max(0, total - 1);
        if (static_cast<int>(m_workers.size()) == helpers)
            return;

        shutdown();

        for (int i = 0; i < helpers; ++i) {
            auto w = std::make_unique<SmpWorker>();
            m_threadInfos.push_back(std::make_unique<ThreadInfo>());
            w->thread = m_threadInfos.back().get();
            m_workers.push_back(std::move(w));
        }

        for (size_t i = 0; i < m_workers.size(); ++i)
            m_threads.emplace_back([this, i]() { helperLoop(i); });
    }

    int helperCount() const { return static_cast<int>(m_workers.size()); }

    void clearHistories() {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (auto& w : m_workers)
            w->thread->history->clear();
    }

    void startSearch(const SmpJob& job) {
        {
            std::lock_guard<std::mutex> lock(m_mutex);

            // A helper may not finish any iteration on this job. Never let
            // result selection read results left over from an earlier search.
            for (auto& w : m_workers) {
                w->completedDepth = 0;
                w->completedScore = -MATE_SCORE;
                w->completedMove = chess::Move();
            }

            m_job = job;
            m_jobActive = true;
            ++m_generation;
        }
        m_cv.notify_all();
    }

    // Wake helpers so they can park.
    void stopSearch() {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_jobActive = false;
            ++m_generation;
        }
        m_cv.notify_all();

        std::unique_lock<std::mutex> lock(m_mutex);
        m_cvDone.wait(lock, [this] {
            for (auto& w : m_workers)
                if (!w->idle)
                    return false;
            return true;
        });
    }

    const std::vector<std::unique_ptr<SmpWorker>>& workers() const { return m_workers; }

private:
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_quit = true;
        }
        m_cv.notify_all();

        for (auto& t : m_threads)
            if (t.joinable())
                t.join();

        m_threads.clear();
        m_workers.clear();
        m_threadInfos.clear();
        m_quit = false;
    }

    void helperLoop(size_t index) {
        SmpWorker* w = m_workers[index].get();
        const int tid = static_cast<int>(index) + 1;
        int seen = 0;

        for (;;) {
            SmpJob job;

            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_cv.wait(lock, [&] {
                    return m_quit || (m_jobActive && m_generation > seen);
                });
                if (m_quit) break;

                seen = m_generation;
                job = m_job;
                w->idle = false;
            }

            runHelperSearch(*w, job, tid);

            {
                std::lock_guard<std::mutex> lock(m_mutex);
                w->idle = true;
            }
            m_cvDone.notify_all();
        }
    }

    static void runHelperSearch(SmpWorker& w, const SmpJob& job, int tid) {
        TimeManager& tm = *job.tm;
        const RootPolicy& policy = *job.policy;
        const chess::Movelist& moves = job.legalMoves;

        w.board = job.board;
        w.thread->accumulatorStack.resetAccumulators(w.board);

        for (int i = 0; i < MAX_PLY + 10; ++i) {
            w.ss[i].static_eval = -MATE_SCORE;
            w.ss[i].current_move = chess::Move();
            w.ss[i].excluded_move = chess::Move();
            w.ss[i].moved_piece = chess::Piece::NONE;
        }

        if (!w.board.inCheck()) {
            int root_raw_eval = scaleNNUE(g_nnue.evaluate(w.board, *w.thread), w.board);
            w.ss[0].static_eval = correctedEval(root_raw_eval, w.board.sideToMove(),
                                                getCorrectionKeys(w.board),
                                                *w.thread->history, 0, w.ss);
        }

        w.stats.reset();
        w.stats.sharedNodes = job.sharedNodes;
        w.stats.abortFlag = &tm.abort_search;

        chess::Move best_move =
            (policy.ok && policy.top_any != chess::Move()) ? policy.top_any : moves[0];
        int best_score = -MATE_SCORE;

        w.completedDepth = 0;
        w.completedScore = -MATE_SCORE;
        w.completedMove = chess::Move();

        for (int depth = 1; depth <= job.maxDepth; ++depth) {
            if (tm.abort_search.load(std::memory_order_relaxed))
                break;

            // Stagger helper depths.
            if (tid > 0 && depth > 1) {
                bool skip = false;

                if (g_smpSkipMode == 1)
                    skip = (depth % 3) == 0;
                else if (g_smpSkipMode == 2)
                    skip = (depth % 4) == 0;
                else {
                    const int i = (tid - 1) % 20;
                    skip = (((depth + SkipPhase[i]) / SkipSize[i]) % 2) != 0;
                }

                if (skip)
                    continue;
            }

            int delta = ASP_DELTA;
            int aspiration_alpha = -MATE_SCORE;
            int aspiration_beta  =  MATE_SCORE;
            if (depth >= 5 && std::abs(best_score) < MATE_SCORE - 100) {
                aspiration_alpha = std::max(-MATE_SCORE, best_score - delta);
                aspiration_beta  = std::min( MATE_SCORE, best_score + delta);
            }

            int score = -MATE_SCORE;
            chess::Move iter_best_move = best_move;
            chess::Move depth_best_move = best_move;
            bool aspiration_failed_low = false;
            bool aspiration_failed_high = false;
            bool stopped = false;

            while (true) {
                int alpha = aspiration_alpha;
                int beta  = aspiration_beta;
                score = -MATE_SCORE;
                depth_best_move = iter_best_move;

                std::vector<RootMoveEntry> root_moves;
                buildRootMoveOrder(w.board, moves, iter_best_move, policy,
                                   *w.thread->history, root_moves);

                RootSearchCtx ctx;
                ctx.board = &w.board;
                ctx.thread = w.thread;
                ctx.ss = w.ss;
                ctx.stats = &w.stats;
                ctx.tm = &tm;
                ctx.policy = &policy;
                ctx.depth = depth;
                ctx.alpha = alpha;
                ctx.beta = beta;
                ctx.rootInCheck = w.board.inCheck();
                ctx.rootLmrEnabled = depth >= POLICY_ROOT_LMR_MIN_DEPTH && moves.size() > 1;
                ctx.prevBest = iter_best_move;

                RootSearchResult res = searchRootMoves(ctx, root_moves, 0, 1);

                score = res.score;
                depth_best_move = res.move;
                stopped = res.stopped;

                if (stopped)
                    break;

                if (score <= aspiration_alpha && aspiration_alpha > -MATE_SCORE) {
                    aspiration_failed_low = true;
                    aspiration_failed_high = false;
                    delta = (delta > 250) ? MATE_SCORE : delta * 2;
                    aspiration_beta = (aspiration_alpha + aspiration_beta) / 2;
                    aspiration_alpha = (delta >= MATE_SCORE)
                                           ? -MATE_SCORE
                                           : std::max(-MATE_SCORE, score - delta);
                } else if (score >= aspiration_beta && aspiration_beta < MATE_SCORE) {
                    aspiration_failed_high = true;
                    aspiration_failed_low = false;
                    delta = (delta > 250) ? MATE_SCORE : delta * 2;
                    aspiration_beta = (delta >= MATE_SCORE)
                                          ? MATE_SCORE
                                          : std::min(MATE_SCORE, score + delta);
                    if (depth_best_move != chess::Move())
                        iter_best_move = depth_best_move;
                } else {
                    aspiration_failed_low = false;
                    aspiration_failed_high = false;
                    break;
                }
            }

            if (stopped)
                break;

            best_score = score;
            best_move = depth_best_move;

            w.completedDepth = depth;
            w.completedScore = best_score;
            w.completedMove = best_move;

            TTFlag root_flag = aspiration_failed_low ? TT_UPPER
                            : aspiration_failed_high ? TT_LOWER
                                                    : TT_EXACT;
            storeTT(getZobristHash(w.board), depth, best_score, best_move, root_flag, 0, true);
        }

        w.stats.flushNodes();
    }

    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::condition_variable m_cvDone;

    bool m_quit = false;
    bool m_jobActive = false;
    int m_generation = 0;
    SmpJob m_job;

    std::vector<std::unique_ptr<SmpWorker>> m_workers;
    std::vector<std::unique_ptr<ThreadInfo>> m_threadInfos;
    std::vector<std::thread> m_threads;
};

static SmpPool g_smpPool;

void smpSetThreads(int total) {
    g_smpPool.setThreadCount(total);
}

void smpClearHelpers() {
    g_smpPool.clearHistories();
}

void smpShutdown() {
    g_smpPool.setThreadCount(1);
}

chess::Move search(chess::Board& board, int max_depth, ThreadInfo& thread, TimeManager& tm,
                   int64_t node_limit, int* score_out, uint64_t* nodes_out) {
    chess::Movelist moves;
    chess::movegen::legalmoves(moves, board);

    if (moves.empty())
        return chess::Move();

    if (moves.size() == 1) {
        if (!g_silent)
            std::cout << "info string only move" << std::endl;
        if (score_out) *score_out = 0;
        if (nodes_out) *nodes_out = 0;
        return moves[0];
    }

    tm.abort_search.store(false, std::memory_order_relaxed);

    const int numThreads = std::max(1, g_threads);

    // Worker setup.
    SmpWorker mainWorker;
    mainWorker.thread = &thread;
    mainWorker.board = board;

    if (mainWorker.thread->history->shouldAge())
        mainWorker.thread->history->age();

    for (int i = 0; i < MAX_PLY + 10; ++i) {
        mainWorker.ss[i].static_eval = -MATE_SCORE;
        mainWorker.ss[i].current_move = chess::Move();
        mainWorker.ss[i].excluded_move = chess::Move();
        mainWorker.ss[i].moved_piece = chess::Piece::NONE;
    }

    mainWorker.stats.reset();

    RootPolicy rootPolicy;
    rootPolicy.ok = false;
    if (g_use_policy) {
        computeRootPolicy(board, rootPolicy);
    }

    chess::Move best_move =
        (rootPolicy.ok && rootPolicy.top_any != chess::Move()) ? rootPolicy.top_any : moves[0];
    int best_score = -MATE_SCORE;
    double last_depth_ms = 100.0;

    const bool root_in_check = board.inCheck();

    if (!root_in_check) {
        int root_raw_eval = scaleNNUE(g_nnue.evaluate(mainWorker.board, *mainWorker.thread), mainWorker.board);
        mainWorker.ss[0].static_eval = correctedEval(root_raw_eval, mainWorker.board.sideToMove(),
                                                     getCorrectionKeys(mainWorker.board),
                                                     *mainWorker.thread->history, 0, mainWorker.ss);
    }

    // Node count shared by all threads.
    std::atomic<uint64_t> sharedNodes{0};
    mainWorker.stats.sharedNodes = &sharedNodes;
    mainWorker.stats.abortFlag = &tm.abort_search;

    if (node_limit > 0)
        tm.set_node_limit(node_limit, &sharedNodes);

    advanceTTGeneration();

    // Helper threads.
    if (numThreads > 1) {
        g_smpPool.setThreadCount(numThreads);

        SmpJob job;
        job.board = board;
        job.legalMoves = moves;
        job.policy = &rootPolicy;
        job.maxDepth = max_depth;
        job.tm = &tm;
        job.sharedNodes = mainWorker.stats.sharedNodes;

        g_smpPool.startSearch(job);
    }

    // Best-move stability tracking.
    chess::Move prev_iter_best = chess::Move();
    int best_stable_iters = 0;
    int prev_iter_score = 0;
    bool has_prev_iter_score = false;
    tm.set_policy_time_scale(1.0);
    tm.set_search_tm_scale(1.0);

    bool aborted = false;
    int completed_depth = 0;

    for (int depth = 1; depth <= max_depth && !aborted; ++depth) {
        auto depth_start = std::chrono::high_resolution_clock::now();

        if (depth > 1 && !tm.should_continue_depth(depth, last_depth_ms))
            break;

        uint64_t root_move_nodes[64][64] = {};
        uint64_t iter_start_nodes = mainWorker.stats.nodes;

        chess::Move iter_best_move = best_move;
        chess::Move depth_best_move = best_move;
        int score = -MATE_SCORE;
        int delta = 14;

        const bool root_lmr_enabled =
            depth >= POLICY_ROOT_LMR_MIN_DEPTH && moves.size() > 1;

        bool aspiration_failed_low = false;
        bool aspiration_failed_high = false;

        // Aspiration window.
        int aspiration_alpha = -MATE_SCORE;
        int aspiration_beta  =  MATE_SCORE;
        if (depth >= 5 && std::abs(best_score) < MATE_SCORE - 100) {
            aspiration_alpha = std::max(-MATE_SCORE, best_score - delta);
            aspiration_beta  = std::min( MATE_SCORE, best_score + delta);
        }

        while (true) {
            int alpha = aspiration_alpha;
            int beta  = aspiration_beta;
            score = -MATE_SCORE;
            depth_best_move = iter_best_move;

            std::vector<RootMoveEntry> root_moves;
            buildRootMoveOrder(board, moves, iter_best_move, rootPolicy,
                               *mainWorker.thread->history, root_moves);

            RootSearchCtx ctx;
            ctx.board = &mainWorker.board;
            ctx.thread = mainWorker.thread;
            ctx.ss = mainWorker.ss;
            ctx.stats = &mainWorker.stats;
            ctx.tm = &tm;
            ctx.policy = &rootPolicy;
            ctx.depth = depth;
            ctx.alpha = alpha;
            ctx.beta = beta;
            ctx.rootInCheck = root_in_check;
            ctx.rootLmrEnabled = root_lmr_enabled;
            ctx.prevBest = iter_best_move;
            ctx.rootMoveNodes = root_move_nodes;

            RootSearchResult res = searchRootMoves(ctx, root_moves, 0, 1);

            score = res.score;
            depth_best_move = res.move;
            aborted = res.stopped;

            if (aborted)
                break;

            if (score <= aspiration_alpha && aspiration_alpha > -MATE_SCORE) {
                aspiration_failed_low = true;
                aspiration_failed_high = false;
                aspiration_beta = (aspiration_alpha + aspiration_beta) / 2;
                aspiration_alpha = (delta > 350) ? -MATE_SCORE : std::max(-MATE_SCORE, score - delta);
            } else if (score >= aspiration_beta && aspiration_beta < MATE_SCORE) {
                aspiration_failed_high = true;
                aspiration_failed_low = false;
                aspiration_beta = (delta > 350) ? MATE_SCORE : std::min(MATE_SCORE, score + delta);
                if (depth_best_move != chess::Move())
                    iter_best_move = depth_best_move;
            } else {
                aspiration_failed_low = false;
                aspiration_failed_high = false;
                break;
            }

            delta += delta / 2;

            if (depth > 1 && tm.should_stop(mainWorker.stats.nodes)) {
                aborted = true;
                break;
            }
        }

        if (aborted)
            break;

        best_score = score;
        best_move = depth_best_move;
        completed_depth = depth;

        uint64_t iter_nodes = mainWorker.stats.nodes - iter_start_nodes;

        // Count consecutive iterations that kept the same best move.
        if (best_move != chess::Move() && best_move == prev_iter_best)
            ++best_stable_iters;
        else
            best_stable_iters = 0;
        prev_iter_best = best_move;

        {
            TTFlag root_flag;
            if (aspiration_failed_low)
                root_flag = TT_UPPER;
            else if (aspiration_failed_high)
                root_flag = TT_LOWER;
            else
                root_flag = TT_EXACT;
            storeTT(getZobristHash(board), depth, best_score, best_move, root_flag, 0, true);
        }

        auto depth_end = std::chrono::high_resolution_clock::now();
        last_depth_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            depth_end - depth_start).count();

        mainWorker.stats.flushNodes();
        // Total nodes searched by all threads.
        uint64_t total_nodes = sharedNodes.load(std::memory_order_relaxed);

        int64_t elapsed = tm.elapsed_ms();
        int64_t elapsed_for_nps = std::max<int64_t>(1, elapsed);
        uint64_t nps = (total_nodes * 1000) / elapsed_for_nps;

        if (!g_silent) {
            std::string score_str;
            if (std::abs(best_score) >= MATE_SCORE - 100) {
                const int plies = MATE_SCORE - std::abs(best_score);
                const int mate_in = (plies + 1) / 2;
                score_str = "mate ";
                if (best_score < 0) score_str += "-";
                score_str += std::to_string(mate_in);
            } else {
                score_str = "cp " + std::to_string(best_score);
            }

            std::string pv_str;
            for (const auto& pm : extractPV(board, depth)) {
                pv_str += chess::uci::moveToUci(pm);
                pv_str += " ";
            }

            std::cout << "info"
                      << " depth " << depth
                      << " score " << score_str
                      << " nodes " << total_nodes
                      << " nps "   << nps
                      << " time "  << elapsed
                      << " pv "    << pv_str
                      << std::endl;
        }

        tm.update_stability(best_move);

        if (depth >= 6 && best_move != chess::Move() && iter_nodes > 0) {
            double best_frac = static_cast<double>(
                root_move_nodes[best_move.from().index()][best_move.to().index()])
                / static_cast<double>(iter_nodes);
            double node_scale = std::clamp((1.5 - best_frac) * 1.35, 0.55, 1.50);

            double score_scale = 1.0;
            if (has_prev_iter_score &&
                std::abs(prev_iter_score) < MATE_SCORE - 100 &&
                std::abs(best_score) < MATE_SCORE - 100) {
                int score_drop = prev_iter_score - best_score;
                if (score_drop > 20) {
                    score_scale = std::clamp(1.0 + score_drop / 120.0, 1.0, 1.50);
                }
            }

            tm.set_search_tm_scale(node_scale * score_scale);
        }

        prev_iter_score = best_score;
        has_prev_iter_score = true;

        if (g_use_policy && rootPolicy.ok && depth >= POLICY_TM_MIN_DEPTH) {
            const bool agree = (best_move == rootPolicy.top_any);
            const bool conf  = rootPolicy.top_prob_any >= POLICY_TM_AGREE_CONF;
            const bool unc   = rootPolicy.top_prob_any <= POLICY_TM_UNCERTAIN;
            const bool sharp = rootPolicy.norm_entropy_any <= POLICY_TM_ENTROPY_GATE;
            const bool stable = best_stable_iters >= 2;

            double scale = 1.0;
            if (agree && conf && sharp && stable)
                scale = POLICY_TM_AGREE_S;
            else if (unc)
                scale = POLICY_TM_UNCERTAIN_S;
            else if (!agree)
                scale = POLICY_TM_DISAGREE;

            tm.set_policy_time_scale(scale);
        }

        if (std::abs(best_score) >= MATE_SCORE - 100)
            break;

        if (tm.should_stop(mainWorker.stats.nodes))
            break;
    }

    // Stop and release helper threads.
    tm.abort_search.store(true, std::memory_order_relaxed);

    uint64_t total_nodes = 0;

    if (numThreads > 1) {
        g_smpPool.stopSearch();

        struct ThreadResult {
            int depth;
            int score;
            chess::Move move;
        };

        std::vector<ThreadResult> results;
        results.push_back({completed_depth, best_score, best_move});

        for (const auto& w : g_smpPool.workers())
            results.push_back({w->completedDepth, w->completedScore, w->completedMove});

        int bestDepth = completed_depth;
        int bestScore = best_score;
        chess::Move bestMove = best_move;
        int bestThread = 0;

        if (g_smpBestThread == 2) {
            bool foundMate = false;
            for (size_t i = 0; i < results.size(); ++i) {
                const auto& r = results[i];
                if (r.move != chess::Move() && r.depth > 0 && r.score >= MATE_SCORE - 100) {
                    if (!foundMate || r.score > bestScore ||
                        (r.score == bestScore && r.depth > bestDepth)) {
                        foundMate = true;
                        bestDepth = r.depth;
                        bestScore = r.score;
                        bestMove = r.move;
                        bestThread = static_cast<int>(i);
                    }
                }
            }

            if (!foundMate) {
                // Weighted vote.
                int minScore = MATE_SCORE;
                for (const auto& r : results)
                    if (r.move != chess::Move() && r.depth > 0)
                        minScore = std::min(minScore, r.score);

                struct Vote {
                    chess::Move move;
                    int weight;
                };
                std::vector<Vote> votes;

                for (const auto& r : results) {
                    if (r.move == chess::Move() || r.depth <= 0)
                        continue;

                    const int weight = (r.score - minScore + 14) * r.depth;
                    bool found = false;

                    for (auto& v : votes) {
                        if (v.move == r.move) {
                            v.weight += weight;
                            found = true;
                            break;
                        }
                    }

                    if (!found)
                        votes.push_back({r.move, weight});
                }

                int bestWeight = 0;
                for (size_t i = 0; i < votes.size(); ++i) {
                    if (votes[i].weight > bestWeight) {
                        bestWeight = votes[i].weight;
                        bestMove = votes[i].move;
                        bestThread = 1;
                    }
                }

                if (bestMove != chess::Move()) {
                    for (const auto& r : results)
                        if (r.move == bestMove) {
                            bestDepth = r.depth;
                            bestScore = r.score;
                            break;
                        }
                }
            }
        } else {
            for (size_t i = 1; i < results.size(); ++i) {
                const ThreadResult& r = results[i];
                const bool better = (g_smpBestThread == 1)
                    ? (r.depth > bestDepth)
                    : (r.depth > bestDepth ||
                       (r.depth == bestDepth && r.score > bestScore));

                if (better) {
                    bestDepth = r.depth;
                    bestScore = r.score;
                    bestMove = r.move;
                    bestThread = static_cast<int>(i);
                }
            }
        }

        if (bestThread != 0 && bestMove != chess::Move()) {
            if (!g_silent)
                std::cout << "info string best move from thread " << bestThread
                          << " depth " << bestDepth << " score " << bestScore << std::endl;

            best_move = bestMove;
            best_score = bestScore;

            storeTT(getZobristHash(board), bestDepth, best_score, best_move,
                    TT_EXACT, 0, true);
        }
    }

    mainWorker.stats.flushNodes();
    total_nodes = sharedNodes.load(std::memory_order_relaxed);

    if (score_out) *score_out = best_score;
    if (nodes_out) *nodes_out = total_nodes;
    return best_move;
}