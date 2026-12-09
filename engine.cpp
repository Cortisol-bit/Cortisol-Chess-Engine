#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// 1. CONSTANTS & ZOBRIST HASHING
// ============================================================================
enum Piece {
    EMPTY = 0,
    WP = 1, WN = 2, WB = 3, WR = 4, WQ = 5, WK = 6,
    BP = 7, BN = 8, BB = 9, BR = 10, BQ = 11, BK = 12
};

constexpr int INF = 30000;
constexpr int MATE = 29000;
constexpr int NNUE_HIDDEN = 256;
constexpr int NNUE_BUCKETS = 8;
constexpr int NNUE_QA = 255;
constexpr int NNUE_QB = 64;
constexpr int NNUE_SCALE = 400;
constexpr int MAX_ACC_PLY = 127;
constexpr uint32_t NNUE_MAGIC = 0x4E4E5545; // "EUNN"
constexpr uint32_t NNUE_VERSION = 2;

uint64_t zobristPiece[13][64];
uint64_t zobristCastle[16];
uint64_t zobristEp[65];
uint64_t zobristSide;

void initZobrist() {
    std::mt19937_64 rng(0x123456789ABCDEF0ULL);
    for (int p = 0; p < 13; ++p)
        for (int s = 0; s < 64; ++s)
            zobristPiece[p][s] = rng();
    for (int c = 0; c < 16; ++c) zobristCastle[c] = rng();
    for (int e = 0; e < 65; ++e) zobristEp[e] = rng();
    zobristSide = rng();
}

inline int pieceColor(int p) {
    if (p >= WP && p <= WK) return 0;
    if (p >= BP && p <= BK) return 1;
    return -1;
}

inline int pieceType(int p) {
    if (p == EMPTY) return -1;
    return (p - 1) % 6; // 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
}

// ============================================================================
// 2. NNUE EVALUATOR: (768 -> 256)x2 -> 8 Phase Buckets SCReLU
// ============================================================================
struct alignas(32) Accumulator {
    int16_t v[2][NNUE_HIDDEN];
};

struct NNUE {
    bool loaded = false;
    std::vector<int16_t> ft_w;  // [768 * 256]
    std::vector<int16_t> ft_b;  // [256]
    std::vector<int16_t> out_w; // [8 * 512]
    std::vector<int32_t> out_b; // [8]

    bool load(const std::string& path) {
        loaded = false;
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;

        uint32_t magic = 0, version = 0, hidden = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&hidden), 4);

        if (magic != NNUE_MAGIC || version != NNUE_VERSION || hidden != NNUE_HIDDEN) {
            std::cerr << "info string [NNUE] Header mismatch in " << path
                      << " (expected v" << NNUE_VERSION << " hidden=" << NNUE_HIDDEN << ")\n";
            return false;
        }

        ft_w.resize(768 * NNUE_HIDDEN);
        ft_b.resize(NNUE_HIDDEN);
        out_w.resize(NNUE_BUCKETS * 2 * NNUE_HIDDEN);
        out_b.resize(NNUE_BUCKETS);

        f.read(reinterpret_cast<char*>(ft_w.data()), ft_w.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(ft_b.data()), ft_b.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(out_w.data()), out_w.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(out_b.data()), out_b.size() * sizeof(int32_t));

        if (!f) {
            std::cerr << "info string [NNUE] Truncated file " << path << "\n";
            return false;
        }
        loaded = true;
        return true;
    }

    inline void addPiece(Accumulator& acc, int p, int sq) const {
        int col = pieceColor(p);
        int pt = pieceType(p);
        int w_feat = (col == 0 ? pt : pt + 6) * 64 + sq;
        int b_feat = (col == 1 ? pt : pt + 6) * 64 + (sq ^ 56);
        const int16_t* w_row = &ft_w[w_feat * NNUE_HIDDEN];
        const int16_t* b_row = &ft_w[b_feat * NNUE_HIDDEN];
        for (int i = 0; i < NNUE_HIDDEN; ++i) {
            acc.v[0][i] += w_row[i];
            acc.v[1][i] += b_row[i];
        }
    }

    inline void subPiece(Accumulator& acc, int p, int sq) const {
        int col = pieceColor(p);
        int pt = pieceType(p);
        int w_feat = (col == 0 ? pt : pt + 6) * 64 + sq;
        int b_feat = (col == 1 ? pt : pt + 6) * 64 + (sq ^ 56);
        const int16_t* w_row = &ft_w[w_feat * NNUE_HIDDEN];
        const int16_t* b_row = &ft_w[b_feat * NNUE_HIDDEN];
        for (int i = 0; i < NNUE_HIDDEN; ++i) {
            acc.v[0][i] -= w_row[i];
            acc.v[1][i] -= b_row[i];
        }
    }

    void refresh(Accumulator& acc, const int board[64]) const {
        for (int i = 0; i < NNUE_HIDDEN; ++i) {
            acc.v[0][i] = ft_b[i];
            acc.v[1][i] = ft_b[i];
        }
        for (int sq = 0; sq < 64; ++sq) {
            if (board[sq] != EMPTY) addPiece(acc, board[sq], sq);
        }
    }

    int evaluateAcc(const Accumulator& acc, int side, int pieceCount) const {
        int bucket = std::clamp((pieceCount - 1) / 4, 0, NNUE_BUCKETS - 1);
        const int16_t* w_out = &out_w[bucket * (2 * NNUE_HIDDEN)];
        int32_t b_out = out_b[bucket];

        int stm = side;
        int nstm = side ^ 1;
        int64_t sum = 0;

        for (int i = 0; i < NNUE_HIDDEN; ++i) {
            int32_t v = std::clamp<int32_t>(acc.v[stm][i], 0, NNUE_QA);
            sum += int64_t(v * v) * int64_t(w_out[i]);
        }
        for (int i = 0; i < NNUE_HIDDEN; ++i) {
            int32_t v = std::clamp<int32_t>(acc.v[nstm][i], 0, NNUE_QA);
            sum += int64_t(v * v) * int64_t(w_out[NNUE_HIDDEN + i]);
        }

        sum += int64_t(b_out) * int64_t(NNUE_QA);
        int64_t denom = int64_t(NNUE_QA) * int64_t(NNUE_QA) * int64_t(NNUE_QB);
        return static_cast<int>((sum * NNUE_SCALE) / denom);
    }

    int evaluateScratch(const int board[64], int side) const {
        Accumulator acc;
        refresh(acc, board);
        int pc = 0;
        for (int sq = 0; sq < 64; ++sq) if (board[sq] != EMPTY) pc++;
        return evaluateAcc(acc, side, pc);
    }
};

NNUE g_nnue;

// ============================================================================
// 3. CLASSICAL TEACHER EVALUATION (BCRB_v2.1 / Generation 0)
// ============================================================================
constexpr int MG_VAL[6] = {82, 337, 365, 477, 1025, 0};
constexpr int EG_VAL[6] = {94, 281, 297, 512, 936, 0};
constexpr int PHASE_WEIGHT[6] = {0, 1, 1, 2, 4, 0};

constexpr int PST_PAWN[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
      5,  10,  10, -20, -20,  10,  10,   5,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,   5,  10,  25,  25,  10,   5,   5,
     10,  10,  20,  30,  30,  20,  10,  10,
     50,  50,  50,  50,  50,  50,  50,  50,
      0,   0,   0,   0,   0,   0,   0,   0
};

constexpr int PST_KNIGHT[64] = {
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50
};

constexpr int PST_BISHOP[64] = {
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -20, -10, -10, -10, -10, -10, -10, -20
};

constexpr int PST_ROOK[64] = {
      0,   0,   0,   5,   5,   0,   0,   0,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
      5,  10,  10,  10,  10,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0
};

constexpr int PST_QUEEN[64] = {
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -10,   5,   5,   5,   5,   5,   0, -10,
      0,   0,   5,   5,   5,   5,   0,  -5,
     -5,   0,   5,   5,   5,   5,   0,  -5,
    -10,   0,   5,   5,   5,   5,   0, -10,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20
};

constexpr int PST_KING_MG[64] = {
     20,  30,  10,   0,   0,  10,  30,  20,
     20,  20,   0,   0,   0,   0,  20,  20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30
};

int evaluateClassical(const int board[64], int side) {
    int mg[2] = {0, 0}, eg[2] = {0, 0}, phase = 0;
    for (int sq = 0; sq < 64; ++sq) {
        int p = board[sq];
        if (p == EMPTY) continue;
        int col = pieceColor(p);
        int pt = pieceType(p);
        int psq = (col == 0) ? sq : (sq ^ 56);

        int pst = 0;
        if (pt == 0) pst = PST_PAWN[psq];
        else if (pt == 1) pst = PST_KNIGHT[psq];
        else if (pt == 2) pst = PST_BISHOP[psq];
        else if (pt == 3) pst = PST_ROOK[psq];
        else if (pt == 4) pst = PST_QUEEN[psq];
        else if (pt == 5) pst = PST_KING_MG[psq];

        mg[col] += MG_VAL[pt] + pst;
        eg[col] += EG_VAL[pt] + (pt == 5 ? 0 : pst / 2);
        phase += PHASE_WEIGHT[pt];
    }
    phase = std::min(phase, 24);
    int mgDiff = mg[side] - mg[side ^ 1];
    int egDiff = eg[side] - eg[side ^ 1];
    return (mgDiff * phase + egDiff * (24 - phase)) / 24 + 12;
}

// ============================================================================
// 4. BOARD REPRESENTATION & LEGAL MOVE GENERATOR
// ============================================================================
struct Move {
    uint8_t from = 0;
    uint8_t to = 0;
    uint8_t promo = 0; // 0=none, 1=N, 2=B, 3=R, 4=Q
    uint8_t flags = 0; // 1=ep, 2=castle
    int score = 0;

    bool operator==(const Move& o) const {
        return from == o.from && to == o.to && promo == o.promo;
    }
};

struct Undo {
    int captured = EMPTY;
    int castle = 0;
    int ep = -1;
    int halfmove = 0;
    int pieceCount = 0;
    uint64_t hash = 0;
    bool accUpdated = false;
};

struct Board {
    int sq[64]{};
    int side = 0;
    int castle = 0;
    int ep = -1;
    int halfmove = 0;
    int pieceCount = 0;
    uint64_t hash = 0;
    std::vector<uint64_t> history;

    Accumulator accStack[MAX_ACC_PLY + 1];
    int accPly = 0;

    void refreshAccumulator() {
        accPly = 0;
        if (g_nnue.loaded) {
            g_nnue.refresh(accStack[0], sq);
        }
    }

    void setStartPos() {
        setFEN("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    void setFEN(const std::string& fen) {
        std::memset(sq, 0, sizeof(sq));
        castle = 0;
        ep = -1;
        halfmove = 0;
        pieceCount = 0;
        history.clear();

        std::istringstream ss(fen);
        std::string placement, turn, castling, epStr;
        ss >> placement >> turn >> castling >> epStr >> halfmove;

        int r = 7, f = 0;
        for (char c : placement) {
            if (c == '/') { r--; f = 0; }
            else if (c >= '1' && c <= '8') { f += c - '0'; }
            else {
                int p = EMPTY;
                switch (c) {
                    case 'P': p = WP; break; case 'N': p = WN; break; case 'B': p = WB; break;
                    case 'R': p = WR; break; case 'Q': p = WQ; break; case 'K': p = WK; break;
                    case 'p': p = BP; break; case 'n': p = BN; break; case 'b': p = BB; break;
                    case 'r': p = BR; break; case 'q': p = BQ; break; case 'k': p = BK; break;
                }
                sq[r * 8 + f] = p;
                if (p != EMPTY) pieceCount++;
                f++;
            }
        }
        side = (turn == "b") ? 1 : 0;
        for (char c : castling) {
            if (c == 'K') castle |= 1;
            else if (c == 'Q') castle |= 2;
            else if (c == 'k') castle |= 4;
            else if (c == 'q') castle |= 8;
        }
        if (epStr != "-" && epStr.size() >= 2) {
            ep = (epStr[1] - '1') * 8 + (epStr[0] - 'a');
        }
        computeHash();
        refreshAccumulator();
    }

    std::string getFEN() const {
        std::string out;
        const char* chars = " PNBRQKpnbrqk";
        for (int r = 7; r >= 0; --r) {
            int empty = 0;
            for (int f = 0; f < 8; ++f) {
                int p = sq[r * 8 + f];
                if (p == EMPTY) empty++;
                else {
                    if (empty > 0) { out += std::to_string(empty); empty = 0; }
                    out += chars[p];
                }
            }
            if (empty > 0) out += std::to_string(empty);
            if (r > 0) out += '/';
        }
        out += (side == 0) ? " w " : " b ";
        std::string cStr;
        if (castle & 1) cStr += 'K';
        if (castle & 2) cStr += 'Q';
        if (castle & 4) cStr += 'k';
        if (castle & 8) cStr += 'q';
        out += cStr.empty() ? "-" : cStr;
        out += " ";
        if (ep == -1) out += "-";
        else {
            out += char('a' + (ep % 8));
            out += char('1' + (ep / 8));
        }
        out += " " + std::to_string(halfmove) + " 1";
        return out;
    }

    void computeHash() {
        hash = 0;
        for (int s = 0; s < 64; ++s)
            if (sq[s] != EMPTY) hash ^= zobristPiece[sq[s]][s];
        hash ^= zobristCastle[castle];
        hash ^= zobristEp[ep + 1];
        if (side == 1) hash ^= zobristSide;
    }

    bool isSquareAttacked(int target, int bySide) const {
        int tr = target / 8, tf = target % 8;

        if (bySide == 0) {
            if (tr > 0 && tf > 0 && sq[(tr - 1) * 8 + (tf - 1)] == WP) return true;
            if (tr > 0 && tf < 7 && sq[(tr - 1) * 8 + (tf + 1)] == WP) return true;
        } else {
            if (tr < 7 && tf > 0 && sq[(tr + 1) * 8 + (tf - 1)] == BP) return true;
            if (tr < 7 && tf < 7 && sq[(tr + 1) * 8 + (tf + 1)] == BP) return true;
        }

        constexpr int ndr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
        constexpr int ndf[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
        int enemyN = (bySide == 0) ? WN : BN;
        for (int i = 0; i < 8; ++i) {
            int r = tr + ndr[i], f = tf + ndf[i];
            if (r >= 0 && r < 8 && f >= 0 && f < 8 && sq[r * 8 + f] == enemyN) return true;
        }

        int enemyK = (bySide == 0) ? WK : BK;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int df = -1; df <= 1; ++df) {
                if (dr == 0 && df == 0) continue;
                int r = tr + dr, f = tf + df;
                if (r >= 0 && r < 8 && f >= 0 && f < 8 && sq[r * 8 + f] == enemyK) return true;
            }
        }

        int enemyR = (bySide == 0) ? WR : BR;
        int enemyQ = (bySide == 0) ? WQ : BQ;
        constexpr int odr[4] = {-1, 1, 0, 0};
        constexpr int odf[4] = {0, 0, -1, 1};
        for (int d = 0; d < 4; ++d) {
            int r = tr + odr[d], f = tf + odf[d];
            while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                int p = sq[r * 8 + f];
                if (p != EMPTY) {
                    if (p == enemyR || p == enemyQ) return true;
                    break;
                }
                r += odr[d]; f += odf[d];
            }
        }

        int enemyB = (bySide == 0) ? WB : BB;
        constexpr int ddr[4] = {-1, -1, 1, 1};
        constexpr int ddf[4] = {-1, 1, -1, 1};
        for (int d = 0; d < 4; ++d) {
            int r = tr + ddr[d], f = tf + ddf[d];
            while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                int p = sq[r * 8 + f];
                if (p != EMPTY) {
                    if (p == enemyB || p == enemyQ) return true;
                    break;
                }
                r += ddr[d]; f += ddf[d];
            }
        }
        return false;
    }

    bool inCheck(int s) const {
        int king = (s == 0) ? WK : BK;
        for (int i = 0; i < 64; ++i)
            if (sq[i] == king) return isSquareAttacked(i, s ^ 1);
        return true;
    }

    bool makeMove(const Move& m, Undo& u) {
        u.captured = sq[m.to];
        u.castle = castle;
        u.ep = ep;
        u.halfmove = halfmove;
        u.pieceCount = pieceCount;
        u.hash = hash;
        u.accUpdated = false;

        int p = sq[m.from];
        int pt = pieceType(p);
        history.push_back(hash);

        bool canIncAcc = g_nnue.loaded && (accPly < MAX_ACC_PLY);
        if (canIncAcc) {
            std::memcpy(&accStack[accPly + 1], &accStack[accPly], sizeof(Accumulator));
            accPly++;
            u.accUpdated = true;
        }
        Accumulator& curAcc = accStack[accPly];

        hash ^= zobristCastle[castle];
        hash ^= zobristEp[ep + 1];
        hash ^= zobristPiece[p][m.from];
        if (u.accUpdated) g_nnue.subPiece(curAcc, p, m.from);

        if (u.captured != EMPTY) {
            hash ^= zobristPiece[u.captured][m.to];
            if (u.accUpdated) g_nnue.subPiece(curAcc, u.captured, m.to);
            pieceCount--;
        }

        if (pt == 0 || u.captured != EMPTY) halfmove = 0;
        else halfmove++;

        if (m.flags == 1) {
            int capSq = (side == 0) ? (m.to - 8) : (m.to + 8);
            int capPawn = sq[capSq];
            hash ^= zobristPiece[capPawn][capSq];
            if (u.accUpdated) g_nnue.subPiece(curAcc, capPawn, capSq);
            sq[capSq] = EMPTY;
            pieceCount--;
        }

        sq[m.from] = EMPTY;
        int placed = p;
        if (m.promo > 0) {
            placed = (side == 0) ? (WP + m.promo) : (BP + m.promo);
        }
        sq[m.to] = placed;
        hash ^= zobristPiece[placed][m.to];
        if (u.accUpdated) g_nnue.addPiece(curAcc, placed, m.to);

        if (m.flags == 2) {
            if (m.to == 6) {
                hash ^= zobristPiece[WR][7] ^ zobristPiece[WR][5];
                if (u.accUpdated) { g_nnue.subPiece(curAcc, WR, 7); g_nnue.addPiece(curAcc, WR, 5); }
                sq[7] = EMPTY; sq[5] = WR;
            } else if (m.to == 2) {
                hash ^= zobristPiece[WR][0] ^ zobristPiece[WR][3];
                if (u.accUpdated) { g_nnue.subPiece(curAcc, WR, 0); g_nnue.addPiece(curAcc, WR, 3); }
                sq[0] = EMPTY; sq[3] = WR;
            } else if (m.to == 62) {
                hash ^= zobristPiece[BR][63] ^ zobristPiece[BR][61];
                if (u.accUpdated) { g_nnue.subPiece(curAcc, BR, 63); g_nnue.addPiece(curAcc, BR, 61); }
                sq[63] = EMPTY; sq[61] = BR;
            } else if (m.to == 58) {
                hash ^= zobristPiece[BR][56] ^ zobristPiece[BR][59];
                if (u.accUpdated) { g_nnue.subPiece(curAcc, BR, 56); g_nnue.addPiece(curAcc, BR, 59); }
                sq[56] = EMPTY; sq[59] = BR;
            }
        }

        if (m.from == 4 || m.to == 4) castle &= ~3;
        if (m.from == 0 || m.to == 0) castle &= ~2;
        if (m.from == 7 || m.to == 7) castle &= ~1;
        if (m.from == 60 || m.to == 60) castle &= ~12;
        if (m.from == 56 || m.to == 56) castle &= ~8;
        if (m.from == 63 || m.to == 63) castle &= ~4;

        ep = -1;
        if (pt == 0 && std::abs(int(m.to) - int(m.from)) == 16) {
            ep = (m.from + m.to) / 2;
        }

        hash ^= zobristCastle[castle];
        hash ^= zobristEp[ep + 1];
        hash ^= zobristSide;

        int us = side;
        side ^= 1;

        if (inCheck(us)) {
            unmakeMove(m, u);
            return false;
        }
        return true;
    }

    void unmakeMove(const Move& m, const Undo& u) {
        side ^= 1;
        castle = u.castle;
        ep = u.ep;
        halfmove = u.halfmove;
        pieceCount = u.pieceCount;
        hash = u.hash;
        history.pop_back();
        if (u.accUpdated && accPly > 0) accPly--;

        int p = sq[m.to];
        if (m.promo > 0) p = (side == 0) ? WP : BP;
        sq[m.from] = p;
        sq[m.to] = u.captured;

        if (m.flags == 1) {
            int capSq = (side == 0) ? (m.to - 8) : (m.to + 8);
            sq[capSq] = (side == 0) ? BP : WP;
        } else if (m.flags == 2) {
            if (m.to == 6) { sq[7] = WR; sq[5] = EMPTY; }
            else if (m.to == 2) { sq[0] = WR; sq[3] = EMPTY; }
            else if (m.to == 62) { sq[63] = BR; sq[61] = EMPTY; }
            else if (m.to == 58) { sq[56] = BR; sq[59] = EMPTY; }
        }
    }

    void generatePseudoMoves(std::vector<Move>& moves, bool capturesOnly = false) const {
        moves.clear();
        int dir = (side == 0) ? 1 : -1;
        int startRank = (side == 0) ? 1 : 6;
        int promoRank = (side == 0) ? 6 : 1;

        for (int s = 0; s < 64; ++s) {
            int p = sq[s];
            if (p == EMPTY || pieceColor(p) != side) continue;
            int pt = pieceType(p);
            int r = s / 8, f = s % 8;

            if (pt == 0) {
                int to = s + dir * 8;
                if (to >= 0 && to < 64 && sq[to] == EMPTY) {
                    if (r == promoRank) {
                        for (uint8_t pr = 4; pr >= 1; --pr) moves.push_back({uint8_t(s), uint8_t(to), pr, 0, 0});
                    } else if (!capturesOnly) {
                        moves.push_back({uint8_t(s), uint8_t(to), 0, 0, 0});
                        int to2 = s + dir * 16;
                        if (r == startRank && sq[to2] == EMPTY) {
                            moves.push_back({uint8_t(s), uint8_t(to2), 0, 0, 0});
                        }
                    }
                }
                for (int df : {-1, 1}) {
                    int nf = f + df, nr = r + dir;
                    if (nf < 0 || nf >= 8 || nr < 0 || nr >= 8) continue;
                    int cto = nr * 8 + nf;
                    if (sq[cto] != EMPTY && pieceColor(sq[cto]) == (side ^ 1)) {
                        if (r == promoRank) {
                            for (uint8_t pr = 4; pr >= 1; --pr) moves.push_back({uint8_t(s), uint8_t(cto), pr, 0, 0});
                        } else {
                            moves.push_back({uint8_t(s), uint8_t(cto), 0, 0, 0});
                        }
                    } else if (cto == ep) {
                        moves.push_back({uint8_t(s), uint8_t(cto), 0, 1, 0});
                    }
                }
            } else if (pt == 1) {
                constexpr int ndr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
                constexpr int ndf[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
                for (int i = 0; i < 8; ++i) {
                    int nr = r + ndr[i], nf = f + ndf[i];
                    if (nr < 0 || nr >= 8 || nf < 0 || nf >= 8) continue;
                    int to = nr * 8 + nf;
                    if (sq[to] == EMPTY) {
                        if (!capturesOnly) moves.push_back({uint8_t(s), uint8_t(to), 0, 0, 0});
                    } else if (pieceColor(sq[to]) != side) {
                        moves.push_back({uint8_t(s), uint8_t(to), 0, 0, 0});
                    }
                }
            } else if (pt == 5) {
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int df = -1; df <= 1; ++df) {
                        if (dr == 0 && df == 0) continue;
                        int nr = r + dr, nf = f + df;
                        if (nr < 0 || nr >= 8 || nf < 0 || nf >= 8) continue;
                        int to = nr * 8 + nf;
                        if (sq[to] == EMPTY) {
                            if (!capturesOnly) moves.push_back({uint8_t(s), uint8_t(to), 0, 0, 0});
                        } else if (pieceColor(sq[to]) != side) {
                            moves.push_back({uint8_t(s), uint8_t(to), 0, 0, 0});
                        }
                    }
                }
                if (!capturesOnly) {
                    if (side == 0 && s == 4) {
                        if ((castle & 1) && sq[5] == EMPTY && sq[6] == EMPTY && sq[7] == WR &&
                            !isSquareAttacked(4, 1) && !isSquareAttacked(5, 1) && !isSquareAttacked(6, 1))
                            moves.push_back({4, 6, 0, 2, 0});
                        if ((castle & 2) && sq[3] == EMPTY && sq[2] == EMPTY && sq[1] == EMPTY && sq[0] == WR &&
                            !isSquareAttacked(4, 1) && !isSquareAttacked(3, 1) && !isSquareAttacked(2, 1))
                            moves.push_back({4, 2, 0, 2, 0});
                    } else if (side == 1 && s == 60) {
                        if ((castle & 4) && sq[61] == EMPTY && sq[62] == EMPTY && sq[63] == BR &&
                            !isSquareAttacked(60, 0) && !isSquareAttacked(61, 0) && !isSquareAttacked(62, 0))
                            moves.push_back({60, 62, 0, 2, 0});
                        if ((castle & 8) && sq[59] == EMPTY && sq[58] == EMPTY && sq[57] == EMPTY && sq[56] == BR &&
                            !isSquareAttacked(60, 0) && !isSquareAttacked(59, 0) && !isSquareAttacked(58, 0))
                            moves.push_back({60, 58, 0, 2, 0});
                    }
                }
            } else {
                constexpr int dirs[8][2] = {{-1,0},{1,0},{0,-1},{0,1},{-1,-1},{-1,1},{1,-1},{1,1}};
                int startD = (pt == 2) ? 4 : 0;
                int endD = (pt == 3) ? 4 : 8;
                for (int d = startD; d < endD; ++d) {
                    int nr = r + dirs[d][0], nf = f + dirs[d][1];
                    while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
                        int to = nr * 8 + nf;
                        if (sq[to] == EMPTY) {
                            if (!capturesOnly) moves.push_back({uint8_t(s), uint8_t(to), 0, 0, 0});
                        } else {
                            if (pieceColor(sq[to]) != side)
                                moves.push_back({uint8_t(s), uint8_t(to), 0, 0, 0});
                            break;
                        }
                        nr += dirs[d][0]; nf += dirs[d][1];
                    }
                }
            }
        }
    }

    bool isRepetition() const {
        for (int i = int(history.size()) - 2; i >= 0; i -= 2) {
            if (history[i] == hash) return true;
        }
        return false;
    }
};

std::string moveToUCI(const Move& m) {
    if (m.from == 0 && m.to == 0) return "0000";
    std::string s;
    s += char('a' + (m.from % 8));
    s += char('1' + (m.from / 8));
    s += char('a' + (m.to % 8));
    s += char('1' + (m.to / 8));
    if (m.promo > 0) s += " nbrq"[m.promo];
    return s;
}

Move parseUCIMove(Board& b, const std::string& str) {
    std::vector<Move> moves;
    b.generatePseudoMoves(moves, false);
    for (const auto& m : moves) {
        Undo u;
        if (b.makeMove(m, u)) {
            b.unmakeMove(m, u);
            if (moveToUCI(m) == str) return m;
        }
    }
    return Move{};
}

// ============================================================================
// 5. ALPHA-BETA SEARCH ENGINE
// ============================================================================
struct TTEntry {
    uint64_t key = 0;
    int16_t score = 0;
    uint8_t depth = 0;
    uint8_t flag = 0;
    Move best{};
};

struct Searcher {
    std::vector<TTEntry> tt;
    Move killers[64][2]{};
    int history[2][64][64]{};
    uint64_t nodes = 0;
    uint64_t maxNodes = 0;
    std::chrono::steady_clock::time_point endTime;
    bool useTime = false;
    bool stopped = false;
    bool allowTimeStop = false;
    bool forceClassical = false;
    Move rootBestMove{};

    Searcher(size_t ttMB = 16) {
        tt.resize((ttMB * 1024 * 1024) / sizeof(TTEntry));
    }

    void clearTT() {
        std::fill(tt.begin(), tt.end(), TTEntry{});
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
    }

    inline int staticEval(const Board& b) const {
        if (!forceClassical && g_nnue.loaded) {
            if (b.accPly < MAX_ACC_PLY) {
                return g_nnue.evaluateAcc(b.accStack[b.accPly], b.side, b.pieceCount);
            }
            return g_nnue.evaluateScratch(b.sq, b.side);
        }
        return evaluateClassical(b.sq, b.side);
    }

    void checkStop() {
        if (stopped) return;
        if (maxNodes > 0 && nodes >= maxNodes) {
            stopped = true;
            return;
        }
        if (allowTimeStop && useTime && std::chrono::steady_clock::now() >= endTime) {
            stopped = true;
        }
    }

    int qsearch(Board& b, int alpha, int beta, int ply) {
        nodes++;
        checkStop();
        if (stopped) return 0;

        int standPat = staticEval(b);
        if (standPat >= beta) return beta;
        if (standPat > alpha) alpha = standPat;

        std::vector<Move> moves;
        b.generatePseudoMoves(moves, true);
        for (auto& m : moves) {
            int vic = (b.sq[m.to] == EMPTY) ? 0 : pieceType(b.sq[m.to]);
            int att = pieceType(b.sq[m.from]);
            m.score = 10000 + vic * 100 - att + m.promo * 200;
        }
        std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& c) { return a.score > c.score; });

        for (const auto& m : moves) {
            Undo u;
            if (!b.makeMove(m, u)) continue;
            int score = -qsearch(b, -beta, -alpha, ply + 1);
            b.unmakeMove(m, u);
            if (stopped) return 0;
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    int negamax(Board& b, int depth, int alpha, int beta, int ply) {
        if (ply > 0 && (b.halfmove >= 100 || b.isRepetition())) return 0;
        if (depth <= 0 || ply >= 63) return qsearch(b, alpha, beta, ply);

        nodes++;
        checkStop();
        if (stopped) return 0;

        int origAlpha = alpha;
        TTEntry& tte = tt[b.hash % tt.size()];
        Move ttMove{};
        if (tte.key == b.hash) {
            ttMove = tte.best;
            if (tte.depth >= depth && ply > 0) {
                int s = tte.score;
                if (s > MATE - 100) s -= ply;
                else if (s < -MATE + 100) s += ply;
                if (tte.flag == 1) return s;
                if (tte.flag == 2 && s <= alpha) return alpha;
                if (tte.flag == 3 && s >= beta) return beta;
            }
        }

        bool check = b.inCheck(b.side);
        if (check) depth++;

        std::vector<Move> moves;
        b.generatePseudoMoves(moves, false);
        for (auto& m : moves) {
            if (m == ttMove) m.score = 100000;
            else if (b.sq[m.to] != EMPTY || m.flags == 1) {
                int vic = (b.sq[m.to] == EMPTY) ? 0 : pieceType(b.sq[m.to]);
                m.score = 20000 + vic * 100 - pieceType(b.sq[m.from]);
            } else if (m.promo > 0) {
                m.score = 19000 + m.promo * 100;
            } else if (m == killers[ply][0]) {
                m.score = 15000;
            } else if (m == killers[ply][1]) {
                m.score = 14000;
            } else {
                m.score = history[b.side][m.from][m.to];
            }
        }
        std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& c) { return a.score > c.score; });

        int legalMoves = 0;
        int bestScore = -INF;
        Move bestMove{};

        for (const auto& m : moves) {
            Undo u;
            if (!b.makeMove(m, u)) continue;
            legalMoves++;
            if (ply == 0 && legalMoves == 1) rootBestMove = m;

            int score;
            if (legalMoves == 1) {
                score = -negamax(b, depth - 1, -beta, -alpha, ply + 1);
            } else {
                int r = (legalMoves > 4 && depth >= 3 && !check && b.sq[m.to] == EMPTY && m.promo == 0) ? 1 : 0;
                score = -negamax(b, depth - 1 - r, -alpha - 1, -alpha, ply + 1);
                if (score > alpha && r > 0) {
                    score = -negamax(b, depth - 1, -alpha - 1, -alpha, ply + 1);
                }
                if (score > alpha && score < beta) {
                    score = -negamax(b, depth - 1, -beta, -alpha, ply + 1);
                }
            }
            b.unmakeMove(m, u);
            if (stopped) return 0;

            if (score > bestScore) {
                bestScore = score;
                bestMove = m;
                if (ply == 0) rootBestMove = m;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) {
                        if (b.sq[m.to] == EMPTY && m.promo == 0) {
                            killers[ply][1] = killers[ply][0];
                            killers[ply][0] = m;
                            history[b.side][m.from][m.to] += depth * depth;
                        }
                        break;
                    }
                }
            }
        }

        if (legalMoves == 0) {
            return check ? (-MATE + ply) : 0;
        }

        tte.key = b.hash;
        int storeScore = bestScore;
        if (storeScore > MATE - 100) storeScore += ply;
        else if (storeScore < -MATE + 100) storeScore -= ply;
        tte.score = int16_t(storeScore);
        tte.depth = uint8_t(depth);
        tte.flag = (bestScore <= origAlpha) ? 2 : (bestScore >= beta ? 3 : 1);
        tte.best = bestMove;

        return bestScore;
    }

    std::pair<Move, int> search(Board& b, int maxDepth, uint64_t nodeLimit, int timeMs, bool silent = false) {
        b.refreshAccumulator();
        nodes = 0;
        maxNodes = nodeLimit;
        stopped = false;
        allowTimeStop = false;
        useTime = (timeMs > 0);
        if (useTime) {
            endTime = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeMs);
        }

        rootBestMove = Move{};
        Move bestMove{};
        int bestScore = 0;

        for (int d = 1; d <= maxDepth; ++d) {
            if (d > 1) allowTimeStop = true;
            int s = negamax(b, d, -INF, INF, 0);
            if (stopped && d > 1) break;
            bestScore = s;
            if (rootBestMove.from != 0 || rootBestMove.to != 0) {
                bestMove = rootBestMove;
            } else if (tt[b.hash % tt.size()].key == b.hash) {
                bestMove = tt[b.hash % tt.size()].best;
            }
            if (!silent) {
                std::cout << "info depth " << d << " score cp " << bestScore
                          << " nodes " << nodes << " pv " << moveToUCI(bestMove) << "\n";
            }
            if (maxNodes > 0 && nodes >= maxNodes) break;
            if (std::abs(bestScore) > MATE - 50) break;
        }

        if (bestMove.from == 0 && bestMove.to == 0) {
            std::vector<Move> pseudo;
            b.generatePseudoMoves(pseudo, false);
            for (const auto& m : pseudo) {
                Undo u;
                if (b.makeMove(m, u)) {
                    b.unmakeMove(m, u);
                    bestMove = m;
                    break;
                }
            }
        }
        return {bestMove, bestScore};
    }
};

// ============================================================================
// 6. SELF-PLAY, CORTISOL VS BCRB_V2.1 DATA GEN & MIRRORED VERIFY ARENA
// ============================================================================
struct Sample {
    std::string fen;
    int score;
};

void runSelfPlay(int targetPositions, const std::string& outFile, int nodesPerMove) {
    int numThreads = std::max(1u, std::thread::hardware_concurrency());
    std::cout << "[SelfPlay] Generating " << targetPositions << " positions using "
              << numThreads << " threads (" << nodesPerMove << " nodes/move)...\n";
    std::cout << "[SelfPlay] Evaluator: " << (g_nnue.loaded ? "NNUE v2 (model.nnue)" : "Classical Teacher (Gen 0)") << "\n";

    std::ofstream out(outFile);
    if (!out.is_open()) {
        std::cerr << "Failed to open " << outFile << "\n";
        return;
    }

    std::atomic<int> written{0};
    std::mutex fileMtx;
    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](int tid) {
        std::mt19937 rng(0x9E3779B9u + tid * 1337u);
        Searcher engine(8);
        std::vector<Sample> gameSamples;

        while (written.load() < targetPositions) {
            Board b;
            b.setStartPos();
            gameSamples.clear();

            bool aborted = false;
            for (int ply = 0; ply < 8; ++ply) {
                std::vector<Move> pseudo, legal;
                b.generatePseudoMoves(pseudo, false);
                for (const auto& m : pseudo) {
                    Undo u;
                    if (b.makeMove(m, u)) { b.unmakeMove(m, u); legal.push_back(m); }
                }
                if (legal.empty()) { aborted = true; break; }
                Undo u;
                b.makeMove(legal[rng() % legal.size()], u);
            }
            if (aborted) continue;

            double wdl = 0.5;
            for (int ply = 0; ply < 220; ++ply) {
                if (b.halfmove >= 100 || b.isRepetition()) { wdl = 0.5; break; }

                auto [best, score] = engine.search(b, 16, nodesPerMove, 0, true);
                if (best.from == 0 && best.to == 0) {
                    wdl = b.inCheck(b.side) ? (b.side == 0 ? 0.0 : 1.0) : 0.5;
                    break;
                }

                if (std::abs(score) > 1200) {
                    int wScore = (b.side == 0) ? score : -score;
                    wdl = (wScore > 0) ? 1.0 : 0.0;
                    break;
                }

                bool isCap = (b.sq[best.to] != EMPTY || best.flags == 1 || best.promo > 0);
                if (!isCap && !b.inCheck(b.side)) {
                    int wScore = (b.side == 0) ? score : -score;
                    gameSamples.push_back({b.getFEN(), wScore});
                }

                Undo u;
                b.makeMove(best, u);
            }

            if (gameSamples.empty()) continue;
            std::lock_guard<std::mutex> lock(fileMtx);
            for (const auto& s : gameSamples) {
                if (written.load() >= targetPositions) break;
                out << s.fen << " | " << s.score << " | " << wdl << "\n";
                int c = ++written;
                if (c % 25000 == 0) {
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "  -> " << c << " / " << targetPositions
                              << " positions (" << int(c / std::max(0.1, sec)) << " pos/s)\n";
                }
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < numThreads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
    std::cout << "[SelfPlay] Done! Saved to " << outFile << "\n";
}

void runMatchDataGen(int targetPositions, const std::string& outFile, int nodesPerMove) {
    if (!g_nnue.loaded) {
        std::cerr << "[MatchData] ERROR: model.nnue (v2) not found! Train Gen 1/2 v2 on Kaggle first.\n";
        return;
    }

    int numThreads = std::max(1u, std::thread::hardware_concurrency());
    std::cout << "[MatchData] Generating " << targetPositions << " Cortisol vs BCRB_v2.1 positions ("
              << numThreads << " threads, " << nodesPerMove << " nodes/move)...\n";

    std::ofstream out(outFile);
    if (!out.is_open()) {
        std::cerr << "Failed to open " << outFile << "\n";
        return;
    }

    std::atomic<int> written{0};
    std::atomic<int> gameCounter{0};
    std::atomic<int> nnueW{0}, nnueL{0}, nnueD{0};
    std::mutex fileMtx;
    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](int tid) {
        std::mt19937 rng(0x517CC1B7u + tid * 7919u);
        Searcher nnueEngine(8);
        nnueEngine.forceClassical = false;
        Searcher classEngine(8);
        classEngine.forceClassical = true;
        std::vector<Sample> gameSamples;

        while (written.load() < targetPositions) {
            int gIdx = gameCounter.fetch_add(1);
            int nnueColor = gIdx % 2;

            Board b;
            b.setStartPos();
            gameSamples.clear();

            bool aborted = false;
            for (int ply = 0; ply < 6; ++ply) {
                std::vector<Move> pseudo, legal;
                b.generatePseudoMoves(pseudo, false);
                for (const auto& m : pseudo) {
                    Undo u;
                    if (b.makeMove(m, u)) { b.unmakeMove(m, u); legal.push_back(m); }
                }
                if (legal.empty()) { aborted = true; break; }
                Undo u;
                b.makeMove(legal[rng() % legal.size()], u);
            }
            if (aborted) continue;

            auto [chkMove, chkScore] = classEngine.search(b, 6, 1000, 0, true);
            if (std::abs(chkScore) > 250) continue;

            int result = 0;
            for (int ply = 0; ply < 220; ++ply) {
                if (b.halfmove >= 100 || b.isRepetition()) { result = 0; break; }

                auto& active = (b.side == nnueColor) ? nnueEngine : classEngine;
                auto [best, score] = active.search(b, 16, nodesPerMove, 0, true);

                if (best.from == 0 && best.to == 0) {
                    if (b.inCheck(b.side)) result = (b.side == nnueColor) ? -1 : 1;
                    else result = 0;
                    break;
                }

                if (score > 1400) { result = (b.side == nnueColor) ? 1 : -1; break; }
                if (score < -1400) { result = (b.side == nnueColor) ? -1 : 1; break; }

                bool isCap = (b.sq[best.to] != EMPTY || best.flags == 1 || best.promo > 0);
                if (!isCap && !b.inCheck(b.side) && std::abs(score) < 1000) {
                    int wScore = (b.side == 0) ? score : -score;
                    gameSamples.push_back({b.getFEN(), wScore});
                }

                Undo u;
                b.makeMove(best, u);
            }

            if (result == 1) nnueW++;
            else if (result == -1) nnueL++;
            else nnueD++;

            if (gameSamples.empty()) continue;

            double whiteWdl = 0.5;
            if (result == 1) whiteWdl = (nnueColor == 0) ? 1.0 : 0.0;
            else if (result == -1) whiteWdl = (nnueColor == 0) ? 0.0 : 1.0;

            std::lock_guard<std::mutex> lock(fileMtx);
            for (const auto& s : gameSamples) {
                if (written.load() >= targetPositions) break;
                out << s.fen << " | " << s.score << " | " << whiteWdl << "\n";
                int c = ++written;
                if (c % 25000 == 0) {
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "  -> " << c << " / " << targetPositions
                              << " pos (" << int(c / std::max(0.1, sec)) << " pos/s) | Cortisol W:"
                              << nnueW.load() << " L:" << nnueL.load() << " D:" << nnueD.load() << "\n";
                }
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < numThreads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
    std::cout << "[MatchData] Done! Saved " << written.load() << " positions to " << outFile << "\n";
}

// Mirrored Opening Pairs Verification Match
void runVerifyMatch(int games = 50) {
    if (!g_nnue.loaded) {
        std::cout << "[Verify] model.nnue (v2) not found! Train on Kaggle first.\n";
        return;
    }
    std::cout << "[Verify] Running " << games << "-game MIRRORED match: Cortisol (NNUE v2) vs BCRB_v2.1 (4000 nodes/move)...\n";
    Searcher nnueEngine(8);
    nnueEngine.forceClassical = false;
    Searcher classEngine(8);
    classEngine.forceClassical = true;

    std::mt19937 rng(42);
    int w = 0, l = 0, d = 0;
    std::string sharedOpeningFEN;

    for (int g = 0; g < games; ++g) {
        Board b;
        if (g % 2 == 0) {
            // Roll a new balanced 6-ply opening for this mirrored pair
            while (true) {
                b.setStartPos();
                bool ok = true;
                for (int p = 0; p < 6; ++p) {
                    std::vector<Move> pseudo, legal;
                    b.generatePseudoMoves(pseudo, false);
                    for (const auto& m : pseudo) {
                        Undo u;
                        if (b.makeMove(m, u)) { b.unmakeMove(m, u); legal.push_back(m); }
                    }
                    if (legal.empty()) { ok = false; break; }
                    Undo u;
                    b.makeMove(legal[rng() % legal.size()], u);
                }
                if (!ok) continue;
                auto [chkMove, chkScore] = classEngine.search(b, 6, 1000, 0, true);
                if (std::abs(chkScore) <= 220) {
                    sharedOpeningFEN = b.getFEN();
                    break;
                }
            }
        } else {
            b.setFEN(sharedOpeningFEN);
        }

        nnueEngine.clearTT();
        classEngine.clearTT();

        int nnueColor = g % 2;
        int result = 0;

        for (int ply = 0; ply < 200; ++ply) {
            if (b.halfmove >= 100 || b.isRepetition()) break;
            auto& active = (b.side == nnueColor) ? nnueEngine : classEngine;
            auto [best, score] = active.search(b, 14, 4000, 0, true);
            if (best.from == 0 && best.to == 0) {
                if (b.inCheck(b.side)) result = (b.side == nnueColor) ? -1 : 1;
                break;
            }
            if (score > 1500) { result = (b.side == nnueColor) ? 1 : -1; break; }
            if (score < -1500) { result = (b.side == nnueColor) ? -1 : 1; break; }
            Undo u;
            b.makeMove(best, u);
        }

        if (result == 1) w++;
        else if (result == -1) l++;
        else d++;

        double pct = (w + 0.5 * d) / (g + 1);
        double elo = (pct >= 0.999) ? 600.0 : (pct <= 0.001 ? -600.0 : -400.0 * std::log10(1.0 / pct - 1.0));
        std::cout << "  Game " << (g + 1) << "/" << games
                  << " (Pair " << (g / 2 + 1) << (g % 2 == 0 ? "A" : "B") << ")"
                  << " | W:" << w << " L:" << l << " D:" << d
                  << " | Est. Elo: " << int(elo) << "\n";
    }
}

// ============================================================================
// 7. MAIN & UCI LOOP
// ============================================================================
int main(int argc, char** argv) {
    initZobrist();
    g_nnue.load("model.nnue");

    if (argc >= 2) {
        std::string mode = argv[1];
        if (mode == "selfplay") {
            int count = (argc >= 3) ? std::stoi(argv[2]) : 200000;
            std::string file = (argc >= 4) ? argv[3] : "data.txt";
            int nodes = (argc >= 5) ? std::stoi(argv[4]) : 3000;
            runSelfPlay(count, file, nodes);
            return 0;
        } else if (mode == "matchdata") {
            int count = (argc >= 3) ? std::stoi(argv[2]) : 150000;
            std::string file = (argc >= 4) ? argv[3] : "c_selfplay.txt";
            int nodes = (argc >= 5) ? std::stoi(argv[4]) : 6000;
            runMatchDataGen(count, file, nodes);
            return 0;
        } else if (mode == "verify") {
            int games = (argc >= 3) ? std::stoi(argv[2]) : 50;
            runVerifyMatch(games);
            return 0;
        }
    }

    Board board;
    board.setStartPos();
    Searcher searcher(64);
    std::string line;

    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;

        if (cmd == "uci") {
            std::cout << "id name Cortisol NNUE v2\n";
            std::cout << "id author SBS\n";
            std::cout << "option name EvalFile type string default model.nnue\n";
            std::cout << "uciok\n";
        } else if (cmd == "isready") {
            std::cout << "readyok\n";
        } else if (cmd == "setoption") {
            std::string tok, name, val;
            ss >> tok >> name >> tok >> val;
            if (name == "EvalFile") {
                g_nnue.load(val);
                board.refreshAccumulator();
            }
        } else if (cmd == "ucinewgame") {
            board.setStartPos();
            searcher.clearTT();
        } else if (cmd == "position") {
            std::string sub;
            ss >> sub;
            if (sub == "startpos") {
                board.setStartPos();
            } else if (sub == "fen") {
                std::string fen, part;
                for (int i = 0; i < 6 && (ss >> part); ++i) fen += (i ? " " : "") + part;
                board.setFEN(fen);
            }
            if (ss >> sub && sub == "moves") {
                std::string mstr;
                while (ss >> mstr) {
                    Move m = parseUCIMove(board, mstr);
                    Undo u;
                    if (m.from != 0 || m.to != 0) board.makeMove(m, u);
                }
            }
        } else if (cmd == "eval") {
            std::cout << "Classical: " << evaluateClassical(board.sq, board.side) << " cp\n";
            if (g_nnue.loaded)
                std::cout << "NNUE v2:   " << g_nnue.evaluateScratch(board.sq, board.side) << " cp\n";
        } else if (cmd == "go") {
            int depth = 16, wtime = 0, btime = 0, winc = 0, binc = 0, movetime = 0;
            uint64_t nodes = 0;
            std::string tok;
            while (ss >> tok) {
                if (tok == "depth") ss >> depth;
                else if (tok == "nodes") ss >> nodes;
                else if (tok == "movetime") ss >> movetime;
                else if (tok == "wtime") ss >> wtime;
                else if (tok == "btime") ss >> btime;
                else if (tok == "winc") ss >> winc;
                else if (tok == "binc") ss >> binc;
            }
            if (movetime == 0 && nodes == 0 && (wtime > 0 || btime > 0)) {
                int rem = (board.side == 0) ? wtime : btime;
                int inc = (board.side == 0) ? winc : binc;
                int overhead = std::min(50, rem / 4);
                int usable = std::max(15, rem - overhead);
                movetime = std::max(20, usable / 25 + inc / 2);
            }
            auto [best, score] = searcher.search(board, depth, nodes, movetime, false);
            std::cout << "bestmove " << moveToUCI(best) << "\n";
        } else if (cmd == "quit") {
            break;
        }
    }
    return 0;
}