import math
import random
import chess
import chess.engine

PARENT_ENGINE = r"C:\Users\SBS\Desktop\BCRB\BCRB_v2.1.exe"     # +175 Elo HCE Parent
CHILD_ENGINE  = r"C:\Users\SBS\Desktop\BCRB\Cortisol-1.0.exe"  # Sparring Partner
OUT_DATA      = "parent_data.txt"

GAMES = 60
MOVE_TIME = 0.05

parent = chess.engine.SimpleEngine.popen_uci(PARENT_ENGINE)
child = chess.engine.SimpleEngine.popen_uci(CHILD_ENGINE)

wins = losses = draws = 0
samples = []

for g in range(GAMES):
    board = chess.Board()
    for _ in range(6):
        legal = list(board.legal_moves)
        if not legal:
            break
        board.push(random.choice(legal))

    parent_is_white = (g % 2 == 0)
    game_positions = []
    last_white_cp = 0

    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 120:
        is_parent_turn = (board.turn == chess.WHITE) == parent_is_white
        active = parent if is_parent_turn else child

        info = active.analyse(board, chess.engine.Limit(time=MOVE_TIME))
        pv = info.get("pv")
        move = pv[0] if pv else active.play(board, chess.engine.Limit(time=MOVE_TIME)).move
        score = info["score"].white().score(mate_score=10000) if "score" in info else 0
        last_white_cp = score

        if is_parent_turn and not board.is_capture(move) and not board.is_check():
            if abs(score) < 1200:
                game_positions.append((board.fen(), score))

        if abs(score) > 1500:
            break
        board.push(move)

    res = board.result(claim_draw=True)
    if res == "1-0":
        wdl_white = 1.0
    elif res == "0-1":
        wdl_white = 0.0
    else:
        wdl_white = 1.0 if last_white_cp > 400 else (0.0 if last_white_cp < -400 else 0.5)

    parent_score = wdl_white if parent_is_white else (1.0 - wdl_white)
    if parent_score == 1.0:
        wins += 1
    elif parent_score == 0.0:
        losses += 1
    else:
        draws += 1

    for fen, cp in game_positions:
        samples.append(f"{fen} | {cp} | {wdl_white}\n")

    pct = (wins + 0.5 * draws) / (g + 1)
    elo = 600 if pct >= 0.999 else (-600 if pct <= 0.001 else int(-400 * math.log10(1 / pct - 1)))
    print(f"Game {g+1:02d}/{GAMES} | BCRB-2.1 vs Cortisol-HCE -> W:{wins} L:{losses} D:{draws} | Elo: {elo:+d}", flush=True)

with open(OUT_DATA, "w") as f:
    f.writelines(samples)

print(f"\nSaved {len(samples):,} BCRB-2.1 parent positions to {OUT_DATA}")
parent.quit()
child.quit()
