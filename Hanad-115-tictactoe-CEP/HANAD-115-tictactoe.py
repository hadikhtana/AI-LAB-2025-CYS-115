2
"""
Method : Minimax with Alpha-Beta pruning

HOW TO RUN:   python tictactoe.py
A menu appears:  1) play in terminal   2) play with GUI   3) run test cases

FILE LAYOUT (read it top to bottom):
  PART 1  Board and game rules      (state, legal moves, win / draw)
  PART 2  The AI                    (minimax + alpha-beta)
  PART 3  Terminal (CLI) game
  PART 4  GUI game (tkinter)
  PART 5  Test cases
  PART 6  Menu
"""

import time

# =====================================================================
# PART 1: BOARD AND GAME RULES
# =====================================================================
# The board is a list of 9 cells. Each cell is 'X', 'O' or ' ' (empty).
#
#     index:  0 | 1 | 2        the player sees these as cells 1 to 9
#             3 | 4 | 5
#             6 | 7 | 8

EMPTY = ' '

# The 8 ways to win: 3 rows, 3 columns, 2 diagonals.
WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
]


def new_board():
    """Empty board = the starting state."""
    return [EMPTY] * 9


def legal_moves(board):
    """All empty cells = all actions the current player can take."""
    return [i for i in range(9) if board[i] == EMPTY]


def is_legal(board, index):
    """A move is legal if it is inside the board and the cell is empty."""
    return 0 <= index <= 8 and board[index] == EMPTY


def make_move(board, index, player):
    """Return a NEW board with the move played (the original is not changed).
    The copy lets the AI try moves without spoiling the real game."""
    if not is_legal(board, index):
        raise ValueError("Illegal move: cell %d is not available" % (index + 1))
    new = board[:]
    new[index] = player
    return new


def check_winner(board):
    """Return 'X' or 'O' if someone has 3 in a line, otherwise None."""
    for a, b, c in WIN_LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def is_draw(board):
    """Draw = board full and nobody won."""
    return EMPTY not in board and check_winner(board) is None


def is_game_over(board):
    """Game ends when someone wins or the board is full."""
    return check_winner(board) is not None or EMPTY not in board


def opponent(player):
    """The other player's mark."""
    return 'O' if player == 'X' else 'X'


def board_to_string(board):
    """Text picture of the board; empty cells show their number 1-9."""
    cells = [board[i] if board[i] != EMPTY else str(i + 1) for i in range(9)]
    rows = [" %s | %s | %s " % tuple(cells[r:r + 3]) for r in (0, 3, 6)]
    return "\n---+---+---\n".join(rows)


# =====================================================================
# PART 2: THE AI  (Minimax + Alpha-Beta pruning)
# =====================================================================
# Minimax looks ahead to the END of the game and assumes both players
# play their best:
#   AI's turn    -> MAX: choose the highest score
#   Human's turn -> MIN: human chooses the lowest score (worst for AI)
#
# Score of a finished game (from the AI's point of view):
#   AI wins     ->  10 - depth   (winning sooner is better)
#   Human wins  ->  depth - 10   (losing later is better)
#   Draw        ->  0
#
# Alpha-Beta pruning: alpha = best score MAX can already get,
# beta = best score MIN can already get. If beta <= alpha the rest of
# the moves cannot change the result, so we skip them (prune).
# The chosen move is the same, but far fewer positions are searched.

nodes_visited = 0     # counts searched positions (used in the tests/report)


def minimax(board, depth, is_max, ai, alpha, beta, use_pruning=True):
    """Return the minimax score of this board."""
    global nodes_visited
    nodes_visited += 1

    # Base case: game finished -> return its score
    winner = check_winner(board)
    if winner == ai:
        return 10 - depth
    if winner is not None:               # the human won
        return depth - 10
    if is_game_over(board):              # full board -> draw
        return 0

    human = opponent(ai)

    if is_max:                           # AI's turn: take the highest score
        best = -1000
        for move in legal_moves(board):
            child = make_move(board, move, ai)
            score = minimax(child, depth + 1, False, ai, alpha, beta, use_pruning)
            best = max(best, score)
            alpha = max(alpha, best)
            if use_pruning and beta <= alpha:
                break                    # prune the remaining moves
        return best
    else:                                # Human's turn: take the lowest score
        best = 1000
        for move in legal_moves(board):
            child = make_move(board, move, human)
            score = minimax(child, depth + 1, True, ai, alpha, beta, use_pruning)
            best = min(best, score)
            beta = min(beta, best)
            if use_pruning and beta <= alpha:
                break
        return best


def best_move(board, ai, use_pruning=True):
    """Try every legal move, score it with minimax, return the best cell index."""
    global nodes_visited
    nodes_visited = 0
    if is_game_over(board):
        return None

    best_score = -1000
    chosen = None
    for move in legal_moves(board):
        child = make_move(board, move, ai)
        score = minimax(child, 1, False, ai, -1000, 1000, use_pruning)
        if score > best_score:           # '>' keeps the first best move
            best_score = score
            chosen = move
    return chosen


# =====================================================================
# PART 3: TERMINAL (CLI) GAME
# =====================================================================

def ask_human_move(board):
    """Keep asking until the human types a legal cell number (1-9)."""
    while True:
        text = input("Your move (1-9): ").strip()
        if not text.isdigit():
            print("  Please type a number from 1 to 9.")
            continue
        index = int(text) - 1
        if index < 0 or index > 8:
            print("  Number must be between 1 and 9.")
        elif not is_legal(board, index):
            print("  That cell is already taken. Choose an empty cell.")
        else:
            return index


def play_cli():
    print("\n=== Tic-Tac-Toe : You vs Minimax AI ===")
    choice = ""
    while choice not in ("X", "O"):
        choice = input("Choose your mark (X moves first) [X/O]: ").strip().upper()
    human = choice
    ai = opponent(human)
    print("You are %s, AI is %s.\n" % (human, ai))

    board = new_board()
    turn = 'X'                           # X always starts

    while not is_game_over(board):
        print(board_to_string(board) + "\n")
        if turn == human:
            move = ask_human_move(board)
        else:
            move = best_move(board, ai)
            print("AI plays cell %d" % (move + 1))
        board = make_move(board, move, turn)
        turn = opponent(turn)

    print(board_to_string(board) + "\n")
    winner = check_winner(board)
    if winner == human:
        print("You win!")
    elif winner == ai:
        print("AI wins!")
    else:
        print("It's a draw!")


# =====================================================================
# PART 4: GUI GAME (tkinter)  - bonus marks
# =====================================================================

def play_gui():
    try:
        import tkinter as tk
    except ImportError:
        print("tkinter is not installed, so the GUI cannot open. Use option 1.")
        return



    # root = tk.Tk()
    root.title("Tic-Tac-Toe AI (Minimax + Alpha-Beta)")
    state = {"board": new_board(), "human": "X", "ai": "O"}

    status = tk.Label(root, text="", font=("Arial", 14))
    status.grid(row=0, column=0, columnspan=3, pady=6)

    buttons = []

    def refresh():
        for i in range(9):
            buttons[i].config(text=state["board"][i] if state["board"][i] != EMPTY else "")

    def finish_if_over():
        """Lock the board and show the result if the game has ended."""
        board = state["board"]
        winner = check_winner(board)
        if not is_game_over(board):
            return False
        if winner:
            for a, b, c in WIN_LINES:                 # highlight winning line
                if board[a] == board[b] == board[c] == winner:
                    for k in (a, b, c):
                        buttons[k].config(bg="lightgreen")
            text = "You win!" if winner == state["human"] else "AI wins!"
        else:
            text = "Draw!"
        status.config(text=text + " Press New game.")
        for b in buttons:
            b.config(state="disabled")
        return True

    def ai_turn():
        move = best_move(state["board"], state["ai"])
        if move is None:
            return
        state["board"] = make_move(state["board"], move, state["ai"])
        refresh()
        if not finish_if_over():
            status.config(text="Your move.")

    def on_click(i):
        if is_game_over(state["board"]):
            return
        if not is_legal(state["board"], i):           # occupied cell -> reject
            status.config(text="Cell taken! Choose an empty cell.")
            return
        state["board"] = make_move(state["board"], i, state["human"])
        refresh()
        if finish_if_over():
            return
        status.config(text="AI is thinking...")
        root.after(200, ai_turn)

    for i in range(9):
        b = tk.Button(root, text="", font=("Arial", 32, "bold"), width=4, height=2,
                      command=lambda i=i: on_click(i))
        b.grid(row=1 + i // 3, column=i % 3, padx=2, pady=2)
        buttons.append(b)
    default_bg = buttons[0].cget("bg")

    def new_game(human_mark):
        state["board"] = new_board()
        state["human"] = human_mark
        state["ai"] = opponent(human_mark)
        for b in buttons:
            b.config(text="", state="normal", bg=default_bg)
        status.config(text="You are %s. Your move." % human_mark)
        if state["ai"] == "X":                        # X starts, so AI goes first
            root.after(200, ai_turn)

    bar = tk.Frame(root)
    bar.grid(row=4, column=0, columnspan=3, pady=6)
    tk.Button(bar, text="New game (I am X)", command=lambda: new_game("X")).pack(side="left", padx=4)
    tk.Button(bar, text="New game (I am O)", command=lambda: new_game("O")).pack(side="left", padx=4)

    new_game("X")
    root.mainloop()


# =====================================================================
# PART 5: TEST CASES
# =====================================================================

def b(s):
    """Build a board from text: 'XX.OO....'  ('.' means empty)."""
    return [' ' if c == '.' else c for c in s]


def run_tests():
    results = []

    def report(expected, actual, ok):
        results.append(ok)
        print("Expected : %s" % expected)
        print("Actual   : %s" % actual)
        print("Result   : %s\n" % ("PASS" if ok else "FAIL"))

    def header(n, title):
        print("=" * 60)
        print("TEST %d: %s" % (n, title))
        print("=" * 60)

    # TEST 1 ---------------------------------------------------------
    header(1, "Empty board at the start")
    board = new_board()
    print(board_to_string(board))
    report("all 9 cells empty, 9 legal moves",
           "%d empty cells, legal moves = %s" % (board.count(' '), [m + 1 for m in legal_moves(board)]),
           board.count(' ') == 9 and len(legal_moves(board)) == 9 and not is_game_over(board))

    # TEST 2 ---------------------------------------------------------
    header(2, "Player selects an occupied cell")
    board = b("X...O....")
    print(board_to_string(board))
    print("Human tries cell 1 (already has X)...")
    rejected = not is_legal(board, 0)
    try:
        make_move(board, 0, 'O')
        raised = False
    except ValueError as e:
        raised = True
        print("Game says: %s" % e)
    report("move rejected, board unchanged",
           "rejected=%s, ValueError raised=%s" % (rejected, raised),
           rejected and raised and board == b("X...O...."))

    # TEST 3 ---------------------------------------------------------
    header(3, "A player completes three in a row (win detection)")
    board = b("XXXOO....")
    print(board_to_string(board))
    w = check_winner(board)
    report("X wins and game is over (no more moves)",
           "winner=%s, game_over=%s" % (w, is_game_over(board)),
           w == 'X' and is_game_over(board))
    for label, s in (("column", "OX.OX.O.."), ("diagonal", "OX.XO..XO")):
        bd = b(s)
        print("%s test:\n%s" % (label, board_to_string(bd)))
        w = check_winner(bd)
        report("winner detected", "winner=%s" % w, w is not None)

    # TEST 4 ---------------------------------------------------------
    header(4, "All cells filled without a winner (draw)")
    board = b("XOXXOOOXX")
    print(board_to_string(board))
    report("draw announced (full board, no winner)",
           "winner=%s, is_draw=%s" % (check_winner(board), is_draw(board)),
           check_winner(board) is None and is_draw(board) and is_game_over(board))

    # TEST 5 ---------------------------------------------------------
    header(5, "AI has an immediate winning move")
    board = b("OO.XX.X..")
    print(board_to_string(board))
    print("AI is O. It can complete the top row at cell 3.")
    mv = best_move(board, 'O')
    print("AI chooses cell %d" % (mv + 1))
    report("AI plays cell 3 and wins",
           "AI played cell %d, winner after move = %s" % (mv + 1, check_winner(make_move(board, mv, 'O'))),
           mv == 2 and check_winner(make_move(board, mv, 'O')) == 'O')

    # TEST 6 ---------------------------------------------------------
    header(6, "Opponent has an immediate winning threat (AI must block)")
    board = b("XX.O.....")
    print(board_to_string(board))
    print("Human X threatens to win at cell 3. AI is O.")
    mv = best_move(board, 'O')
    print("AI chooses cell %d" % (mv + 1))
    report("AI blocks at cell 3", "AI played cell %d" % (mv + 1), mv == 2)

    # TEST 7 ---------------------------------------------------------
    header(7, "EXTRA: AI takes its own win instead of blocking")
    board = b("XX.OO....")
    print(board_to_string(board))
    mv = best_move(board, 'X')
    print("AI is X (to move). Chooses cell %d" % (mv + 1))
    report("AI plays cell 3 (its own win)", "cell %d" % (mv + 1), mv == 2)

    # TEST 8 ---------------------------------------------------------
    header(8, "EXTRA: Exhaustive proof the AI never loses (all possible human play)")

    def try_everything(board, turn, ai_mark, stats):
        if is_game_over(board):
            stats['games'] += 1
            if check_winner(board) == opponent(ai_mark):
                stats['ai_losses'] += 1
            return
        if turn == ai_mark:
            try_everything(make_move(board, best_move(board, ai_mark), ai_mark),
                           opponent(turn), ai_mark, stats)
        else:
            for m in legal_moves(board):
                try_everything(make_move(board, m, turn), opponent(turn), ai_mark, stats)

    for ai_mark in ('O', 'X'):
        stats = {'games': 0, 'ai_losses': 0}
        try_everything(new_board(), 'X', ai_mark, stats)
        print("AI plays %s: %d complete games checked, AI losses = %d"
              % (ai_mark, stats['games'], stats['ai_losses']))
        results.append(stats['ai_losses'] == 0)
    print("Result   : %s\n" % ("PASS" if all(results[-2:]) else "FAIL"))

    # TEST 9 ---------------------------------------------------------
    header(9, "EXTRA: Plain Minimax vs Minimax + Alpha-Beta (empty board, AI = X)")
    rows = []
    for pruning in (False, True):
        t = time.time()
        mv = best_move(new_board(), 'X', use_pruning=pruning)
        dt = time.time() - t
        rows.append((nodes_visited, mv))
        print("%-22s nodes visited = %7d   time = %.3f s   chosen cell = %d"
              % ("Alpha-Beta" if pruning else "Plain Minimax", nodes_visited, dt, mv + 1))
    same = rows[0][1] == rows[1][1]
    print("Both methods choose the same move: %s" % same)
    results.append(same and rows[1][0] < rows[0][0])
    print("Result   : %s\n" % ("PASS" if results[-1] else "FAIL"))

    print("=" * 60)
    print("SUMMARY: %d / %d checks passed" % (sum(results), len(results)))
    print("=" * 60)


# =====================================================================
# PART 6: MENU
# =====================================================================

def main():
    while True:
        print("\n===== TIC-TAC-TOE AI =====")
        print("1) Play in the terminal")
        print("2) Play with the GUI")
        print("3) Run test cases")
        print("4) Exit")
        choice = input("Choose 1-4: ").strip()
        if choice == "1":
            play_cli()
        elif choice == "2":
            play_gui()
        elif choice == "3":
            run_tests()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Please type 1, 2, 3 or 4.")


if __name__ == "__abc__":
    main()
