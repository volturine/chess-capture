# Benchmarks on real data

These measure the vision pipeline on downloaded datasets and videos. They are not part of
`npm test` (the data is large and stays outside the repository); run them with
`npm run eval -- <name>`. Data lives in `~/data/chess` (or `CHESS_DATA`).

| Benchmark | Data | What it measures |
| --- | --- | --- |
| `games` | Realtime-Chess-Digitizer: 20 real games, one fixed-webcam photo per ply, corners and moves | Move reading on consecutive photos, as the app reads them (`games.report.txt`) |
| `absolute` | same | Whether a single frame tells the true position from every position one legal move away |
| `clean` | same | How badly the worst square of a clean frame fits its position (sets the "something over the board" bar) |
| `boards` | ChessReD2K: phone photos from every side and height with labelled corners | Board detection: share within half a square, error, a1 corner, time (`SPLIT=test,val`) |
| `orientation` | same | Choosing a1 by fitting the known position under each rotation |

Set `DIAG=1` on `games` to list the scores behind every miss.

## Getting the data

```sh
mkdir -p ~/data/chess && cd ~/data/chess
# ChessReD (CC BY-NC-SA 4.0): annotations from the Kaggle mirror (the 4TU host was unreachable),
# images preprocessed to 1024 px by the authors (Google Drive, linked from their README).
curl -L -o annotations.json "https://www.kaggle.com/api/v1/datasets/download/nikolica/chessred/annotations.json"
uv run --with gdown gdown "https://drive.google.com/file/d/1jxmFxjOy0qefdCZ_x3DMNtsvAK4LojEw/view" -O chessred1024.zip
unzip -q chessred1024.zip -d chessred1024
# chessred_image_fen.csv / chessred_games.pgn: the move into each image and its FEN, rebuilt from
# the annotations (every consecutive pair of photos differs by exactly one legal move).
# Realtime-Chess-Digitizer games (CC0)
curl -L -o obsu.zip "https://www.kaggle.com/api/v1/datasets/download/oliverbutlersu/chess-pieces-and-board-recognition"
unzip -q obsu.zip -d obsu
```

## Videos

Whole games replayed through the real `Session`, frame by frame at the app's 12.5 frames per
second, are scored against the game's PGN. Used so far (standard YouTube licence, local
evaluation only; not redistributed):

- ASMR Chess, "Tingly Chess Sounds and Beautiful Moves" (`qRjx2Xzk2VU`): five famous games on a
  wooden set, camera from White's side, a hand over the board most of the time. Moves from
  chessgames.com.
- Croatian Championship 2020, rounds 3 and 11 (`S-NyCT0Bpy0`, `r779vQ0tzxI`): real classical
  games, fixed high camera, players and their hands at the board. Moves from TWIC 1338.

Hand landmarks for each frame are precomputed with MediaPipe in Python (the same model the app
loads in the browser) and fed to the session in place of its detector.
