# Chess Capture

Point a phone camera at a chess board from any angle, and the app records the game as PGN
with a compressed JPEG snapshot for every move. Everything runs in the browser; nothing is uploaded.

## How it works

1. **Find the board.** Two small neural networks, trained in `training/` and run in the browser
   through OpenCV.js's DNN module, do the hard parts:
   - *Corner classifier* (`static/models/xcorner.onnx`, 28 kB). The strongest 1,000 saddle points
     of the frame are scored from 21×21 patches at three sizes; it keeps the points where four
     squares meet and rejects wood grain, pieces, frames and clutter.
   - The accepted corners are grown into an integer lattice with a RANSAC homography. Lattices
     grown along diagonals or sheared axes are re-based onto the directions that carry square
     edges, and outer lines that are neither on the grid nor between alternating squares are
     trimmed. Because every remaining corner is an inner corner, the board must enclose them all,
     which leaves only a few candidate 8×8 placements.
   - *Placement ranker* (`static/models/placement.onnx`, 268 kB). Each candidate is rectified with
     one square of margin and scored in all eight orientations; the best one is the board. When
     its top two are close, edge evidence decides between them.

   Searches run back to back, sliced over frames, and a board is adopted once two independent
   searches agree to within a sixth of a square. White's side is guessed from piece brightness;
   tracking then starts by itself. If part of the board is outside the picture, the app says so and
   waits. There is nothing to press: detection, tracking and recovery are automatic.
2. **Follow the board.** Sparse optical flow (Lucas–Kanade) with a RANSAC homography moves the
   board with the camera. A full search runs in the background every few seconds, and straight away
   when far more squares change than any move touches. A small correction waits until the board is
   still with no move pending; one of more than half a square (two searches agreeing) is applied as
   soon as the camera stops panning. The committed position's appearance is kept across a correction,
   because it describes the board rather than the picture, so a move made while the board was
   misaligned is still read. If the board is lost for a second, the same voted search as at the start
   finds it again, keeping a1 where it was so the game continues.
3. **Warp.** Each analysed frame is rectified with a homography into a 192×192 top-down board,
   so the camera angle does not matter as long as all 64 squares are visible.
4. **Detect.** For every square the app keeps mean colour and texture. A frame counts as *still*
   when the camera is not moving and nothing changed since the previous frame (hands out of the way).
   A still frame is compared with the last committed position; the median difference is subtracted
   so lighting drift is ignored.
5. **Infer the move.** No piece recognition is needed. The board outline gives the camera's
   position (focal length and pose follow from the homography), so the app knows what a camera
   there sees: pieces are solids that cover the squares behind them and hide squares behind
   taller pieces (`src/lib/occlusion.ts`). For every legal move, the move plus its reply, the last
   move taken back, a piece straightened on its square and a piece set down slightly off-centre,
   it predicts the colour every square should show, using the light/dark square and white/black
   piece colours fitted to the reference frame, and scores how much of the observed difference that
   explains (`src/lib/moves.ts`). The piece size of the set in use is measured when the position is
   locked (the width and height that best explain the picture), because it decides which squares
   the pieces cover. Exposure changes are matched out first. A move is committed only when it explains most of the change,
   clearly beats every other explanation, and is read twice in a row. When the picture genuinely
   cannot tell moves apart (a white knight landing on a light square barely shows) and the tie
   holds, the most plausible one is taken. Promotions default to a queen and can be changed with
   one tap.
6. **Log.** Each recognised move stores SAN, FEN, time and a JPEG snapshot (default 800 px, quality 0.6).
   Games are saved automatically to IndexedDB on the device, including the snapshots. The **Games**
   screen lists them; a game's page lets you edit player names and the result, export the PGN, share
   PGN plus snapshots through the native share sheet, or delete it. An unfinished game is resumed
   after a reload. *Finish* closes the current game with a result; *New game* keeps it as unfinished.

Match conditions the reader handles on its own:

- **Fast play.** When a move and its reply happen between two readings, the pair is recognised
  and both plies are recorded.
- **Take-backs.** When the pieces of the last recorded move return to where they were, the move
  is removed from the log (this needs a longer confirmation than a normal move).
- **Lighting.** Per-reading median subtraction absorbs sudden global changes, and while nothing
  is happening the reference slowly follows drift, so a long game never accumulates a phantom change.
- **Hands and bumps.** A hand over the board or a knocked phone does not produce moves; the tracker
  follows the board and reading resumes once the scene is still again.
- **Hands.** MediaPipe's hand landmarker (loaded in the background once a board is followed)
  finds hands of any colour; the squares under a hand and the arm behind it are left out, so a
  move is read around a hand resting elsewhere, but never while a hand is at work next to it.
  Squares are read once they have been still on their own, not only when the whole board is.
- **Heads, arms and sleeves.** MediaPipe's multiclass selfie segmenter (Apache-2.0, also loaded in
  the background) marks where people are in the picture, a few times a second; squares under a
  leaning head, a resting arm or a sleeve are treated like squares under a hand. The position can
  still be locked around them; they get their reference once clear.
- **Clean start.** The position is locked only on a frame where every square is explained by
  board and piece colours; a1 is the corner under which the game's position fits the picture,
  and moves made before the app was looking are caught up.
- **Second look.** After each commit the change since the frame before it is re-read from the
  position before it. A move read while a head or a resting hand covered part of the board is
  removed when nothing was actually played, or replaced when another move fits better once the
  board is clear (castling read as a king move before the rook arrived, for example).
- **Messy play.** Straightening a piece (j'adoube) is not a move; neither is a half-finished
  castle or a piece still in the hand.
- **Screen and background.** A wake lock keeps the screen on while the camera runs. After the app
  returns from the background the committed position is kept, so a move made meanwhile is recorded.

If the changed squares still match nothing legal (a knocked piece, an adjustment), the app shows
the squares and waits. Fix the pieces, or type the move manually; the board is then re-read.

The interface is a camera app: a full-screen viewfinder with a status pill, an overflow menu, a
bottom sheet with the moves and a tab bar, on phones, tablets and desktops alike. It installs as a
PWA from the browser's share or menu button. *Switch camera* appears in the menu when more than
one camera is available, which suits a laptop with a webcam.

OpenCV.js (about 13 MB, loaded once on first use) is the only heavy dependency; it is bundled as a
lazy chunk and served with immutable caching.

## Running

```sh
npm install
npm run dev
```

The dev server listens on port 3000 over HTTPS with a self-signed certificate, because browsers only
expose the camera on secure origins. Open `https://rolands-mac-mini.bee-justice.ts.net:3000` on the
phone and accept the certificate warning once. For a trusted certificate use `tailscale serve` instead:

```sh
tailscale serve --bg --https=443 http://127.0.0.1:3000
```

`npm run build` produces a static site in `build/` that can be hosted anywhere with HTTPS.

## Deploying to Cloudflare Workers

The Cloudflare deployment is available at `https://chess-capture.kripso.workers.dev`.

Run `npm ci` and then `npm run deploy` from the repository root with Wrangler authenticated to your
Cloudflare account. The deploy command builds the app and uploads `build/` as static assets. Wrangler
prints the HTTPS URL. Direct visits to game pages load the app through the `index.html` fallback.

Games and snapshots stay in the browser storage for the address where they were recorded. The
Cloudflare address starts with an empty library. Games recorded on the Mac mini deployment are
available at `https://chess-capture.bee-justice.ts.net` while that deployment is running.

## Tuning

Open **Tuning & debug** on the page to see the rectified board, a per-square change heat map and
the change threshold. Raise the threshold if moves are logged spuriously, lower it if quiet captures
are missed. Snapshot width and JPEG quality control the size of stored images.

## Scripts

| Command         | Purpose                         |
| --------------- | ------------------------------- |
| `npm run dev`   | HTTPS dev server on port 3000   |
| `npm run build` | Static production build         |
| `npm run deploy` | Build and deploy to Cloudflare Workers |
| `npm run check` | svelte-check / TypeScript       |
| `npm test`      | Vitest unit tests (including side-view move reading), plus board detection on 10 real photos within half a square |
| `npm run eval`  | Benchmarks on downloaded real photos and videos (see `test/eval/README.md`) |

## Training the models

The models are trained from the verified photos in `test/fixtures` plus thousands of synthetic
boards (random perspective, palettes, frames, pieces, hands, lighting, blur and JPEG noise):

```sh
cd training
uv run --with torch --with opencv-python-headless --with numpy --with onnx python3 train.py 3000      # corner classifier
uv run --with torch --with opencv-python-headless --with numpy --with onnx python3 placement.py 8000  # placement ranker
```

Both scripts write to `static/models/`. `training/common.py` and `src/lib/xcorner.ts` must sample
patches identically, as must `rectify` in `training/placement.py` and `src/lib/placement.ts`.
New failing frames from the app's *Save camera frame* make the best additional training data.

## Third-party models

`static/models/hand_landmarker.task` and `static/models/selfie_multiclass_256x256.tflite` are unmodified
[MediaPipe](https://ai.google.dev/edge/mediapipe) models, copyright Google LLC, licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) as stated on their model cards. They were downloaded from
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task` and
`https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite`.
The licence text ships next to them as `static/models/LICENSE-APACHE-2.0.txt`. The production build also
writes `third-party-licenses.txt` with the licence of every npm package bundled into the app, and
`static/third-party-notices.txt` carries the notices of the libraries compiled into the OpenCV.js and
MediaPipe WebAssembly runtimes.

## License

[MIT](LICENSE)
