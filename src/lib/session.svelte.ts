import type { Mat } from '@techstark/opencv-js';
import { cameras, close, open, snapshot } from './camera.js';
import { opencv, type Cv } from './cv.js';
import { Placement } from './placement.js';
import { XCorner } from './xcorner.js';
import { Game } from './game.svelte.js';
import { homography, scale, warp, type Point } from './geometry.js';
import { adjacent, appearance, footprint, foreign, index, infer, local, locate, meaning, measure, plies, position, review, sensitivity, type Inference } from './moves.js';
import type { Move, Square } from 'chess.js';
import { covered, handFinder, type HandFinder } from './hands.js';
import { people, personFinder, type PersonFinder } from './persons.js';
import { View, type Position } from './occlusion.js';
import { apart, GOOD, side, Tracker, type Search } from './tracker.js';
import { latestUnfinished, loadSnapshots, saveGame, saveSnapshot, trimSnapshots } from './store.js';
import { change, distance, features, SQUARES, type Features } from './vision.js';

export type Phase = 'idle' | 'loading' | 'calibrate' | 'track';
export type Tracking = 'ok' | 'moving' | 'lost';

const WORK = 640; // analysed frame width in pixels
const BOARD = 192; // warped board resolution (24 px per square)
const INTERVAL = 33; // ms between analysed frames where the browser cannot follow the camera's frames
const STILL = 120; // ms a square must be still before it is read
const GAP = 80; // ms back to the frame motion is measured against, so a slow hand never looks still
const BUSY = 16; // squares that may still be moving (a hand over part of the board) while the rest is read
const MOTION = 0.06; // per-square distance treated as "nothing moving"
const CAMERA = 8; // mean feature displacement (px) treated as a fast pan (frame skipped)
const CONFIRM = 2; // identical readings needed before a move is committed (one when it is clear-cut)
const SETTLE = 150; // ms a reading that is not clear-cut must stay the best before it is committed
const TAKEBACK = 1000; // ms a take-back must hold: it deletes a recorded move
const REMEASURE = 6; // plies after which the piece size is measured once more
const REJECTED = 120_000; // ms during which a reading removed as not played needs to be clear-cut to return
const PERSIST = 450; // ms an unexplained change, or a tie, must hold before it is reported or settled
const ADAPT = 0.08; // how fast the reference follows slow lighting drift while nothing changes
const KEY = 'chess-capture:corners';
const TURNED = 'chess-capture:turned';
const AGREE = 2; // independent full searches that must agree before a board is adopted
const VOTES = 5; // recent search results kept for the vote

function load(): Point[] {
	const raw = localStorage.getItem(KEY);
	if (!raw) return [];
	const parsed: unknown = JSON.parse(raw);
	return Array.isArray(parsed) && parsed.length === 4 ? (parsed as Point[]) : [];
}

/**
 * The learned corner and placement models from /models. If either cannot be loaded the
 * tracker falls back to the hand-written detector, so the app still works offline-first.
 */
async function models(cv: Cv): Promise<[XCorner | null, Placement | null]> {
	const fetchModel = async (name: string) => {
		const res = await fetch(`/models/${name}.onnx`);
		if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
		return new Uint8Array(await res.arrayBuffer());
	};
	try {
		const [a, b] = await Promise.all([fetchModel('xcorner'), fetchModel('placement')]);
		return [new XCorner(cv, a), new Placement(cv, b)];
	} catch (e) {
		console.warn('Board models unavailable, using the classic detector:', e);
		return [null, null];
	}
}

export class Session {
	game = new Game();
	phase = $state<Phase>('idle');
	status = $state('Open the camera to begin.');
	error = $state('');
	stream = $state<MediaStream | null>(null);
	size = $state({ width: 0, height: 0 });
	/** Board corners in video pixels, ordered a1, h1, h8, a8. */
	corners = $state<Point[]>([]);
	detected = $state(false);
	/** True when the shown corners passed the grid-quality bar. */
	confident = $state(false);
	/** Duration of the last full search in milliseconds. */
	searched = $state(0);
	/** How many corners the a1 label has been rotated past the detector's default. */
	/** Quarter turns clockwise applied to the picture, for when the phone misjudges its orientation (flat over a board). */
	turned = $state(Number(localStorage.getItem(TURNED)) % 4 || 0);
	rotation = $state(0);
	quality = $state(0);
	tracking = $state<Tracking>('ok');
	still = $state(0);
	delta = $state<Float32Array>(new Float32Array(64));
	pending = $state<Inference | null>(null);
	settings = $state({ threshold: 0.12, width: 800, quality: 0.6, debug: false });
	board = $state<HTMLCanvasElement>();
	video = $state<HTMLVideoElement>();
	/** Available cameras and the one in use, for the switch button. */
	devices = $state<MediaDeviceInfo[]>([]);
	device = $state<string | null>(null);
	/** Progress of the running full-frame search, 0..1. */
	progress = $state(0);
	resumed = $state(false);
	/** Hands-off mode: the camera opens, the board is found and tracking starts without taps. */
	auto = $state(true);
	/** True after the user has been asked for the camera at least once this session. */
	attempted = $state(false);

	private cv: Cv | null = null;
	private tracker: Tracker | null = null;
	private timer: ReturnType<typeof setInterval> | null = null;
	private work = document.createElement('canvas');
	private ctx = this.work.getContext('2d', { willReadFrequently: true })!;
	private warped = new Uint8ClampedArray(BOARD * BOARD * 4);
	/** What the camera sees of each square, from the board outline at the last lock. */
	private view: View | null = null;
	/** The last commit and the frame before it, kept so it can be re-read once the board is clear. */
	private last: { reference: Features; valid: Uint8Array; plies: number; meaning: string; key: string; hits: number } | null = null;
	private image = new ImageData(this.warped, BOARD, BOARD);
	private reference: Features | null = null;
	private previous: Features | null = null;
	private candidate = { key: '', hits: 0, at: 0 };
	private busy = false;
	private ticks = 0;
	private lost = 0;
	private misses = 0;
	private job: Search | null = null;
	private started = 0;
	private stable = 0;
	/** True when the last search found grid lines running off the edge of the picture. */
	outside = $state(false);
	private saving: Promise<void> = Promise.resolve();

	/** Corners saved by an earlier session: offered to the search as one candidate, never shown as found. */
	private saved: Point[] = [];
	/** Last tracked corners while the board is being found again mid-game; new results keep its labels. */
	private anchor: Point[] | null = null;
	/** Recent full-search results in video pixels, newest last, for the agreement vote. */
	private votes: { corners: Point[]; quality: number }[] = [];

	constructor() {
		this.saved = load();
		void this.resume();
	}

	/** Continue the latest unfinished game after a reload or a visit to another screen. */
	private async resume(): Promise<void> {
		try {
			const stored = await latestUnfinished();
			if (!stored || stored.moves.length === 0) return;
			const snapshots = await loadSnapshots(stored.id, stored.moves.length);
			this.game.restore(stored, snapshots);
			this.resumed = true;
			this.status = `Resumed game with ${stored.moves.length} ${stored.moves.length === 1 ? "ply" : "plies"}. ${this.turn} to move.`;
		} catch (e) {
			this.error = `Could not load the saved game: ${e instanceof Error ? e.message : String(e)}`;
		}
	}

	/** Persist the game record and, when given, one new snapshot. Writes are serialised. */
	private persist(entry?: { ply: number; image: Blob }, trimFrom?: number): void {
		if (this.game.entries.length === 0 && !trimFrom) return;
		const record = this.game.record();
		this.saving = this.saving
			.then(async () => {
				await saveGame(record);
				if (entry) await saveSnapshot(record.id, entry.ply, entry.image);
				if (trimFrom) await trimSnapshots(record.id, record.moves.length, trimFrom);
			})
			.catch((e) => {
				this.error = `Could not save: ${e instanceof Error ? e.message : String(e)}`;
			});
	}

	/** Close the current game with a result and start a fresh one. */
	finish(outcome: '1-0' | '0-1' | '1/2-1/2' | '*' = '*'): void {
		if (this.game.entries.length > 0) {
			this.game.outcome = outcome;
			this.game.finished = true;
			this.persist();
		}
		this.game.reset();
		this.resumed = false;
		this.resync();
		this.status = 'New game. Set up the start position.';
	}

	async switchCamera(): Promise<void> {
		if (this.devices.length < 2) return;
		const i = this.devices.findIndex((d) => d.deviceId === this.device);
		const next = this.devices[(i + 1) % this.devices.length];
		close(this.stream);
		try {
			this.stream = await open(next.deviceId);
			this.device = next.deviceId;
			this.tracker?.dispose();
			if (this.phase === 'track') this.resync();
		} catch (e) {
			this.error = `Could not switch camera: ${e instanceof Error ? e.message : String(e)}`;
		}
	}

	get ready(): boolean {
		return this.corners.length === 4;
	}

	get turn(): string {
		return this.game.turn === 'w' ? 'White' : 'Black';
	}

	/** Open the camera and let the automatic flow take over; called on page load and by the start button. */
	async begin(): Promise<void> {
		if (this.phase !== 'idle') return;
		this.attempted = true;
		await this.start();
	}

	private lock: { release(): Promise<void> } | null = null;

	/** Keep the screen on while the camera runs; silently unsupported on some browsers. */
	private async wake(): Promise<void> {
		try {
			const api = (navigator as Navigator & { wakeLock?: { request(type: 'screen'): Promise<{ release(): Promise<void> }> } }).wakeLock;
			if (api && !this.lock) this.lock = await api.request('screen');
		} catch {
			this.lock = null;
		}
	}

	/** The page went to the background or came back: the wake lock is lost, lighting may differ. */
	visibility(visible: boolean): void {
		if (!visible) {
			this.lock = null;
			return;
		}
		if (this.stream) void this.wake();
		if (this.phase === 'track') {
			// Keep the committed position as reference: a move made while the app was in
			// the background then shows up as a normal change and is recorded. Only the
			// motion state restarts, because the last frame before leaving is stale.
			this.tracker?.dispose();
			this.previous = null;
			this.recent = [];
			this.still = 0;
			this.candidate = { key: '', hits: 0, at: 0 };
			this.status = `Back. ${this.turn} to move.`;
		}
		if (this.phase === 'idle' && this.attempted) void this.begin();
	}

	async start(): Promise<void> {
		this.error = '';
		this.phase = 'loading';
		this.status = 'Starting camera and loading the vision engine…';
		try {
			const [stream, cv] = await Promise.all([open(this.device ?? undefined), opencv()]);
			this.stream = stream;
			this.cv = cv;
			this.tracker ??= new Tracker(cv, ...(await models(cv)));
			// The hand and person detectors are large and only needed while following a board: load them behind.
			if (!this.hands) void handFinder('/models/hand_landmarker.task').then((h) => (this.hands = h));
			if (!this.persons) void personFinder('/models/selfie_multiclass_256x256.tflite').then((p) => (this.persons = p));
			this.devices = await cameras();
			this.device = stream.getVideoTracks()[0]?.getSettings().deviceId ?? null;
			void this.wake();
		} catch (e) {
			this.error = `Could not start: ${e instanceof Error ? e.message : String(e)}`;
			this.phase = 'idle';
			return;
		}
		this.calibrate();
		this.loop();
	}

	/**
	 * Analyse every frame the camera delivers (requestVideoFrameCallback), as fast as the device
	 * keeps up: the next frame is only requested once this one is done.
	 */
	private loop(): void {
		if (this.timer) return;
		this.timer = setTimeout(() => undefined, 0);
		const next = () => {
			if (!this.timer) return;
			const video = this.video as (HTMLVideoElement & { requestVideoFrameCallback?(cb: () => void): number }) | null;
			if (video?.requestVideoFrameCallback) video.requestVideoFrameCallback(run);
			else this.timer = setTimeout(run, INTERVAL);
		};
		const run = () => void this.tick().finally(next);
		next();
	}

	stop(): void {
		this.job?.cancel();
		this.job = null;
		if (this.timer) clearInterval(this.timer);
		this.timer = null;
		close(this.stream);
		this.stream = null;
		this.size = { width: 0, height: 0 };
		this.tracker?.dispose();
		this.anchor = null;
		void this.lock?.release().catch(() => undefined);
		this.lock = null;
		this.phase = 'idle';
		this.status = 'Camera closed.';
	}

	measure(): void {
		if (!this.video?.videoWidth) return;
		this.size = { width: this.video.videoWidth, height: this.video.videoHeight };
	}

	calibrate(): void {
		this.phase = 'calibrate';
		this.pending = null;
		this.misses = 0;
		this.stable = 0;
		this.status = this.ready ? 'Checking the saved corners against the board…' : 'Looking for the board…';
	}

	/**
	 * Tracking lost the board: find it again with the same voted full searches as
	 * the start, keeping a1 where it was so the game carries on.
	 */
	private recover(): void {
		this.anchor = this.corners;
		this.votes = [];
		this.confident = false;
		this.lost = 0;
		this.calibrate();
		this.status = 'Board out of view. Looking for it again…';
	}

	/** Download the current camera frame, so a failing scene can be reproduced offline. */
	async save(): Promise<void> {
		if (!this.video) return;
		const blob = await snapshot(this.video, 1280, 0.85);
		const a = document.createElement('a');
		a.href = URL.createObjectURL(blob);
		a.download = `frame-${new Date().toISOString().slice(0, 19).replaceAll(/[:T]/g, '-')}.jpg`;
		a.click();
		setTimeout(() => URL.revokeObjectURL(a.href), 1000);
	}

	/** Turn the picture a quarter clockwise. Display and snapshots only: detection works at any angle. */
	turn90(): void {
		this.turned = (this.turned + 1) % 4;
		localStorage.setItem(TURNED, String(this.turned));
	}

	/** Move the a1 label to the next corner counterclockwise. */
	rotate(): void {
		if (!this.ready) return;
		this.rotation = (this.rotation + 1) % 4;
		this.corners = [...this.corners.slice(1), this.corners[0]];
	}

	private oriented(corners: Point[]): Point[] {
		const r = this.rotation;
		return [...corners.slice(r), ...corners.slice(0, r)];
	}

	track(): void {
		if (!this.ready) return;
		this.job?.cancel();
		this.job = null;
		localStorage.setItem(KEY, JSON.stringify(this.corners));
		this.tracker?.dispose();
		this.reference = null;
		this.last = null;
		this.previous = null;
		this.recent = [];
		this.pending = null;
		this.candidate = { key: '', hits: 0, at: 0 };
		this.phase = 'track';
		this.tracker?.hold(this.quality);
		this.correction?.cancel();
		this.correction = null;
		this.correctionVotes = [];
		this.disputed = false;
		this.pieces = null;
		this.remeasured = false;
		this.rejected = null;
		this.a1Checked = false;
		this.searchMisses = 0;
		this.retry = 0;
		this.status = this.anchor ? `Board found again. ${this.turn} to move.` : 'Tracking. Set up the pieces and keep hands clear…';
		this.anchor = null;
	}

	resync(): void {
		this.reference = null;
		this.blind.fill(0);
		this.last = null;
		this.realigned = false;
		this.pending = null;
		this.candidate = { key: '', hits: 0, at: 0 };
		this.status = 'Reading the board again…';
	}

	undo(): void {
		const entry = this.game.undo();
		if (!entry) return;
		this.persist(undefined, entry.ply);
		this.resync();
		this.status = `Undid ${entry.san}. Restore the pieces; the board will be re-read.`;
	}

	async play(san: string): Promise<boolean> {
		if (!this.video) return false;
		try {
			const entry = this.game.play(san, await snapshot(this.video, this.settings.width, this.settings.quality, this.turned));
			this.persist({ ply: entry.ply, image: entry.image });
			this.resync();
			this.status = `${entry.ply}. ${entry.san} entered manually. Re-reading the board…`;
			return true;
		} catch (e) {
			this.error = `Illegal move: ${e instanceof Error ? e.message : String(e)}`;
			return false;
		}
	}

	reset(): void {
		this.finish('*');
	}

	private frame(): ImageData | null {
		const video = this.video;
		if (!video || video.readyState < 2 || !video.videoWidth) return null;
		const factor = WORK / video.videoWidth;
		this.work.width = WORK;
		this.work.height = Math.round(video.videoHeight * factor);
		this.ctx.drawImage(video, 0, 0, this.work.width, this.work.height);
		return this.ctx.getImageData(0, 0, this.work.width, this.work.height);
	}

	private gray(frame: ImageData): Mat {
		const cv = this.cv!;
		const rgba = cv.matFromImageData(frame);
		const out = new cv.Mat();
		cv.cvtColor(rgba, out, cv.COLOR_RGBA2GRAY);
		rgba.delete();
		return out;
	}

	private async tick(): Promise<void> {
		if (this.busy || !this.cv || !this.tracker) return;
		const video = this.video;
		const frame = this.frame();
		if (!frame || !video) return;
		this.ticks++;
		const factor = video.videoWidth / WORK;

		if (this.phase === 'calibrate') {
			// Full searches run back to back, each from scratch (what the manual re-scan
			// used to do), and the board is decided by agreement between them.
			if (!this.job) {
				const gray = this.gray(frame);
				const hint = this.anchor ?? (this.saved.length === 4 ? this.saved : null);
				const prior = hint && this.votes.length === 0 ? scale(hint, 1 / factor) : undefined;
				this.job = this.tracker.search(gray, prior);
				gray.delete();
				this.started = performance.now();
				if (!this.ready) this.status = 'Looking for the board…';
			}
			const { done } = this.job.step(25);
			this.progress = this.job.done / Math.max(1, this.job.total);
			if (!done) return;
			const found = this.job.result;
			this.job = null;
			this.progress = 0;
			this.searched = Math.round(performance.now() - this.started);
			if (!found || found.quality < GOOD) {
				// A miss is a vote for "nothing here": old votes age out so a wrong board does not linger.
				this.votes.shift();
				if (!this.ready) this.status = this.outside ? 'Part of the board is outside the picture. Move the camera back.' : 'No board in view yet. Point the camera at the whole board.';
				return;
			}
			const candidate = { corners: scale(found.corners, factor), quality: found.quality };
			// Moves need every square in view; tell the user when the board runs off the picture.
			const slack = Math.max(video.videoWidth, video.videoHeight) * 0.01;
			this.outside = candidate.corners.some((p) => p.x < -slack || p.y < -slack || p.x > video.videoWidth + slack || p.y > video.videoHeight + slack);
			this.votes.push(candidate);
			if (this.votes.length > VOTES) this.votes.shift();
			// Cluster the recent results: the board with the most agreeing searches wins,
			// ties going to the higher summed quality.
			// Same board if every corner is within a sixth of a cell, whatever the labelling.
			const near = (a: Point[], b: Point[]) => apart(a, b) < side(a) / 48;
			let bestVote: { corners: Point[]; count: number; score: number } | null = null;
			for (const v of this.votes) {
				const agreeing = this.votes.filter((w) => near(v.corners, w.corners));
				const score = agreeing.reduce((t, w) => t + w.quality, 0);
				if (!bestVote || agreeing.length > bestVote.count || (agreeing.length === bestVote.count && score > bestVote.score)) {
					bestVote = { corners: agreeing.at(-1)!.corners, count: agreeing.length, score };
				}
			}
			if (!bestVote) return;
			const changed = !this.ready || !near(bestVote.corners, this.corners);
			if (changed) {
				this.corners = this.anchor ? Tracker.labels(bestVote.corners, this.anchor) : this.oriented(bestVote.corners);
				this.detected = true;
			}
			this.quality = found.quality;
			this.confident = bestVote.count >= AGREE;
			this.status = this.outside
				? 'Part of the board is outside the picture. Move the camera back a little.'
				: this.confident
					? this.auto
						? 'Board found. Starting…'
						: 'Board found. Rotate if a1 is wrong, then start tracking.'
					: 'Checking the board…';
			// Reading moves needs every square, so tracking waits until the whole board is in view.
			if (this.confident && this.auto && !this.outside) this.track();
			return;
		}
		if (this.phase !== 'track' || !this.ready) return;

		// 1. Follow the board so the camera may move.
		const gray = this.gray(frame);
		const track = this.tracker.update(gray, scale(this.corners, 1 / factor));
		// Flow fails whenever a head or an arm sweeps across a small board; the camera has
		// usually not moved at all. Keep the board where it was and check its position with a
		// full search; only that search, not flow, decides the board is gone.
		if (!track.ok) {
			this.lost++;
			if (this.lost >= 3) this.disputed = true;
		} else {
			this.lost = 0;
			this.corners = scale(track.corners, factor);
		}
		// Background correction: a full model-based search every few seconds, sliced over
		// frames. Its board replaces the tracked one only while nothing is happening on
		// the board, so a corrected reading frame never swallows a move.
		this.correct(frame, factor, track.moved);
		if (track.moved > CAMERA) {
			this.tracking = 'moving';
			this.still = 0;
			return;
		}
		this.tracking = 'ok';

		// 2. Rectify and summarise the squares.
		warp(frame, homography(scale(this.corners, 1 / factor)), BOARD, this.warped);
		if (this.settings.debug) this.board?.getContext('2d')?.putImageData(this.image, 0, 0);
		const current = features(this.warped, BOARD);
		// Stillness square by square, in time: a hand passing over a few squares does not stop
		// the rest of the board being read; those squares are left out until they settle. Motion
		// is measured against the frame about GAP ms back, whatever the frame rate.
		const now = this.clock();
		this.now = now;
		const back = this.recent.findLast((r) => r.t <= now - GAP) ?? this.recent[0];
		if (back) {
			const d = distance(current, back.f);
			for (let s = 0; s < SQUARES; s++) if (d[s] >= MOTION) this.since[s] = this.stirred[s] = now;
		} else {
			this.since.fill(now);
			this.stirred.fill(now);
		}
		this.recent.push({ t: now, f: current });
		while (this.recent.length > 2 && this.recent[1].t <= now - GAP) this.recent.shift();
		this.previous = current;
		// Squares under a hand, or the arm behind it, count as moving even when it rests:
		// skin and sleeves can look like wood, but the hand detector sees them.
		this.handNear = false;
		if (this.hands) {
			const under = covered(this.hands.find(frame, now), homography(scale(this.corners, 1 / factor)), frame.width, frame.height);
			this.handNear = under.includes(1);
			for (let s = 0; s < SQUARES; s++) if (under[s]) this.since[s] = this.stirred[s] = now;
		}
		// So do squares under a head, an arm or a sleeve, which the hand detector does not see.
		const mask = this.persons?.find(frame, now);
		this.body = mask ? people(mask, homography(scale(this.corners, 1 / factor)), frame.width, frame.height) : new Uint8Array(SQUARES);
		if (this.body.includes(1)) this.handNear = true;
		for (let s = 0; s < SQUARES; s++) if (this.body[s]) this.since[s] = now;
		let unsettled = 0;
		for (let s = 0; s < SQUARES; s++) if (!this.settled(s)) unsettled++;
		if (unsettled > BUSY) {
			this.still = 0;
			this.readable = now;
			return;
		}
		this.still++;

		if (!this.reference) {
			// The reference needs every square settled, except those only a person covers (an arm resting
			// still at the board's edge, no hand at work): they get theirs once clear, and the rest of
			// the board can be read.
			let moving = 0;
			for (let s = 0; s < SQUARES; s++) if (!this.settled(s) && (!this.body[s] || now - this.stirred[s] < STILL)) moving++;
			if (moving > 0 || this.ticks < this.retry) return;
			const base = View.fromHomography(homography(scale(this.corners, 1 / factor)), frame.width, frame.height);
			// These checks are costly, so each runs once: the piece set's size (it does not change
			// during a game) and which corner is a1 (the rotation under which the game's position
			// fits the picture).
			this.pieces ??= measure(base, this.game.chess, current).size;
			if (!this.a1Checked) {
				this.a1Checked = true;
				if (this.turnToPosition(frame, factor)) return;
			}
			this.view = base.sized(this.pieces);
			// Lock only on a clean view of a position near the game's: not with a hand over the
			// board, and catching up on moves made before the app was looking.
			const seen = locate(this.game.chess, current, this.view, this.body.includes(1) ? this.body : undefined, this.blind);
			if (seen.foreign.length > 2) {
				this.status = 'Waiting for a clear view of the board…';
				this.retry = this.ticks + 6;
				return;
			}
			if (seen.moves.length > 0) await this.catchUp(seen.moves, video);
			this.reference = current;
			// A square or two that fit nothing (a reflection) get their reference once they do.
			this.valid.fill(1);
			for (const sq of seen.foreign) this.valid[index(sq)] = 0;
			for (let s = 0; s < SQUARES; s++) {
				this.blind[s] = this.settled(s) ? 0 : 1;
				if (this.blind[s]) this.valid[s] = 0;
			}
			const quiet = this.again && seen.moves.length === 0;
			this.again = false;
			if (!quiet) this.status = seen.moves.length > 0 ? `Caught up: ${seen.moves.map((m) => m.san).join(' ')}. ${this.turn} to move.` : `Position locked. ${this.turn} to move.`;
			return;
		}
		// A square a person covered at lock is clear at last. If it does not fit the game's position,
		// a move was made under the arm: lock again, so that it is caught up rather than taken in as
		// the square's first reference. Otherwise it gets its reference like any other (drift, adopt).
		const cleared: number[] = [];
		for (let s = 0; s < SQUARES; s++) if (this.blind[s] && this.settled(s)) cleared.push(s);
		if (cleared.length > 0) {
			const open = new Uint8Array(SQUARES);
			for (let s = 0; s < SQUARES; s++) open[s] = this.settled(s) ? 0 : 1;
			const odd = this.view ? new Set(foreign(this.view, position(this.game.chess), current, open).map(index)) : null;
			if (!odd || cleared.some((s) => odd.has(s))) {
				this.reference = null;
				this.last = null;
				this.pending = null;
				this.candidate = { key: '', hits: 0, at: 0 };
				this.again = true;
				return;
			}
			for (const s of cleared) this.blind[s] = 0;
		}

		// 3. Explain the change with a legal move, and insist on seeing it twice. Squares still
		// moving, or without a clean reference yet, are left out.
		const hidden = new Uint8Array(SQUARES);
		for (let s = 0; s < SQUARES; s++) hidden[s] = !this.settled(s) || !this.valid[s] ? 1 : 0;
		this.delta = change(current, this.reference, hidden);
		// Read around a hand that is elsewhere, but not while it is at work next to a square
		// that changed: the move may not be finished. A move already read with no hand at work
		// may be seen again then, if none of its squares is next to the hand: with a hand over
		// the board most of the time, it would otherwise wait for the next move to pile on.
		const gate = sensitivity(this.delta, this.settings.threshold);
		const near = (s: number) => {
			for (let t = 0; t < SQUARES; t++) if (!this.settled(t) && adjacent(s, t)) return true;
			return false;
		};
		let busy = false;
		for (let s = 0; s < SQUARES && !busy; s++) busy = this.delta[s] >= gate && near(s);
		if (busy && !(this.candidate.hits > 0 && !/^[~?<]/.test(this.candidate.key))) return;
		const result = infer(this.game.chess, this.delta, this.settings.threshold, this.view ?? undefined, { current, reference: this.reference, hidden });
		// Nor when what the hand is doing touches the move: a change next to the hand that is also next
		// to the move may be the move itself unfinished (a capture under way), or be taken in with it.
		const foot = plies(result).flatMap((m) => footprint(m).map(index));
		if (busy && (meaning(result) !== this.candidate.key || foot.some(near) || foot.some((f) => this.delta.some((d, s) => d >= gate && near(s) && adjacent(f, s))))) return;
		if (result.kind === 'none' || result.kind === 'adjusted' || result.kind === 'unknown') {
			if (await this.reconsider(current, result.kind === 'unknown' ? result.squares : null, video)) return;
		}
		if (result.kind === 'none' || result.kind === 'adjusted') {
			this.pending = null;
			this.candidate = { key: '', hits: 0, at: 0 };
			// Piece height barely shows on the start position (each piece only hides its own side):
			// measure the set once more a few moves in, in a quiet moment with nothing over the board.
			if (!this.remeasured && this.game.entries.length >= REMEASURE && !this.handNear && this.view && this.valid.every((v, s) => v === 1 && this.settled(s))) {
				this.remeasured = true;
				this.pieces = measure(this.view, this.game.chess, current).size;
				this.view = this.view.sized(this.pieces);
			}
			// Nothing happened: let the reference follow slow lighting drift so it never
			// accumulates into a phantom change over a long game, and fill in squares that were
			// covered when the last move was recorded once they are clear.
			const stray = this.view && this.valid.includes(0) ? new Set(foreign(this.view, position(this.game.chess), current).map(index)) : null;
			for (let s = 0; s < SQUARES; s++) {
				if (hidden[s] && (this.valid[s] || !this.settled(s) || stray?.has(s))) continue;
				// Only slow drift: a change too small to read that came in at once (a head or a chin on a
				// hand resting at the board's edge) is left out, or its leaving would look like a move.
				if (result.kind === 'none' && this.valid[s] && this.delta[s] >= gate * 0.5) continue;
				for (let k = s * 4; k < s * 4 + 4; k++) this.reference[k] = this.valid[s] ? this.reference[k] + (current[k] - this.reference[k]) * ADAPT : current[k];
				this.valid[s] = 1;
			}
			return;
		}
		const key =
			result.kind === 'move'
				? result.move.san
				: result.kind === 'pair'
					? `${result.moves[0].san} ${result.moves[1].san}`
					: result.kind === 'takeback'
						? '<'
						: result.guess
							? `~${result.guess.map((m) => m.san).join(' ')}` // the changed squares flicker at the gate; the guess is what must hold
							: `?${result.squares.join('')}`;
		this.candidate = key === this.candidate.key ? { key, hits: this.candidate.hits + 1, at: this.candidate.at } : { key, hits: 1, at: now };
		const held = now - this.candidate.at >= PERSIST;
		if (result.kind !== 'unknown') this.realigned = false;
		if (result.kind === 'unknown') {
			// Far more changed squares than any move touches: the board outline has probably
			// slipped (a sudden camera jump), so check it with a full search now.
			if (result.squares.length > 8) this.disputed = true;
			// Re-aligned, still, and the kept reference still does not fit: it was captured
			// misaligned. Read the board again.
			if (this.realigned && result.squares.length > 4 && now - this.candidate.at >= PERSIST * 2) {
				this.realigned = false;
				this.reference = null;
				this.last = null;
				return;
			}
			if (held) this.pending = result;
			// Moves the picture cannot tell apart: once the tie has held, take the most plausible
			// rather than stall (later moves would pile onto the unexplained change).
			if (!result.guess || !held) return;
		}
		// A clear-cut reading is recorded at once; otherwise it must repeat. Taking a move back on
		// the board is rarer and more consequential: it must hold for a while.
		const sure = (result.kind === 'move' || result.kind === 'pair') && result.sure;
		// The re-check just removed this very reading as not played: only a clear-cut one may bring it back.
		const rejected = this.rejected && this.rejected.key === key.replace(/^~/, '') && now - this.rejected.at < REJECTED;
		if (rejected && !sure) return;
		if (result.kind === 'takeback' ? now - this.candidate.at < TAKEBACK : !sure && (this.candidate.hits < CONFIRM || now - this.candidate.at < SETTLE)) return;

		this.busy = true;
		const prior = Float32Array.from(this.reference);
		const before = position(this.game.chess);
		try {
			if (result.kind === 'takeback') {
				const entry = this.game.undo();
				if (entry) {
					this.persist(undefined, entry.ply);
					this.status = `${entry.san} taken back on the board. ${this.turn} to move.`;
				}
			} else {
				const image = await snapshot(video, this.settings.width, this.settings.quality, this.turned);
				const moves = result.kind === 'pair' ? result.moves : result.kind === 'unknown' ? result.guess! : [result.move];
				let last = '';
				for (const m of moves) {
					const entry = this.game.play(m, image);
					this.persist({ ply: entry.ply, image });
					last = `${entry.ply}. ${entry.san}`;
				}
				this.status = this.game.over
					? `Game over: ${this.game.result()}`
					: result.kind === 'pair'
						? `${moves[0].san} and ${moves[1].san} recorded. ${this.turn} to move.`
						: `${last} recorded. ${this.turn} to move.`;
			}
			const valid = Uint8Array.from(this.valid);
			this.last =
				result.kind === 'takeback'
					? null
					: {
							reference: prior,
							valid,
							plies: result.kind === 'pair' ? 2 : result.kind === 'unknown' ? result.guess!.length : 1,
							meaning: result.kind === 'unknown' ? result.guess!.map((m) => m.san).join(' ') : meaning(result),
							key: '',
							hits: 0
						};
			// Beside a hand at work, what else changed is probably its move under way: keep seeing it,
			// but not what the recorded move changes itself (a piece's head may reach two squares back).
			const moved = busy && this.view ? this.view.difference(before, position(this.game.chess)).changed : null;
			this.adopt(current, before, busy ? this.delta.map((d, s) => (d >= gate && !(moved && moved[s] >= 0.25) ? 1 : 0)) : undefined);
			this.pending = null;
			this.candidate = { key: '', hits: 0, at: 0 };
			this.still = 0;
		} catch (e) {
			this.error = e instanceof Error ? e.message : String(e);
		} finally {
			this.busy = false;
		}
	}

	/**
	 * Take `current` as the reference for the position now recorded. Squares a hand still
	 * covers (moving, or not a mix of board and piece colours) get no reference yet; they are
	 * filled in once clear. Squares in `other` (changed, but not by the recorded move) are
	 * treated like covered ones, so their change is still seen afterwards.
	 */
	private adopt(current: Features, before?: Position, other?: ArrayLike<number>): void {
		const after = position(this.game.chess);
		const stray = this.view ? new Set(foreign(this.view, after, current).map(index)) : new Set<number>();
		// Squares the recorded change touched, and their neighbours (a piece's head covers the
		// square behind it): their old appearance no longer holds.
		const touched = new Set<number>();
		if (before) {
			for (const sq of new Set([...before.keys(), ...after.keys()])) {
				if (before.get(sq) === after.get(sq)) continue;
				for (let t = 0; t < SQUARES; t++) if (adjacent(sq, t)) touched.add(t);
			}
		}
		const next = Float32Array.from(current);
		for (let s = 0; s < SQUARES; s++) {
			if (this.settled(s) && !stray.has(s) && !(other?.[s] && !touched.has(s))) {
				this.valid[s] = 1;
				continue;
			}
			// Covered right now: what it looked like before still holds unless the recorded move
			// changed it. Keeping it means a move made under or beside a resting hand is still seen
			// as a change once the hand goes, instead of being absorbed.
			if (before && this.reference && this.valid[s] && !touched.has(s)) {
				for (let k = s * 4; k < s * 4 + 4; k++) next[k] = this.reference[k];
				this.valid[s] = 1;
			} else this.valid[s] = 0;
		}
		this.reference = next;
	}

	/**
	 * Relabel the corners so a1 is where the game's position fits the picture best, if another
	 * rotation fits clearly better than the current labels (mid-game, or after the camera moved
	 * round the table). Returns true when the labels changed.
	 */
	private turnToPosition(frame: ImageData, factor: number): boolean {
		const pos = position(this.game.chess);
		const buffer = new Uint8ClampedArray(BOARD * BOARD * 4);
		const scores = [0, 1, 2, 3].map((r) => {
			const corners = scale([...this.corners.slice(r), ...this.corners.slice(0, r)], 1 / factor);
			const H = homography(corners);
			warp(frame, H, BOARD, buffer);
			const f = features(buffer, BOARD);
			const view = View.fromHomography(H, frame.width, frame.height).sized(this.pieces ?? { r: 1, h: 1 });
			return Array.from(appearance(view, pos, f)).reduce((t, v) => t + Math.min(v, 140 * 140 * 3), 0);
		});
		const best = scores.indexOf(Math.min(...scores));
		if (best === 0 || scores[best] > scores[0] * 0.8) return false;
		this.corners = [...this.corners.slice(best), ...this.corners.slice(0, best)];
		this.tracker?.dispose();
		this.previous = null;
		this.recent = [];
		return true;
	}

	/** Record moves found to have been played before the board was locked. */
	private async catchUp(moves: Move[], video: HTMLVideoElement): Promise<void> {
		this.busy = true;
		try {
			const image = await snapshot(video, this.settings.width, this.settings.quality, this.turned);
			for (const m of moves) {
				const entry = this.game.play(m, image);
				this.persist({ ply: entry.ply, image });
			}
		} finally {
			this.busy = false;
		}
	}

	/**
	 * Re-read the last commit against the frame before it, from the position before it.
	 * Once whatever covered the board is gone, a commit nothing supports is removed and one
	 * a different move explains better is replaced; while something unexplained is still on
	 * the board (`busy`: those squares), only "nothing was played" or a revision that explains
	 * a change next to the commit itself (castling finished after the king was read) may.
	 * Needs two equal readings.
	 */
	private async reconsider(current: Features, busy: Square[] | null, video: HTMLVideoElement): Promise<boolean> {
		const last = this.last;
		if (!last || !this.view) return false;
		const hidden = new Uint8Array(SQUARES);
		for (let s = 0; s < SQUARES; s++) hidden[s] = !this.settled(s) || !last.valid[s] ? 1 : 0;
		// The commit cannot be judged while its own squares are out of sight.
		const own = this.game.chess.history({ verbose: true }).slice(-last.plies);
		if (own.some((m) => footprint(m).some((sq) => hidden[index(sq)]))) return false;
		const r = review(this.game.chess, last.plies, change(current, last.reference, hidden), this.settings.threshold, this.view, {
			current,
			reference: last.reference,
			hidden
		});
		const m = meaning(r);
		const extended = r.kind === 'pair' && r.moves[0].san === last.meaning;
		const revised = r.kind === 'pair' ? r.moves : r.kind === 'move' ? [r.move] : [];
		const committed = this.game.chess.history({ verbose: true }).slice(-last.plies);
		const allowed =
			r.kind === 'none' || (revised.length > 0 && (!busy || local(busy, [...committed, ...revised])));
		// The board has caught up with the commit next to its own squares (the rook arriving after
		// castling was read from the king): the change since then is the commit itself.
		if (m === last.meaning && busy && local(busy, committed)) {
			this.adopt(current);
			this.candidate = { key: '', hits: 0, at: 0 };
			this.pending = null;
			return true;
		}
		if (m === last.meaning || extended || !allowed) {
			last.key = '';
			last.hits = 0;
			return false;
		}
		last.hits = m === last.key ? last.hits + 1 : 1;
		last.key = m;
		if (last.hits < CONFIRM) return false;
		this.busy = true;
		const before = position(this.game.chess);
		try {
			const removed: string[] = [];
			for (let k = 0; k < last.plies; k++) {
				const entry = this.game.undo();
				if (!entry) break;
				removed.unshift(entry.san);
				this.persist(undefined, entry.ply);
			}
			const moves = r.kind === 'pair' ? r.moves : r.kind === 'move' ? [r.move] : [];
			if (moves.length > 0) {
				const image = await snapshot(video, this.settings.width, this.settings.quality, this.turned);
				for (const mv of moves) {
					const entry = this.game.play(mv, image);
					this.persist({ ply: entry.ply, image });
				}
			}
			this.last = moves.length > 0 ? { reference: last.reference, valid: last.valid, plies: moves.length, meaning: m, key: '', hits: 0 } : null;
			this.adopt(current, before);
			this.pending = null;
			this.candidate = { key: '', hits: 0, at: 0 };
			this.status =
				moves.length > 0
					? `Corrected ${removed.join(' ')} to ${moves.map((x) => x.san).join(' ')}. ${this.turn} to move.`
					: `${removed.join(' ')} was not played; removed. ${this.turn} to move.`;
			if (moves.length === 0) this.rejected = { key: removed.join(' '), at: this.now };
		} catch (e) {
			this.error = e instanceof Error ? e.message : String(e);
		} finally {
			this.busy = false;
		}
		return true;
	}

	/** Frames between background correction searches while tracking (about four seconds). */
	private static readonly CORRECT_EVERY = 50;
	private correction: Search | null = null;
	private correctionVotes: Point[][] = [];
	/** The last correction search disagreed with the tracked board: search again straight away. */
	private disputed = false;
	/** Background searches in a row that found no board. */
	private searchMisses = 0;
	/** The board was re-aligned with the reference kept; not yet confirmed that it fits. */
	private realigned = false;
	/** MediaPipe's hand landmarker once loaded; null while loading or if unavailable. */
	hands: HandFinder | null = null;
	/** Person segmentation (heads, arms, sleeves); null while loading or if unavailable. */
	persons: PersonFinder | null = null;
	/** Squares a person covers in the current frame. */
	private body: Uint8Array = new Uint8Array(SQUARES);
	/** Per square, the last time it showed motion or lay under a hand (not merely under a person). */
	private stirred = new Float64Array(SQUARES);
	/** Squares a person covered when the board was locked, not seen clear since. */
	private blind = new Uint8Array(SQUARES);
	/** The board is being locked again because such a square came clear. */
	private again = false;
	/** The piece set's size relative to a tournament set, measured once per game being followed. */
	private pieces: { r: number; h: number } | null = null;
	/** Whether a detected hand is over the board in the current frame. */
	private handNear = false;
	/** The last reading the re-check removed as not played, and when. */
	private rejected: { key: string; at: number } | null = null;
	/** Whether the piece size has been measured again a few moves into the game. */
	private remeasured = false;
	/** Whether a1 has been checked against the position since tracking started. */
	private a1Checked = false;
	/** Tick before which locking is not tried again (it found a hand over the board). */
	private retry = 0;
	/** When each square last moved (clock ms). */
	private since = new Float64Array(SQUARES);
	/** Recent frames' features, to measure motion against the frame about GAP ms back. */
	private recent: { t: number; f: Features }[] = [];
	/** The current frame's time, and since when enough of the board has been still to read. */
	private now = 0;
	private readable = 0;
	/** Time source: the camera's frames arrive in real time; replays substitute the video's own clock. */
	clock: () => number = () => performance.now();

	private settled(s: number): boolean {
		return this.now - this.since[s] >= STILL;
	}
	/** Squares of the reference that hold a clean view (not covered when it was taken). */
	private valid = new Uint8Array(SQUARES).fill(1);

	private correct(frame: ImageData, factor: number, moved: number): void {
		if (!this.tracker) return;
		if (!this.correction) {
			// Every few seconds, or straight away while the last search disagreed with the tracked board.
			if (this.correctionVotes.length === 0 && !this.disputed && this.ticks % Session.CORRECT_EVERY !== 0) return;
			const gray = this.gray(frame);
			this.correction = this.tracker.search(gray);
			gray.delete();
			return;
		}
		if (!this.correction.step(12).done) return;
		const found = this.correction.result;
		this.correction = null;
		if (!found || found.quality < GOOD) {
			// Several searches in a row without a board while flow cannot follow it either: it is
			// out of view (camera knocked away, board covered). Find it again from scratch.
			if (++this.searchMisses >= 3 && this.lost > 0) this.recover();
			return;
		}
		this.searchMisses = 0;
		const current = scale(this.corners, 1 / factor);
		const next = Tracker.labels(found.corners, current);
		const cell = side(current) / 8;
		const offset = apart(next, current) / cell;
		// A search on a small, partly covered board wobbles by about a tenth of a square: that is
		// noise, not a misaligned board.
		if (offset < 0.2) {
			this.correctionVotes = [];
			this.disputed = false;
			this.tracker.hold(found.quality);
			return; // already right
		}
		this.disputed = true;
		// Every correction must be confirmed by a second search agreeing with it: one search
		// alone is too noisy to move the board (and re-reading it can swallow a move).
		const agree = this.correctionVotes.some((q) => apart(q, next) / cell < 0.15);
		this.correctionVotes = [next, ...this.correctionVotes].slice(0, 2);
		if (!agree) return;
		// The game's position must fit the picture clearly better under the new outline: a search
		// can lock onto a grid shifted by a row (all pieces on the wrong squares), while a real
		// camera move makes the old outline fit badly.
		if (!this.fitsBetter(frame, current, next)) {
			this.correctionVotes = [];
			this.disputed = false;
			return;
		}
		// A small correction waits until the board is still with nothing pending, so no move is
		// absorbed. Off by more than half a square (agreed by two searches), no move can be read
		// anyway: apply it as soon as the camera is not panning.
		const pending = this.candidate.key !== '';
		if (moved > CAMERA || (offset <= 0.6 && (pending || this.now - this.readable < STILL))) return;
		this.correctionVotes = [];
		this.disputed = false;
		this.tracker.hold(found.quality);
		this.corners = scale(next, factor);
		this.tracker.dispose();
		this.previous = null;
		this.recent = [];
		const H = homography(scale(this.corners, 1 / factor));
		this.view = View.fromHomography(H, frame.width, frame.height).sized(this.pieces ?? { r: 1, h: 1 });
		// The reference describes the board, not the picture: after a pure camera move it still
		// holds, and keeping it means a move made while the board was misaligned is still read.
		// Whether it was itself captured misaligned shows once the board is still (see tick).
		this.realigned = true;
		this.status = `Board re-aligned. ${this.turn} to move.`;
	}

	/** Whether the game's position fits `frame` clearly better on outline `next` than on `current` (both in frame pixels). */
	private fitsBetter(frame: ImageData, current: Point[], next: Point[]): boolean {
		const pos = position(this.game.chess);
		const buffer = new Uint8ClampedArray(BOARD * BOARD * 4);
		const score = (corners: Point[]) => {
			const H = homography(corners);
			warp(frame, H, BOARD, buffer);
			const view = View.fromHomography(H, frame.width, frame.height).sized(this.pieces ?? { r: 1, h: 1 });
			return Array.from(appearance(view, pos, features(buffer, BOARD))).reduce((t, v) => t + Math.min(v, 140 * 140 * 3), 0);
		};
		return score(next) < score(current) * 0.85;
	}

	/** Damp jitter between successive detections; jump when the board clearly moved. */
	private smooth(next: Point[]): Point[] {
		if (this.corners.length !== 4) return next;
		const limit = this.size.width * 0.05;
		const close = next.every((p, i) => Math.hypot(p.x - this.corners[i].x, p.y - this.corners[i].y) < limit);
		if (!close) return next;
		return this.corners.map((c, i) => ({ x: (c.x + next[i].x) / 2, y: (c.y + next[i].y) / 2 }));
	}
}

/** One session for the whole app, so the camera keeps running while other screens are open. */
export const session = new Session();
