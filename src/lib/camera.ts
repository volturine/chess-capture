export async function open(deviceId?: string): Promise<MediaStream> {
	if (!navigator.mediaDevices?.getUserMedia) {
		throw new Error('this page must be opened over HTTPS for the browser to expose the camera');
	}
	return navigator.mediaDevices.getUserMedia({
		audio: false,
		video: {
			...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: 'environment' } }),
			width: { ideal: 1920 },
			height: { ideal: 1080 }
		}
	});
}

/** Video inputs; labels are only available once permission has been granted. */
export async function cameras(): Promise<MediaDeviceInfo[]> {
	const all = await navigator.mediaDevices.enumerateDevices();
	return all.filter((d) => d.kind === 'videoinput');
}

export function close(stream: MediaStream | null): void {
	stream?.getTracks().forEach((t) => t.stop());
}

/**
 * JPEG snapshot of the current video frame, downscaled to `width` pixels across the
 * video and turned by `quarters` × 90° clockwise so it matches the viewfinder.
 */
export function snapshot(video: HTMLVideoElement, width: number, quality: number, quarters = 0): Promise<Blob> {
	const ratio = Math.min(1, width / video.videoWidth);
	const w = Math.round(video.videoWidth * ratio);
	const h = Math.round(video.videoHeight * ratio);
	const canvas = document.createElement('canvas');
	const odd = quarters % 2 === 1;
	canvas.width = odd ? h : w;
	canvas.height = odd ? w : h;
	const ctx = canvas.getContext('2d')!;
	ctx.translate(canvas.width / 2, canvas.height / 2);
	ctx.rotate((quarters * Math.PI) / 2);
	ctx.drawImage(video, -w / 2, -h / 2, w, h);
	return new Promise((resolve, reject) =>
		canvas.toBlob(
			(blob) => (blob ? resolve(blob) : reject(new Error('snapshot failed'))),
			'image/jpeg',
			quality
		)
	);
}
