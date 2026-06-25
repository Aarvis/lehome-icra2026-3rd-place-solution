import { useEffect, useMemo, useRef, useState } from 'react';

type ToolStatus = {
  available: boolean;
  label: string;
  path: string | null;
};

type DeviceInfo = {
  model: string | null;
  serial: string;
  state: string;
  summary: string;
  transportId: string | null;
};

type ResolutionOption = {
  fpsOptions: number[];
  height: number | null;
  key: string;
  label: string;
  width: number | null;
};

type CameraOption = {
  facing: 'back' | 'external' | 'front' | 'unknown';
  id: string;
  label: string;
  sizes: ResolutionOption[];
};

type PreviewState = {
  active: boolean;
  config: {
    cameraId: string;
    fps: number;
    serial: string;
    sizeKey: string;
  } | null;
};

type SavedClip = {
  appPath: string;
  durationSeconds: number;
  filename: string;
  garmentLabel: string;
  height: number | null;
  id: string;
  requestedFps: number;
  resolutionLabel: string;
  savedAtIso: string;
  width: number | null;
};

type StatusResponse = {
  companion: {
    activity: string;
    packageName: string;
    port: number;
  };
  devices: DeviceInfo[];
  errors: string[];
  platform: string;
  preview: PreviewState;
  recordingsRoot: string;
  tools: {
    adb: ToolStatus;
  };
};

type CamerasResponse = {
  cameras: CameraOption[];
};

type RecentRecordingsResponse = {
  clips: SavedClip[];
  todayDurationSeconds: number;
};

type RecordingState = 'idle' | 'paused' | 'processing' | 'recording';

type RecorderSession = {
  chunks: Blob[];
  discardOnStop: boolean;
  mimeType: string;
  recorder: MediaRecorder;
  stopPromise: Promise<Blob | null>;
  stopRequested: boolean;
  stream: MediaStream;
};

type QueuedClipSave = {
  blobPromise: Promise<Blob | null>;
  durationMilliseconds: number;
  fps: number;
  garmentName: string;
  height: number | null;
  resolutionLabel: string;
  width: number | null;
};

type EncodedStreamPacket = {
  header: Record<string, unknown>;
  payload: Uint8Array<ArrayBufferLike>;
  remaining: Uint8Array<ArrayBufferLike>;
  type: number;
};

const streamHeaderDecoder = new TextDecoder();

function normalizeGarmentName(value: string) {
  return value.trim().replace(/\s+/g, ' ');
}

function formatDuration(totalSeconds: number) {
  const safeSeconds = Math.max(0, Math.floor(totalSeconds));
  const hours = Math.floor(safeSeconds / 3600);
  const minutes = Math.floor((safeSeconds % 3600) / 60);
  const seconds = safeSeconds % 60;
  return `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}:${seconds
    .toString()
    .padStart(2, '0')}`;
}

function wait(milliseconds: number) {
  return new Promise<void>((resolve) => {
    window.setTimeout(resolve, milliseconds);
  });
}

function concatUint8Arrays(left: Uint8Array<ArrayBufferLike>, right: Uint8Array<ArrayBufferLike>) {
  const rightCopy = new Uint8Array(right.byteLength);
  rightCopy.set(right);
  const merged = new Uint8Array(left.length + right.length);
  merged.set(left, 0);
  merged.set(rightCopy, left.length);
  return merged;
}

function parseNextStreamPacket(buffer: Uint8Array<ArrayBufferLike>): EncodedStreamPacket | null {
  const prefixLength = 13;
  if (buffer.length < prefixLength) {
    return null;
  }

  const magic = String.fromCharCode(buffer[0], buffer[1], buffer[2], buffer[3]);
  if (magic !== 'LHM1') {
    throw new Error('Encoded preview stream lost sync.');
  }

  const type = buffer[4];
  const headerLength = new DataView(buffer.buffer, buffer.byteOffset + 5, 4).getUint32(0, false);
  const payloadLength = new DataView(buffer.buffer, buffer.byteOffset + 9, 4).getUint32(0, false);
  const totalLength = prefixLength + headerLength + payloadLength;

  if (buffer.length < totalLength) {
    return null;
  }

  const headerBytes = buffer.slice(prefixLength, prefixLength + headerLength);
  const payload = buffer.slice(prefixLength + headerLength, totalLength);
  const remaining = buffer.slice(totalLength);
  return {
    header: JSON.parse(streamHeaderDecoder.decode(headerBytes)) as Record<string, unknown>,
    payload,
    remaining,
    type,
  };
}

function isToday(isoString: string) {
  const value = new Date(isoString);
  const now = new Date();
  return (
    value.getFullYear() === now.getFullYear() &&
    value.getMonth() === now.getMonth() &&
    value.getDate() === now.getDate()
  );
}

function sumTodayDurationSeconds(clips: SavedClip[]) {
  return clips.reduce((total, clip) => total + (isToday(clip.savedAtIso) ? clip.durationSeconds : 0), 0);
}

function shortenPath(value: string) {
  if (value.length <= 72) {
    return value;
  }

  return `${value.slice(0, 28)}...${value.slice(-28)}`;
}

function pickRecorderMimeType() {
  const candidates = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];

  for (const candidate of candidates) {
    if (MediaRecorder.isTypeSupported(candidate)) {
      return candidate;
    }
  }

  return '';
}

async function fetchJson<T>(input: RequestInfo, init?: RequestInit): Promise<T> {
  const response = await fetch(input, init);

  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as { error?: string } | null;
    throw new Error(payload?.error ?? `Request failed with status ${response.status}.`);
  }

  return (await response.json()) as T;
}

export default function App() {
  const previewCanvasRef = useRef<HTMLCanvasElement>(null);
  const recorderSessionRef = useRef<RecorderSession | null>(null);
  const saveQueueRef = useRef<QueuedClipSave[]>([]);
  const saveQueueWorkerRef = useRef<Promise<void> | null>(null);
  const previewAbortRef = useRef<AbortController | null>(null);
  const decoderRef = useRef<VideoDecoder | null>(null);
  const elapsedBaseMsRef = useRef(0);
  const elapsedStartedAtRef = useRef<number | null>(null);
  const countdownTokenRef = useRef(0);

  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [cameras, setCameras] = useState<CameraOption[]>([]);
  const [savedClips, setSavedClips] = useState<SavedClip[]>([]);
  const [todayDurationSeconds, setTodayDurationSeconds] = useState(0);
  const [garmentName, setGarmentName] = useState('');
  const [selectedSerial, setSelectedSerial] = useState('');
  const [selectedCameraId, setSelectedCameraId] = useState('');
  const [selectedResolutionKey, setSelectedResolutionKey] = useState('');
  const [fpsInput, setFpsInput] = useState('');
  const [countdownSecondsInput, setCountdownSecondsInput] = useState('3');
  const [recordingState, setRecordingState] = useState<RecordingState>('idle');
  const [elapsedMilliseconds, setElapsedMilliseconds] = useState(0);
  const [countdownValue, setCountdownValue] = useState<number | null>(null);
  const [statusMessage, setStatusMessage] = useState(
    'Connect the Android phone, open the companion app, then start the back-camera stream.'
  );
  const [streamVersion, setStreamVersion] = useState(0);
  const [loadingStatus, setLoadingStatus] = useState(true);
  const [loadingCameras, setLoadingCameras] = useState(false);
  const [pendingSaveCount, setPendingSaveCount] = useState(0);
  const [backgroundSaving, setBackgroundSaving] = useState(false);
  const [working, setWorking] = useState(false);

  const selectedDevice = status?.devices.find((device) => device.serial === selectedSerial) ?? null;
  const selectedCamera = cameras.find((camera) => camera.id === selectedCameraId) ?? null;
  const resolutionOptions = useMemo<ResolutionOption[]>(() => selectedCamera?.sizes ?? [], [selectedCamera]);
  const selectedResolution =
    resolutionOptions.find((option) => option.key === selectedResolutionKey) ?? resolutionOptions[0] ?? null;
  const requestedFps = Number.parseInt(fpsInput, 10);
  const requestedCountdownSeconds = Number.parseInt(countdownSecondsInput, 10);
  const availableFpsOptions = selectedResolution?.fpsOptions.length ? selectedResolution.fpsOptions : [30];
  const requestedFpsValue = Number.isFinite(requestedFps) ? requestedFps : availableFpsOptions[0];
  const countdownOptions = [1, 2, 3];
  const countdownSecondsValue = countdownOptions.includes(requestedCountdownSeconds) ? requestedCountdownSeconds : 3;
  const countdownButtonLabel = `${countdownSecondsValue}s`;
  const fpsValidationMessage =
    selectedResolution && availableFpsOptions.length > 0
      ? availableFpsOptions.includes(requestedFpsValue)
        ? null
        : `This size supports ${availableFpsOptions.join(', ')} FPS on the phone.`
      : null;
  const previewActive = Boolean(status?.preview.active);
  const clipCountForGarment = savedClips.filter(
    (clip) => clip.garmentLabel === normalizeGarmentName(garmentName)
  ).length;
  const hasAdb = Boolean(status?.tools.adb.available);
  const saveQueueLabel = pendingSaveCount
    ? backgroundSaving
      ? `${pendingSaveCount} save${pendingSaveCount === 1 ? '' : 's'} in progress`
      : `${pendingSaveCount} save${pendingSaveCount === 1 ? '' : 's'} queued`
    : 'Queue empty';
  const companionSummary = status
    ? `${status.companion.packageName} on phone / localhost:${status.companion.port} via adb forward`
    : 'Loading companion bridge...';

  useEffect(() => {
    const intervalId = window.setInterval(() => {
      void refreshStatus(false);
    }, 5000);

    void refreshStatus(true);
    void refreshRecentClips();

    return () => {
      window.clearInterval(intervalId);
      countdownTokenRef.current += 1;
    };
  }, []);

  useEffect(() => {
    if (status?.devices.length && !status.devices.some((device) => device.serial === selectedSerial)) {
      setSelectedSerial(status.devices[0].serial);
    }

    if (!status?.devices.length) {
      setSelectedSerial('');
      setCameras([]);
      setSelectedCameraId('');
      setSelectedResolutionKey('');
    }
  }, [selectedSerial, status]);

  useEffect(() => {
    if (!selectedSerial) {
      return;
    }

    void loadCameras(selectedSerial);
  }, [selectedSerial]);

  useEffect(() => {
    if (cameras.length > 0 && !cameras.some((camera) => camera.id === selectedCameraId)) {
      setSelectedCameraId(cameras[0].id);
    }

    if (cameras.length === 0) {
      setSelectedCameraId('');
      setSelectedResolutionKey('');
    }
  }, [cameras, selectedCameraId]);

  useEffect(() => {
    if (!selectedCamera) {
      setSelectedResolutionKey('');
      return;
    }

    const validKeys = new Set(selectedCamera.sizes.map((option) => option.key));
    if (!validKeys.has(selectedResolutionKey)) {
      setSelectedResolutionKey(selectedCamera.sizes[0]?.key ?? '');
    }
  }, [selectedCamera, selectedResolutionKey]);

  useEffect(() => {
    if (!selectedResolution) {
      setFpsInput('');
      return;
    }

    if (!availableFpsOptions.includes(requestedFpsValue)) {
      setFpsInput(String(availableFpsOptions[0]));
    }
  }, [availableFpsOptions, requestedFpsValue, selectedResolution]);

  useEffect(() => {
    if (recordingState !== 'recording') {
      setElapsedMilliseconds(getElapsedMilliseconds());
      return;
    }

    const intervalId = window.setInterval(() => {
      setElapsedMilliseconds(getElapsedMilliseconds());
    }, 250);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [recordingState]);

  useEffect(() => {
    async function startEncodedPreview() {
      if (!previewActive) {
        stopEncodedPreview();
        return;
      }

      if (!('VideoDecoder' in window) || !('EncodedVideoChunk' in window)) {
        setStatusMessage('This browser does not support WebCodecs. Use current Chrome or Edge.');
        return;
      }

      stopEncodedPreview();
      const abortController = new AbortController();
      previewAbortRef.current = abortController;
      let decoder: VideoDecoder | null = null;
      let waitingForKeyframe = true;

      const renderFrame = (frame: VideoFrame) => {
        const canvas = previewCanvasRef.current;
        if (!canvas) {
          frame.close();
          return;
        }

        if (canvas.width !== frame.displayWidth || canvas.height !== frame.displayHeight) {
          canvas.width = frame.displayWidth;
          canvas.height = frame.displayHeight;
        }

        const context = canvas.getContext('2d');
        if (context) {
          context.drawImage(frame, 0, 0, canvas.width, canvas.height);
        }
        frame.close();
      };

      try {
        const response = await fetch(`/api/preview/stream?ts=${streamVersion}`, {
          cache: 'no-store',
          signal: abortController.signal,
        });

        if (!response.ok || !response.body) {
          throw new Error('Encoded preview stream is not available.');
        }

        const reader = response.body.getReader();
        let pending: Uint8Array<ArrayBufferLike> = new Uint8Array(0);

        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            break;
          }

          pending = concatUint8Arrays(pending, value);

          while (true) {
            const packet = parseNextStreamPacket(pending);
            if (!packet) {
              break;
            }

            pending = packet.remaining;

            if (packet.type === 1) {
              const codec = String(packet.header.codec ?? 'avc1.640028');
              const width = Number(packet.header.width ?? selectedResolution?.width ?? 1280);
              const height = Number(packet.header.height ?? selectedResolution?.height ?? 720);

              decoder?.close();
              decoder = new VideoDecoder({
                error: (error) => {
                  setStatusMessage(error.message || 'Video decoder failed.');
                },
                output: renderFrame,
              });
              decoder.configure({
                codec,
                codedHeight: height,
                codedWidth: width,
                optimizeForLatency: true,
              });
              decoderRef.current = decoder;
              waitingForKeyframe = true;
              continue;
            }

            if (packet.type !== 2 || !decoder) {
              continue;
            }

            const isKeyFrame = Boolean(packet.header.keyFrame);
            if (waitingForKeyframe && !isKeyFrame) {
              continue;
            }

            waitingForKeyframe = false;
            decoder.decode(
              new EncodedVideoChunk({
                data: packet.payload,
                timestamp: Number(packet.header.timestampUs ?? 0),
                type: isKeyFrame ? 'key' : 'delta',
              })
            );
          }
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === 'AbortError')) {
          setStatusMessage(error instanceof Error ? error.message : 'Preview stream failed.');
        }
      } finally {
        decoder?.close();
        if (decoderRef.current === decoder) {
          decoderRef.current = null;
        }
      }
    }

    void startEncodedPreview();
    return () => {
      stopEncodedPreview();
    };
  }, [previewActive, selectedResolution?.height, selectedResolution?.width, streamVersion]);

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tagName = target?.tagName.toLowerCase();

      if (tagName === 'input' || tagName === 'select' || tagName === 'textarea') {
        return;
      }

      if (countdownValue !== null) {
        event.preventDefault();
        return;
      }

      if (event.code === 'Space') {
        event.preventDefault();
        void handlePrimaryAction();
        return;
      }

      if (event.key.toLowerCase() === 'r') {
        event.preventDefault();
        void resetCurrentClip();
        return;
      }

      if (event.key === 'Enter') {
        event.preventDefault();
        void saveCurrentClip();
      }
    };

    window.addEventListener('keydown', handler);
    return () => {
      window.removeEventListener('keydown', handler);
    };
  }, [
    countdownSecondsInput,
    countdownValue,
    recordingState,
    previewActive,
    garmentName,
    selectedCameraId,
    selectedResolutionKey,
    fpsInput,
  ]);

  async function refreshStatus(initialLoad: boolean) {
    if (initialLoad) {
      setLoadingStatus(true);
    }

    try {
      const nextStatus = await fetchJson<StatusResponse>('/api/status');
      setStatus(nextStatus);
    } catch (error) {
      setStatusMessage(error instanceof Error ? error.message : 'Unable to reach the local recorder server.');
    } finally {
      if (initialLoad) {
        setLoadingStatus(false);
      }
    }
  }

  async function refreshRecentClips() {
    try {
      const payload = await fetchJson<RecentRecordingsResponse>('/api/recordings/recent');
      setSavedClips(payload.clips);
      setTodayDurationSeconds(payload.todayDurationSeconds ?? sumTodayDurationSeconds(payload.clips));
    } catch {
      // Keep the current UI state if the recent list cannot be loaded.
    }
  }

  async function loadCameras(serial: string) {
    setLoadingCameras(true);
    setStatusMessage('Loading back-camera recording options from the phone over USB.');

    try {
      const payload = await fetchJson<CamerasResponse>(`/api/cameras?serial=${encodeURIComponent(serial)}`);
      const backCameras = payload.cameras.filter((camera) => camera.facing === 'back');
      setCameras(backCameras);
      setStatusMessage(
        backCameras.length
          ? 'Phone companion is reachable. Choose the back-camera resolution and FPS, then start the stream.'
          : 'No back camera is available from the phone companion.'
      );
    } catch (error) {
      setCameras([]);
      setStatusMessage(error instanceof Error ? error.message : 'Unable to load phone cameras.');
    } finally {
      setLoadingCameras(false);
    }
  }

  function stopEncodedPreview() {
    previewAbortRef.current?.abort();
    previewAbortRef.current = null;
    decoderRef.current?.close();
    decoderRef.current = null;
  }

  function getElapsedMilliseconds() {
    return elapsedBaseMsRef.current + (elapsedStartedAtRef.current ? Date.now() - elapsedStartedAtRef.current : 0);
  }

  function resetElapsedTracking() {
    elapsedBaseMsRef.current = 0;
    elapsedStartedAtRef.current = null;
    setElapsedMilliseconds(0);
  }

  function startElapsedTracking() {
    elapsedBaseMsRef.current = 0;
    elapsedStartedAtRef.current = Date.now();
    setElapsedMilliseconds(0);
  }

  function pauseElapsedTracking() {
    if (elapsedStartedAtRef.current === null) {
      return;
    }

    elapsedBaseMsRef.current += Date.now() - elapsedStartedAtRef.current;
    elapsedStartedAtRef.current = null;
    setElapsedMilliseconds(elapsedBaseMsRef.current);
  }

  function resumeElapsedTracking() {
    elapsedStartedAtRef.current = Date.now();
    setElapsedMilliseconds(elapsedBaseMsRef.current);
  }

  function finalizeElapsedTracking() {
    pauseElapsedTracking();
    return elapsedBaseMsRef.current;
  }

  function getClipStartError() {
    if (!previewActive) {
      return 'Start the phone preview before recording.';
    }

    if (!normalizeGarmentName(garmentName)) {
      return 'Enter a garment name before recording.';
    }

    return fpsValidationMessage;
  }

  async function runCountdown(label: string, seconds: number) {
    const token = countdownTokenRef.current + 1;
    countdownTokenRef.current = token;

    for (let step = seconds; step >= 1; step -= 1) {
      setCountdownValue(step);
      setStatusMessage(`${label} in ${step}...`);
      await wait(1000);

      if (countdownTokenRef.current !== token) {
        return false;
      }
    }

    setCountdownValue(null);
    return true;
  }

  async function handlePreviewStart() {
    if (!selectedSerial || !selectedCameraId || !selectedResolutionKey) {
      setStatusMessage('Choose a connected phone, back camera, resolution, and FPS before starting preview.');
      return;
    }

    setWorking(true);
    setStatusMessage('Starting the phone stream. Keep the companion app open and the phone unlocked.');

    try {
      await fetchJson<PreviewState>('/api/preview/start', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          cameraId: selectedCameraId,
          fps: requestedFpsValue,
          serial: selectedSerial,
          sizeKey: selectedResolutionKey,
        }),
      });
      setStreamVersion((current) => current + 1);
      setStatusMessage('Preview is live from the phone companion. Recording saves locally on this laptop.');
      await refreshStatus(false);
    } catch (error) {
      setStatusMessage(error instanceof Error ? error.message : 'Preview could not be started.');
    } finally {
      setWorking(false);
    }
  }

  async function handlePreviewStop() {
    countdownTokenRef.current += 1;
    setCountdownValue(null);
    setWorking(true);

    try {
      await fetchJson<PreviewState>('/api/preview/stop', { method: 'POST' });
      setStatusMessage('Preview stopped.');
      setStreamVersion((current) => current + 1);
      await refreshStatus(false);
    } catch (error) {
      setStatusMessage(error instanceof Error ? error.message : 'Preview could not be stopped.');
    } finally {
      setWorking(false);
    }
  }

  function createRecorderSession(): RecorderSession {
    const canvas = previewCanvasRef.current;

    if (!canvas || canvas.width === 0 || canvas.height === 0) {
      throw new Error('Preview canvas is not ready yet.');
    }

    const stream = canvas.captureStream(Math.max(1, requestedFpsValue));
    const mimeType = pickRecorderMimeType();
    const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    const chunks: Blob[] = [];
    const session: RecorderSession = {
      chunks,
      discardOnStop: false,
      mimeType: mimeType || recorder.mimeType || 'video/webm',
      recorder,
      stopPromise: Promise.resolve(null),
      stopRequested: false,
      stream,
    };

    session.stopPromise = new Promise<Blob | null>((resolve) => {
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          session.chunks.push(event.data);
        }
      };

      recorder.onerror = () => {
        resolve(null);
      };

      recorder.onstop = () => {
        session.stream.getTracks().forEach((track) => track.stop());
        resolve(
          session.discardOnStop
            ? null
            : new Blob(session.chunks, {
                type: session.mimeType,
              })
        );
      };
    });

    recorder.start(250);
    return session;
  }

  function stopRecorder(discard: boolean) {
    const session = recorderSessionRef.current;

    if (!session) {
      return Promise.resolve(null);
    }

    recorderSessionRef.current = null;
    session.discardOnStop = discard;

    if (!session.stopRequested && session.recorder.state !== 'inactive') {
      session.stopRequested = true;
      session.recorder.stop();
    }

    return session.stopPromise;
  }

  async function beginClip() {
    const clipStartError = getClipStartError();
    if (clipStartError) {
      setStatusMessage(clipStartError);
      return false;
    }

    const normalizedGarment = normalizeGarmentName(garmentName);
    try {
      recorderSessionRef.current = createRecorderSession();
      startElapsedTracking();
      setRecordingState('recording');
      setStatusMessage(`Recording ${normalizedGarment} on the laptop.`);
      return true;
    } catch (error) {
      setStatusMessage(error instanceof Error ? error.message : 'Recording could not be started.');
      return false;
    }
  }

  async function beginClipWithCountdown() {
    const clipStartError = getClipStartError();
    if (clipStartError) {
      setStatusMessage(clipStartError);
      return false;
    }

    if (!(await runCountdown('Recording starts', countdownSecondsValue))) {
      return false;
    }

    return beginClip();
  }

  async function handlePrimaryAction() {
    if (recordingState === 'processing' || countdownValue !== null) {
      return;
    }

    const session = recorderSessionRef.current;

    if (!session || recordingState === 'idle') {
      await beginClipWithCountdown();
      return;
    }

    if (recordingState === 'recording') {
      session.recorder.pause();
      pauseElapsedTracking();
      setRecordingState('paused');
      setStatusMessage('Recording paused.');
      return;
    }

    if (recordingState === 'paused') {
      if (!(await runCountdown('Recording resumes', countdownSecondsValue))) {
        return;
      }

      session.recorder.resume();
      resumeElapsedTracking();
      setRecordingState('recording');
      setStatusMessage('Recording resumed.');
    }
  }

  async function uploadClip(options: {
    blob: Blob;
    durationMilliseconds: number;
    fps: number;
    garmentName: string;
    height: number | null;
    resolutionLabel: string;
    width: number | null;
  }) {
    const formData = new FormData();
    const normalizedGarment = normalizeGarmentName(options.garmentName);

    formData.append('clip', options.blob, `${normalizedGarment || 'clip'}.webm`);
    formData.append('durationSeconds', String(Math.max(0, Math.round(options.durationMilliseconds / 1000))));
    formData.append('fps', String(options.fps));
    formData.append('garmentName', normalizedGarment);
    formData.append('height', String(options.height ?? ''));
    formData.append('resolutionLabel', options.resolutionLabel);
    formData.append('width', String(options.width ?? ''));

    return fetchJson<SavedClip>('/api/recordings', {
      method: 'POST',
      body: formData,
    });
  }

  function startSaveQueueWorker() {
    if (saveQueueWorkerRef.current) {
      return;
    }

    saveQueueWorkerRef.current = (async () => {
      setBackgroundSaving(true);

      while (saveQueueRef.current.length > 0) {
        const nextSave = saveQueueRef.current.shift();
        if (!nextSave) {
          continue;
        }

        try {
          const blob = await nextSave.blobPromise;
          if (!blob) {
            throw new Error('No clip data was produced.');
          }

          const savedClip = await uploadClip({
            blob,
            durationMilliseconds: nextSave.durationMilliseconds,
            fps: nextSave.fps,
            garmentName: nextSave.garmentName,
            height: nextSave.height,
            resolutionLabel: nextSave.resolutionLabel,
            width: nextSave.width,
          });

          setSavedClips((current) => [savedClip, ...current].slice(0, 18));
          setTodayDurationSeconds((current) => current + savedClip.durationSeconds);
        } catch (error) {
          setStatusMessage(
            error instanceof Error ? `Background save failed: ${error.message}` : 'Background save failed.'
          );
        } finally {
          setPendingSaveCount((current) => Math.max(0, current - 1));
        }
      }
    })().finally(() => {
      saveQueueWorkerRef.current = null;
      setBackgroundSaving(false);
      if (saveQueueRef.current.length > 0) {
        startSaveQueueWorker();
      }
    });
  }

  function enqueueClipSave(saveRequest: QueuedClipSave) {
    saveQueueRef.current.push(saveRequest);
    setPendingSaveCount((current) => current + 1);
    startSaveQueueWorker();
  }

  async function saveCurrentClip() {
    if (!recorderSessionRef.current || recordingState === 'processing' || countdownValue !== null) {
      return;
    }

    try {
      const durationMilliseconds = finalizeElapsedTracking();
      const normalizedGarment = normalizeGarmentName(garmentName);
      const blobPromise = stopRecorder(false);
      setRecordingState('idle');
      resetElapsedTracking();

      enqueueClipSave({
        blobPromise,
        durationMilliseconds,
        fps: requestedFpsValue,
        garmentName: normalizedGarment,
        height: previewCanvasRef.current?.height ?? selectedResolution?.height ?? null,
        resolutionLabel: selectedResolution?.label ?? 'Unknown',
        width: previewCanvasRef.current?.width ?? selectedResolution?.width ?? null,
      });
      setStatusMessage('Clip queued for background save. Press Space to start the next recording.');
    } catch (error) {
      setRecordingState('idle');
      resetElapsedTracking();
      setStatusMessage(error instanceof Error ? error.message : 'Clip could not be saved.');
    }
  }

  async function resetCurrentClip() {
    if (!recorderSessionRef.current || recordingState === 'processing' || countdownValue !== null) {
      return;
    }

    setRecordingState('processing');
    setStatusMessage('Discarding the current segment.');

    try {
      finalizeElapsedTracking();
      await stopRecorder(true);
      setRecordingState('idle');
      resetElapsedTracking();
      setStatusMessage('Current clip discarded.');
    } catch (error) {
      setRecordingState('idle');
      resetElapsedTracking();
      setStatusMessage(error instanceof Error ? error.message : 'Clip could not be discarded.');
    }
  }

  return (
    <div className="app-shell">
      <main className="page">
        <section className="hero panel">
          <div className="hero-copy">
            <p className="eyebrow">Lehome USB Camera Recorder</p>
            <h1>Laptop React app, phone companion over USB, recordings saved locally.</h1>
            <p className="hero-text">
              The phone companion now exposes only back-camera recording options. The laptop browser handles the
              preview, countdown, keyboard controls, and saves every clip on this laptop.
            </p>
          </div>

          <div className="hero-stats">
            <div className="stat-card">
              <span className="stat-label">Elapsed</span>
              <strong>{formatDuration(elapsedMilliseconds / 1000)}</strong>
            </div>
            <div className="stat-card">
              <span className="stat-label">State</span>
              <strong>{recordingState.toUpperCase()}</strong>
            </div>
            <div className="stat-card">
              <span className="stat-label">Today Recorded</span>
              <strong>{formatDuration(todayDurationSeconds)}</strong>
            </div>
            <div className="stat-card">
              <span className="stat-label">Save Queue</span>
              <strong>{saveQueueLabel}</strong>
            </div>
          </div>
        </section>

        <section className="layout">
          <div className="stack">
            <article className="panel preview-panel">
              <div className="panel-heading">
                <div>
                  <p className="panel-kicker">Phone Preview</p>
                  <h2>Direct stream in the browser</h2>
                </div>
                <span className={`badge ${previewActive ? 'badge-live' : 'badge-muted'}`}>
                  {previewActive ? 'LIVE' : 'OFFLINE'}
                </span>
              </div>

              <div className="preview-frame">
                <canvas ref={previewCanvasRef} className="preview-canvas" />
                {countdownValue !== null ? (
                  <div className="countdown-overlay">
                    <strong>{countdownValue}</strong>
                    <span>Recording starts after countdown</span>
                  </div>
                ) : null}
                {!previewActive ? (
                  <div className="preview-empty">
                    <strong>Preview not started</strong>
                    <span>Start the phone companion stream after selecting the device, back-camera resolution, and FPS.</span>
                  </div>
                ) : null}
              </div>

              <div className="status-strip">
                <strong>{statusMessage}</strong>
                <span>
                  Companion bridge: <code>{companionSummary}</code>
                </span>
              </div>

              <div className="button-row">
                <button
                  className="button accent"
                  disabled={!hasAdb || !selectedCameraId || !selectedResolutionKey || working}
                  onClick={() => void handlePreviewStart()}
                >
                  Start Preview
                </button>
                <button className="button ghost" disabled={!previewActive || working} onClick={() => void handlePreviewStop()}>
                  Stop Preview
                </button>
                <button className="button ghost" disabled={working} onClick={() => void refreshStatus(true)}>
                  Refresh USB Status
                </button>
              </div>
            </article>

            <article className="panel">
              <div className="panel-heading">
                <div>
                  <p className="panel-kicker">Capture Setup</p>
                  <h2>USB companion configuration</h2>
                </div>
                {loadingStatus ? <span className="small-note">Checking adb...</span> : null}
              </div>

              <div className="grid two-up">
                <label className="field">
                  <span>Garment Name</span>
                  <input
                    disabled={recordingState !== 'idle'}
                    placeholder="Example: Blue hoodie"
                    value={garmentName}
                    onChange={(event) => setGarmentName(event.target.value)}
                  />
                </label>

                <label className="field">
                  <span>Android Device</span>
                  <select
                    disabled={recordingState !== 'idle' || !status?.devices.length}
                    value={selectedSerial}
                    onChange={(event) => setSelectedSerial(event.target.value)}
                  >
                    {status?.devices.length ? null : <option value="">No USB phone found</option>}
                    {status?.devices.map((device) => (
                      <option key={device.serial} value={device.serial}>
                        {device.summary}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  <span>Phone Camera</span>
                  <select
                    disabled={recordingState !== 'idle' || loadingCameras || cameras.length <= 1}
                    value={selectedCameraId}
                    onChange={(event) => setSelectedCameraId(event.target.value)}
                  >
                    {cameras.length ? null : <option value="">No back camera available</option>}
                    {cameras.map((camera) => (
                      <option key={camera.id} value={camera.id}>
                        {camera.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  <span>Resolution</span>
                  <select
                    disabled={recordingState !== 'idle' || !selectedCamera}
                    value={selectedResolutionKey}
                    onChange={(event) => setSelectedResolutionKey(event.target.value)}
                  >
                    {resolutionOptions.length ? null : <option value="">No recording sizes available</option>}
                    {resolutionOptions.map((option) => (
                      <option key={option.key} value={option.key}>
                        {option.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  <span>FPS</span>
                  <select
                    disabled={recordingState !== 'idle' || !selectedResolution}
                    value={fpsInput}
                    onChange={(event) => setFpsInput(event.target.value)}
                  >
                    {availableFpsOptions.map((fpsOption) => (
                      <option key={fpsOption} value={fpsOption}>
                        {fpsOption} FPS
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  <span>Start Timer</span>
                  <select
                    disabled={recordingState !== 'idle'}
                    value={countdownSecondsInput}
                    onChange={(event) => setCountdownSecondsInput(event.target.value)}
                  >
                    {countdownOptions.map((seconds) => (
                      <option key={seconds} value={seconds}>
                        {seconds} second{seconds === 1 ? '' : 's'}
                      </option>
                    ))}
                  </select>
                </label>

                <div className="field field-readonly">
                  <span>Storage Root</span>
                  <code>{status?.recordingsRoot ?? 'Loading...'}</code>
                </div>
              </div>

              <div className="tool-grid">
                <div className={`tool-card ${hasAdb ? 'tool-ok' : 'tool-missing'}`}>
                  <strong>ADB</strong>
                  <span>{status?.tools.adb.path ?? 'Missing from PATH'}</span>
                </div>
                <div className="tool-card tool-ok">
                  <strong>Companion App</strong>
                  <span>{status?.companion.packageName ?? 'Loading...'}</span>
                </div>
                <div className="tool-card tool-ok">
                  <strong>Forwarded Port</strong>
                  <span>{status ? `localhost:${status.companion.port}` : 'Loading...'}</span>
                </div>
              </div>

              <div className="info-card">
                <p>
                  USB status: <strong>{selectedDevice ? selectedDevice.summary : 'No Android phone detected'}</strong>
                </p>
                <p>
                  Phone requirement: keep the companion app open and the phone unlocked while preview or recording is
                  active. Only back-camera video-friendly resolutions and FPS values are shown here.
                </p>
                <p>{fpsValidationMessage ?? 'The phone companion filters this list to supported back-camera recording options only.'}</p>
              </div>
            </article>
          </div>

          <div className="stack">
            <article className="panel">
              <div className="panel-heading">
                <div>
                  <p className="panel-kicker">Laptop Controls</p>
                  <h2>Recording workflow</h2>
                </div>
                <div className="shortcut-strip">
                  <span>Space</span>
                  <span>R</span>
                  <span>Enter</span>
                </div>
              </div>

              <div className="control-grid">
                <button
                  className="control-button control-primary"
                  disabled={!previewActive || working || countdownValue !== null}
                  onClick={() => void handlePrimaryAction()}
                >
                  <span>Space</span>
                  <strong>
                    {recordingState === 'idle'
                      ? `Start Recording (${countdownButtonLabel})`
                      : recordingState === 'recording'
                        ? 'Pause Recording'
                        : recordingState === 'paused'
                          ? `Resume Recording (${countdownButtonLabel})`
                          : 'Working...'}
                  </strong>
                </button>

                <button
                  className="control-button control-danger"
                  disabled={recordingState === 'idle' || recordingState === 'processing' || countdownValue !== null}
                  onClick={() => void resetCurrentClip()}
                >
                  <span>R</span>
                  <strong>Reset Current Clip</strong>
                </button>

                <button
                  className="control-button control-success"
                  disabled={recordingState === 'idle' || recordingState === 'processing' || countdownValue !== null}
                  onClick={() => void saveCurrentClip()}
                >
                  <span>Enter</span>
                  <strong>Save And Stop</strong>
                </button>

                <button
                  className="control-button control-neutral"
                  disabled={recordingState === 'idle' || recordingState === 'processing' || countdownValue !== null}
                  onClick={() => void saveCurrentClip()}
                >
                  <span>Finish</span>
                  <strong>Save And Stop</strong>
                </button>
              </div>

              <p className="small-note">
                `Enter` now queues the save in the background so the next take can be started immediately with `Space`.
              </p>
            </article>

            <article className="panel">
              <div className="panel-heading">
                <div>
                  <p className="panel-kicker">Recent Saves</p>
                  <h2>Clips stored on the laptop</h2>
                </div>
                <span className="small-note">{clipCountForGarment} clips for current garment</span>
              </div>

              {savedClips.length === 0 ? (
                <p className="empty-state">No clips saved yet today.</p>
              ) : (
                <div className="saved-list">
                  {savedClips.map((clip) => (
                    <div key={clip.id} className="saved-card">
                      <div className="saved-header">
                        <strong>{clip.filename}</strong>
                        <span>{formatDuration(clip.durationSeconds)}</span>
                      </div>
                      <p>{clip.garmentLabel} / {clip.resolutionLabel} / {clip.requestedFps} FPS</p>
                      <p>
                        {clip.width ?? '-'} x {clip.height ?? '-'}
                      </p>
                      <code>{shortenPath(clip.appPath)}</code>
                    </div>
                  ))}
                </div>
              )}
            </article>
          </div>
        </section>

        <section className="panel footnote-panel">
          <p>
            {hasAdb
              ? 'adb is available. The remaining requirement is that the companion app is installed on the phone and allowed to use the camera.'
              : 'This app will not function until adb is installed or mapped through ADB_PATH.'}
          </p>
          <p>
            This flow is Android-only. The laptop site saves the final recording; the phone app only supplies the live
            camera stream and camera metadata over USB.
          </p>
        </section>
      </main>
    </div>
  );
}
