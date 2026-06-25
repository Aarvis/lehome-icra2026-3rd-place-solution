import { existsSync, readFileSync } from 'node:fs';
import { mkdir, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';

export type SavedClip = {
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

type SaveUploadedClipOptions = {
  durationSeconds: number;
  fps: number;
  garmentName: string;
  height: number | null;
  originalPath: string;
  resolutionLabel: string;
  width: number | null;
};

const RECORDINGS_ROOT = path.resolve(process.cwd(), 'recordings');
const RECORDINGS_INDEX_PATH = path.join(RECORDINGS_ROOT, '.recordings-index.json');
const clipIndex = loadClipIndex();
const recentClips: SavedClip[] = clipIndex.slice(0, 18);

function buildTimestampParts(date: Date) {
  const year = date.getFullYear().toString();
  const month = (date.getMonth() + 1).toString().padStart(2, '0');
  const day = date.getDate().toString().padStart(2, '0');
  const hour = date.getHours().toString().padStart(2, '0');
  const minute = date.getMinutes().toString().padStart(2, '0');
  const second = date.getSeconds().toString().padStart(2, '0');
  const millisecond = date.getMilliseconds().toString().padStart(3, '0');

  return `${year}${month}${day}_${hour}${minute}${second}_${millisecond}`;
}

export function normalizeGarmentName(value: string) {
  return value.trim().replace(/\s+/g, ' ');
}

export function sanitizeFolderName(value: string) {
  const normalized = normalizeGarmentName(value)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');

  return normalized || 'untitled-garment';
}

export function getRecordingsRoot() {
  return RECORDINGS_ROOT;
}

export function listRecentClips() {
  return recentClips;
}

export function getTodayDurationSeconds(referenceDate = new Date()) {
  return clipIndex.reduce((total, clip) => {
    const savedAt = new Date(clip.savedAtIso);
    return isSameLocalDay(savedAt, referenceDate) ? total + clip.durationSeconds : total;
  }, 0);
}

function findFfmpegPath() {
  if (process.env.FFMPEG_PATH) {
    return process.env.FFMPEG_PATH;
  }

  const lookup = spawnSync(process.platform === 'win32' ? 'where.exe' : 'which', ['ffmpeg'], {
    encoding: 'utf8',
    windowsHide: true,
  });

  if (lookup.status === 0) {
    return lookup.stdout.split(/\r?\n/).map((line) => line.trim()).find(Boolean) ?? null;
  }

  return null;
}

async function transcodeToMp4(ffmpegPath: string, inputPath: string, outputPath: string) {
  await new Promise<void>((resolve, reject) => {
    const processRef = spawn(
      ffmpegPath,
      [
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-i',
        inputPath,
        '-an',
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        '-preset',
        'veryfast',
        '-movflags',
        '+faststart',
        outputPath,
      ],
      {
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
      }
    );

    let stderr = '';
    processRef.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
    });

    processRef.once('exit', (code) => {
      if (code === 0) {
        resolve();
        return;
      }

      reject(new Error(stderr.trim() || `ffmpeg exited with code ${code ?? 'unknown'}.`));
    });
  });
}

export async function saveUploadedClip(options: SaveUploadedClipOptions) {
  const savedAt = new Date();
  const garmentLabel = normalizeGarmentName(options.garmentName) || 'Untitled Garment';
  const garmentFolderName = sanitizeFolderName(garmentLabel);
  const folderPath = path.join(RECORDINGS_ROOT, garmentFolderName);
  const stamp = buildTimestampParts(savedAt);
  const ffmpegPath = findFfmpegPath();
  const filename = `${garmentFolderName}_${stamp}.${ffmpegPath ? 'mp4' : 'webm'}`;
  const appPath = path.join(folderPath, filename);

  await mkdir(folderPath, { recursive: true });

  if (ffmpegPath) {
    try {
      await transcodeToMp4(ffmpegPath, options.originalPath, appPath);
    } finally {
      await rm(options.originalPath, { force: true });
    }
  } else {
    await rename(options.originalPath, appPath);
  }

  const clip: SavedClip = {
    appPath,
    durationSeconds: options.durationSeconds,
    filename,
    garmentLabel,
    height: options.height,
    id: `${garmentFolderName}-${stamp}`,
    requestedFps: options.fps,
    resolutionLabel: options.resolutionLabel,
    savedAtIso: savedAt.toISOString(),
    width: options.width,
  };

  clipIndex.unshift(clip);
  clipIndex.splice(250);
  recentClips.unshift(clip);
  recentClips.splice(18);
  await persistClipIndex();
  return clip;
}

function loadClipIndex() {
  if (!existsSync(RECORDINGS_INDEX_PATH)) {
    return [];
  }

  try {
    const raw = readFileSync(RECORDINGS_INDEX_PATH, 'utf8');
    const parsed = JSON.parse(raw) as SavedClip[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

async function persistClipIndex() {
  await mkdir(RECORDINGS_ROOT, { recursive: true });
  await writeFile(RECORDINGS_INDEX_PATH, JSON.stringify(clipIndex, null, 2), 'utf8');
}

function isSameLocalDay(left: Date, right: Date) {
  return (
    left.getFullYear() === right.getFullYear() &&
    left.getMonth() === right.getMonth() &&
    left.getDate() === right.getDate()
  );
}
