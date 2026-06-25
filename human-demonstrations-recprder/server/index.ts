import express from 'express';
import multer from 'multer';
import path from 'node:path';
import { existsSync } from 'node:fs';
import { Readable } from 'node:stream';

import { BridgeService } from './bridge.js';
import { getRecordingsRoot, getTodayDurationSeconds, listRecentClips, saveUploadedClip } from './recordings.js';

const app = express();
const bridge = new BridgeService();
const upload = multer({
  dest: path.join(process.cwd(), '.tmp'),
});
const port = Number.parseInt(process.env.PORT ?? '4100', 10);
const clientDist = path.resolve(process.cwd(), 'dist');

app.use(express.json());

app.get('/api/status', (_request, response) => {
  response.json({
    ...bridge.getStatus(),
    devices: bridge.listDevices(),
    platform: process.platform,
    recordingsRoot: getRecordingsRoot(),
  });
});

app.get('/api/cameras', async (request, response) => {
  try {
    const serial = String(request.query.serial ?? '').trim();
    if (!serial) {
      response.status(400).json({ error: 'A device serial is required.' });
      return;
    }

    response.json({
      cameras: await bridge.listCameras(serial),
    });
  } catch (error) {
    response.status(500).json({
      error: error instanceof Error ? error.message : 'Camera list could not be loaded.',
    });
  }
});

app.post('/api/preview/start', async (request, response) => {
  try {
    const serial = String(request.body.serial ?? '').trim();
    const cameraId = String(request.body.cameraId ?? '').trim();
    const sizeKey = String(request.body.sizeKey ?? 'auto').trim() || 'auto';
    const fps = Number.parseInt(String(request.body.fps ?? '30'), 10);

    if (!serial || !cameraId) {
      response.status(400).json({ error: 'serial and cameraId are required.' });
      return;
    }

    const preview = await bridge.startPreview({
      cameraId,
      fps: Number.isFinite(fps) ? fps : 30,
      serial,
      sizeKey,
    });

    response.json(preview);
  } catch (error) {
    response.status(500).json({
      error: error instanceof Error ? error.message : 'Preview could not be started.',
    });
  }
});

app.post('/api/preview/stop', async (_request, response) => {
  const preview = await bridge.stopPreview();
  response.json(preview);
});

app.get('/api/preview/stream', (request, response) => {
  void (async () => {
    try {
      const upstream = await bridge.openPreviewStream();
      if (!upstream.ok || !upstream.body) {
        response.status(409).json({
          error: `Preview stream is not available (${upstream.status}).`,
        });
        return;
      }

      response.setHeader('Cache-Control', 'no-store');
      response.setHeader('Connection', 'close');
      response.setHeader(
        'Content-Type',
        upstream.headers.get('content-type') ?? 'multipart/x-mixed-replace; boundary=frame'
      );

      const nodeStream = Readable.fromWeb(upstream.body as globalThis.ReadableStream<Uint8Array>);
      const cleanup = () => {
        nodeStream.destroy();
      };

      request.on('close', cleanup);
      response.on('close', cleanup);
      nodeStream.pipe(response);
    } catch (error) {
      response.status(409).json({
        error: error instanceof Error ? error.message : 'Preview stream is not available.',
      });
    }
  })().catch((error) => {
    response.status(409).json({
      error: error instanceof Error ? error.message : 'Preview stream is not available.',
    });
  });
});

app.get('/api/recordings/recent', (_request, response) => {
  response.json({
    clips: listRecentClips(),
    todayDurationSeconds: getTodayDurationSeconds(),
  });
});

app.post('/api/recordings', upload.single('clip'), async (request, response) => {
  try {
    if (!request.file) {
      response.status(400).json({ error: 'No clip file was uploaded.' });
      return;
    }

    const clip = await saveUploadedClip({
      durationSeconds: Number.parseInt(String(request.body.durationSeconds ?? '0'), 10) || 0,
      fps: Number.parseInt(String(request.body.fps ?? '30'), 10) || 30,
      garmentName: String(request.body.garmentName ?? ''),
      height: Number.parseInt(String(request.body.height ?? ''), 10) || null,
      originalPath: request.file.path,
      resolutionLabel: String(request.body.resolutionLabel ?? 'Device default'),
      width: Number.parseInt(String(request.body.width ?? ''), 10) || null,
    });

    response.json(clip);
  } catch (error) {
    response.status(500).json({
      error: error instanceof Error ? error.message : 'Clip could not be saved.',
    });
  }
});

if (existsSync(path.join(clientDist, 'index.html'))) {
  app.use(express.static(clientDist));
  app.use((_request, response) => {
    response.sendFile(path.join(clientDist, 'index.html'));
  });
}

app.listen(port, () => {
  console.log(`Lehome recorder server listening on http://localhost:${port}`);
});
