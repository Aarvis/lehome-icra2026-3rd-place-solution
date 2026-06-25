import { spawnSync } from 'node:child_process';

export type ToolStatus = {
  available: boolean;
  label: string;
  path: string | null;
};

export type DeviceInfo = {
  model: string | null;
  serial: string;
  state: string;
  summary: string;
  transportId: string | null;
};

export type ResolutionOption = {
  fpsOptions: number[];
  height: number | null;
  key: string;
  label: string;
  width: number | null;
};

export type CameraOption = {
  facing: 'back' | 'external' | 'front' | 'unknown';
  id: string;
  label: string;
  sizes: ResolutionOption[];
};

export type PreviewConfig = {
  cameraId: string;
  fps: number;
  serial: string;
  sizeKey: string;
};

type CompanionInfo = {
  cameras: CameraOption[];
  deviceModel: string | null;
  permissionGranted: boolean;
  port: number;
  preview: {
    cameraId: string;
    fps: number;
    sizeKey: string;
  } | null;
};

const COMPANION_PACKAGE = 'com.anonymous.Lehomeepisoderecorderapp';
const COMPANION_ACTIVITY = `${COMPANION_PACKAGE}/.MainActivity`;
const COMPANION_PORT = 37337;

function trimLines(value: string) {
  return value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

function runProcess(command: string, args: string[]) {
  const result = spawnSync(command, args, {
    encoding: 'utf8',
    windowsHide: true,
  });

  return {
    code: result.status,
    output: `${result.stdout ?? ''}\n${result.stderr ?? ''}`.trim(),
  };
}

function findAdbExecutable() {
  if (process.env.ADB_PATH) {
    return process.env.ADB_PATH;
  }

  const lookup = spawnSync(process.platform === 'win32' ? 'where.exe' : 'which', ['adb'], {
    encoding: 'utf8',
    windowsHide: true,
  });

  if (lookup.status === 0) {
    return trimLines(lookup.stdout)[0] ?? null;
  }

  return null;
}

function parseDeviceLine(line: string): DeviceInfo | null {
  const [serial, state, ...rest] = line.split(/\s+/);
  if (!serial || !state || serial === 'List') {
    return null;
  }

  const tokens = new Map<string, string>();
  for (const item of rest) {
    const [key, value] = item.split(':');
    if (key && value) {
      tokens.set(key, value);
    }
  }

  const model = tokens.get('model') ?? null;
  const transportId = tokens.get('transport_id') ?? null;
  return {
    model,
    serial,
    state,
    summary: `${model ?? 'Android device'} (${serial})`,
    transportId,
  };
}

async function delay(milliseconds: number) {
  await new Promise((resolve) => {
    setTimeout(resolve, milliseconds);
  });
}

export class BridgeService {
  private activePreview: PreviewConfig | null = null;

  getTools() {
    const adbPath = findAdbExecutable();

    return {
      adb: {
        available: Boolean(adbPath),
        label: 'ADB',
        path: adbPath,
      } satisfies ToolStatus,
    };
  }

  getStatus() {
    const tools = this.getTools();
    const errors: string[] = [];

    if (!tools.adb.available) {
      errors.push('ADB was not found. Install Android platform-tools or set ADB_PATH.');
    }

    return {
      companion: {
        activity: COMPANION_ACTIVITY,
        packageName: COMPANION_PACKAGE,
        port: COMPANION_PORT,
      },
      errors,
      preview: {
        active: Boolean(this.activePreview),
        config: this.activePreview,
      },
      tools,
    };
  }

  listDevices() {
    const adbPath = this.getTools().adb.path;
    if (!adbPath) {
      return [];
    }

    const result = runProcess(adbPath, ['devices', '-l']);

    if (result.code !== 0) {
      return [];
    }

    return trimLines(result.output)
      .map(parseDeviceLine)
      .filter((device): device is DeviceInfo => device !== null && device.state !== 'offline');
  }

  async listCameras(serial: string) {
    const info = await this.getCompanionInfo(serial);
    return info.cameras;
  }

  async startPreview(config: PreviewConfig) {
    await this.postCompanionJson(config.serial, '/api/preview/start', {
      cameraId: config.cameraId,
      fps: config.fps,
      sizeKey: config.sizeKey,
    });

    this.activePreview = config;
    return {
      active: true,
      config,
    };
  }

  async stopPreview() {
    const serial = this.activePreview?.serial;
    if (serial) {
      try {
        await this.postCompanionJson(serial, '/api/preview/stop', {});
      } catch {
        // Best effort only if the phone disappeared.
      }
    }

    this.activePreview = null;
    return {
      active: false,
      config: null,
    };
  }

  async openPreviewStream() {
    const preview = this.activePreview;
    if (!preview) {
      throw new Error('Preview is not active.');
    }

    return this.fetchCompanion(preview.serial, '/api/stream.h264');
  }

  private getAdbPath() {
    const adbPath = this.getTools().adb.path;
    if (!adbPath) {
      throw new Error('ADB was not found. Install Android platform-tools or set ADB_PATH.');
    }

    return adbPath;
  }

  private runAdb(serial: string, args: string[]) {
    return runProcess(this.getAdbPath(), ['-s', serial, ...args]);
  }

  private async getCompanionInfo(serial: string) {
    await this.ensureCompanionReady(serial);
    const response = await this.fetchCompanion(serial, '/api/info');

    if (!response.ok) {
      throw new Error(`Companion app returned ${response.status} while loading camera info.`);
    }

    return (await response.json()) as CompanionInfo;
  }

  private async postCompanionJson(serial: string, endpoint: string, body: Record<string, unknown>) {
    await this.ensureCompanionReady(serial);
    const response = await this.fetchCompanion(serial, endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const payload = (await response.json().catch(() => null)) as { error?: string } | null;
      throw new Error(payload?.error ?? `Companion app returned ${response.status}.`);
    }

    return response;
  }

  private async fetchCompanion(serial: string, endpoint: string, init?: RequestInit) {
    await this.ensureForward(serial);
    return fetch(`http://127.0.0.1:${COMPANION_PORT}${endpoint}`, {
      ...init,
      cache: 'no-store',
    });
  }

  private async ensureCompanionReady(serial: string) {
    if (!(await this.isCompanionInstalled(serial))) {
      throw new Error('Companion app is not installed on the phone. Run "npm run companion:install" first.');
    }

    await this.ensureForward(serial);
    await this.grantCameraPermission(serial);

    try {
      const probe = await fetch(`http://127.0.0.1:${COMPANION_PORT}/api/health`, {
        cache: 'no-store',
      });
      if (probe.ok) {
        return;
      }
    } catch {
      // Continue to launch the app and retry.
    }

    this.runAdb(serial, ['shell', 'am', 'start', '-n', COMPANION_ACTIVITY]);

    const startedAt = Date.now();
    while (Date.now() - startedAt < 10000) {
      try {
        const probe = await fetch(`http://127.0.0.1:${COMPANION_PORT}/api/health`, {
          cache: 'no-store',
        });
        if (probe.ok) {
          return;
        }
      } catch {
        // Keep polling until timeout.
      }

      await delay(500);
    }

    throw new Error('Companion app did not become reachable. Open it on the phone and grant camera permission.');
  }

  private async isCompanionInstalled(serial: string) {
    const result = this.runAdb(serial, ['shell', 'pm', 'path', COMPANION_PACKAGE]);
    return result.code === 0 && result.output.includes('package:');
  }

  private async grantCameraPermission(serial: string) {
    this.runAdb(serial, ['shell', 'pm', 'grant', COMPANION_PACKAGE, 'android.permission.CAMERA']);
  }

  private async ensureForward(serial: string) {
    const result = this.runAdb(serial, ['forward', `tcp:${COMPANION_PORT}`, `tcp:${COMPANION_PORT}`]);
    if (result.code !== 0) {
      throw new Error(result.output || 'ADB could not forward the companion port.');
    }
  }
}
