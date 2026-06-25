from __future__ import annotations

import argparse
import concurrent.futures
import functools
import json
from pathlib import Path
import sys
import threading
from typing import Any

import msgpack
import numpy as np
from PIL import Image
import websockets.sync.client
from websockets.exceptions import ConnectionClosed

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def _add_openpi_paths() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    openpi_src = repo_root / "openpi" / "src"
    openpi_client_src = repo_root / "openpi" / "packages" / "openpi-client" / "src"
    for path in (openpi_src, openpi_client_src):
        path_str = str(path)
        if path.exists() and path_str not in sys.path:
            sys.path.insert(0, path_str)


_add_openpi_paths()

try:
    from openpi_client import msgpack_numpy  # type: ignore  # noqa: E402
except ImportError:
    def _pack_array(obj: Any):
        if (isinstance(obj, (np.ndarray, np.generic))) and obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype: {obj.dtype}")
        if isinstance(obj, np.ndarray):
            return {
                b"__ndarray__": True,
                b"data": obj.tobytes(),
                b"dtype": obj.dtype.str,
                b"shape": obj.shape,
            }
        if isinstance(obj, np.generic):
            return {
                b"__npgeneric__": True,
                b"data": obj.item(),
                b"dtype": obj.dtype.str,
            }
        return obj

    def _unpack_array(obj: dict[Any, Any]):
        if b"__ndarray__" in obj:
            return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
        if b"__npgeneric__" in obj:
            return np.dtype(obj[b"dtype"]).type(obj[b"data"])
        return obj

    class _MsgpackNumpyCompat:
        Packer = staticmethod(functools.partial(msgpack.Packer, default=_pack_array))
        unpackb = staticmethod(functools.partial(msgpack.unpackb, object_hook=_unpack_array))

    msgpack_numpy = _MsgpackNumpyCompat()


DEFAULT_GLOB = "*_with_mc.json"
DEFAULT_SERVER_URL = "ws://127.0.0.1:7999"
DEFAULT_CONNECT_TIMEOUT_SEC = 30.0
DEFAULT_RECV_TIMEOUT_SEC = 120.0
FRAME_ACTION_CHUNKS_KEY = "multi_sample.action_chunks"
FRAME_NUM_SAMPLES_KEY = "multi_sample.num_samples"
FRAME_SERVER_TIMING_KEY = "multi_sample.server_timing"
FRAME_POLICY_TIMING_KEY = "multi_sample.policy_timing"
FRAME_ERROR_KEY = "multi_sample.error"


_thread_local = threading.local()


class MultiSampleWebsocketClient:
    def __init__(self, server_url: str, *, connect_timeout_sec: float, recv_timeout_sec: float) -> None:
        self._server_url = server_url
        self._connect_timeout_sec = connect_timeout_sec
        self._recv_timeout_sec = recv_timeout_sec
        self._packer = msgpack_numpy.Packer()
        self._ws = None
        self._server_metadata: dict[str, Any] = {}
        self._connect()

    def _connect(self) -> None:
        self._ws = websockets.sync.client.connect(
            self._server_url,
            compression=None,
            max_size=None,
            open_timeout=self._connect_timeout_sec,
            ping_interval=None,
            ping_timeout=None,
        )
        self._server_metadata = msgpack_numpy.unpackb(self._ws.recv(timeout=self._recv_timeout_sec))

    def _close_if_open(self) -> None:
        if self._ws is None:
            return
        try:
            self._ws.close()
        except Exception:
            pass
        self._ws = None

    @property
    def server_metadata(self) -> dict[str, Any]:
        return self._server_metadata

    def infer_many(self, observation: dict[str, Any], *, num_samples: int) -> dict[str, Any]:
        request = {
            "method": "infer_many",
            "observation": observation,
            "num_samples": int(num_samples),
        }
        last_error = None
        for attempt in range(2):
            try:
                if self._ws is None:
                    self._connect()
                assert self._ws is not None
                self._ws.send(self._packer.pack(request))
                response = self._ws.recv(timeout=self._recv_timeout_sec)
                if isinstance(response, str):
                    raise RuntimeError(f"Error from multi-sample server:\n{response}")
                return msgpack_numpy.unpackb(response)
            except (ConnectionClosed, TimeoutError) as exc:
                last_error = exc
                self._close_if_open()
                if attempt == 1:
                    raise
        assert last_error is not None
        raise last_error


def get_client(server_url: str, *, connect_timeout_sec: float, recv_timeout_sec: float) -> MultiSampleWebsocketClient:
    client = getattr(_thread_local, "client", None)
    client_key = (server_url, float(connect_timeout_sec), float(recv_timeout_sec))
    if client is None or getattr(_thread_local, "client_key", None) != client_key:
        client = MultiSampleWebsocketClient(
            server_url,
            connect_timeout_sec=connect_timeout_sec,
            recv_timeout_sec=recv_timeout_sec,
        )
        _thread_local.client = client
        _thread_local.client_key = client_key
    return client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read LeHome RL episode JSONs, send each frame observation to a local multi-sample "
            "OpenPI websocket server, and write mirrored output JSONs with sampled action chunks."
        )
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing episode JSON files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory to write mirrored output JSONs. Defaults to <input_dir>_with_multi_sample.",
    )
    parser.add_argument("--glob", default=DEFAULT_GLOB, help=f"Filename glob. Default: {DEFAULT_GLOB}")
    parser.add_argument("--recursive", action="store_true", help="Scan recursively under input_dir.")
    parser.add_argument(
        "--server-url",
        default=DEFAULT_SERVER_URL,
        help=f"Multi-sample websocket server URL. Default: {DEFAULT_SERVER_URL}",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=20,
        help="Number of candidate action chunks to request per frame. Default: 20",
    )
    parser.add_argument(
        "--num-client-workers",
        type=int,
        default=8,
        help="Number of parallel websocket client threads. Match this to router/worker capacity. Default: 8",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        help="Optional root used to resolve relative frame image paths. Defaults per episode JSON location.",
    )
    parser.add_argument(
        "--default-prompt",
        default=None,
        help="Fallback prompt if an episode/frame JSON does not contain one.",
    )
    parser.add_argument(
        "--frame-key-prefix",
        default="multi_sample",
        help="Prefix for added per-frame JSON keys. Default: multi_sample",
    )
    parser.add_argument(
        "--connect-timeout-sec",
        type=float,
        default=DEFAULT_CONNECT_TIMEOUT_SEC,
        help=f"Websocket connect timeout in seconds. Default: {DEFAULT_CONNECT_TIMEOUT_SEC}",
    )
    parser.add_argument(
        "--recv-timeout-sec",
        type=float,
        default=DEFAULT_RECV_TIMEOUT_SEC,
        help=f"Websocket response timeout in seconds. Default: {DEFAULT_RECV_TIMEOUT_SEC}",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output JSONs.")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Write per-frame error fields and continue instead of failing the whole run.",
    )
    parser.add_argument(
        "--max-frames-per-episode",
        type=int,
        default=None,
        help="Optional limit for testing. If set, only the first N frames per episode are processed.",
    )
    return parser.parse_args()


def resolve_episode_json_paths(input_dir: Path, pattern: str, recursive: bool) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    iterator = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    paths = sorted(path.resolve() for path in iterator if path.is_file())
    if not paths:
        raise ValueError(f"No JSON files matching '{pattern}' found in {input_dir}")
    return paths


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def resolve_output_dir(input_dir: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir.resolve()
    return input_dir.resolve().parent / f"{input_dir.resolve().name}_with_multi_sample"


def resolve_project_root(episode_json_path: Path, explicit_project_root: Path | None) -> Path:
    if explicit_project_root is not None:
        return explicit_project_root.resolve()
    return episode_json_path.resolve().parents[2]


def resolve_image_path(image_path: str, project_root: Path) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def load_rgb_image(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def make_frame_key(prefix: str, suffix: str) -> str:
    return f"{prefix}.{suffix}"


def frame_is_processed(frame: dict[str, Any], *, key_prefix: str) -> bool:
    error_key = make_frame_key(key_prefix, "error")
    if error_key in frame:
        return True
    required_keys = (
        make_frame_key(key_prefix, "action_chunks"),
        make_frame_key(key_prefix, "num_samples"),
        make_frame_key(key_prefix, "server_timing"),
        make_frame_key(key_prefix, "policy_timing"),
    )
    return all(key in frame for key in required_keys)


def episode_output_is_processed(
    *,
    output_path: Path,
    max_frames_per_episode: int | None,
    key_prefix: str,
) -> bool:
    if not output_path.exists():
        return False
    try:
        output_episode = load_json(output_path)
    except Exception:
        return False
    frames = output_episode.get("frames")
    if not isinstance(frames, list):
        return False
    if max_frames_per_episode is not None:
        frames = frames[:max_frames_per_episode]
    if not frames:
        return False
    return all(isinstance(frame, dict) and frame_is_processed(frame, key_prefix=key_prefix) for frame in frames)


def build_observation(
    *,
    episode: dict[str, Any],
    frame: dict[str, Any],
    episode_json_path: Path,
    project_root: Path,
    default_prompt: str | None,
) -> dict[str, Any]:
    prompt = frame.get("prompt", episode.get("prompt", default_prompt))
    if prompt is None:
        raise KeyError(f"Missing prompt in {episode_json_path}")

    top_path = resolve_image_path(frame["observation.image.top_rgb_frame"], project_root)
    left_path = resolve_image_path(frame["observation.image.left_rgb_frame"], project_root)
    right_path = resolve_image_path(frame["observation.image.right_rgb_frame"], project_root)

    return {
        "observation/top_rgb": load_rgb_image(top_path),
        "observation/left_rgb": load_rgb_image(left_path),
        "observation/right_rgb": load_rgb_image(right_path),
        "observation/state": np.asarray(frame["observation.state"], dtype=np.float32),
        "prompt": prompt,
    }


def request_multi_sample_actions(
    *,
    episode: dict[str, Any],
    frame: dict[str, Any],
    episode_json_path: Path,
    project_root: Path,
    server_url: str,
    connect_timeout_sec: float,
    recv_timeout_sec: float,
    num_samples: int,
    default_prompt: str | None,
    key_prefix: str,
) -> tuple[int, dict[str, Any]]:
    frame_index = int(frame.get("frame_index", frame.get("index", -1)))
    observation = build_observation(
        episode=episode,
        frame=frame,
        episode_json_path=episode_json_path,
        project_root=project_root,
        default_prompt=default_prompt,
    )
    client = get_client(
        server_url,
        connect_timeout_sec=connect_timeout_sec,
        recv_timeout_sec=recv_timeout_sec,
    )
    response = client.infer_many(observation, num_samples=num_samples)
    actions = np.asarray(response["actions"], dtype=np.float32)
    if actions.ndim == 2:
        actions = actions[np.newaxis, ...]
    if actions.ndim != 3:
        raise ValueError(
            f"Expected multi-sample actions with shape (K,T,D), got {actions.shape} for {episode_json_path}"
        )

    return frame_index, {
        make_frame_key(key_prefix, "action_chunks"): actions.tolist(),
        make_frame_key(key_prefix, "num_samples"): int(actions.shape[0]),
        make_frame_key(key_prefix, "server_timing"): response.get("server_timing"),
        make_frame_key(key_prefix, "policy_timing"): response.get("policy_timing"),
    }


def enrich_episode(
    *,
    episode_json_path: Path,
    output_path: Path,
    server_url: str,
    connect_timeout_sec: float,
    recv_timeout_sec: float,
    num_samples: int,
    num_client_workers: int,
    project_root: Path | None,
    default_prompt: str | None,
    key_prefix: str,
    continue_on_error: bool,
    max_frames_per_episode: int | None,
) -> None:
    episode = load_json(episode_json_path)
    frames = episode.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"Episode JSON must contain a frames list: {episode_json_path}")
    if max_frames_per_episode is not None:
        frames = frames[:max_frames_per_episode]

    resolved_project_root = resolve_project_root(episode_json_path, project_root)
    frame_results: dict[int, dict[str, Any]] = {}
    frame_progress = tqdm(
        total=len(frames),
        desc=f"Frames {episode_json_path.name}",
        unit="frame",
        leave=True,
    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_client_workers) as executor:
            futures = {
                executor.submit(
                    request_multi_sample_actions,
                    episode=episode,
                    frame=frame,
                    episode_json_path=episode_json_path,
                    project_root=resolved_project_root,
                    server_url=server_url,
                    connect_timeout_sec=connect_timeout_sec,
                    recv_timeout_sec=recv_timeout_sec,
                    num_samples=num_samples,
                    default_prompt=default_prompt,
                    key_prefix=key_prefix,
                ): frame_list_index
                for frame_list_index, frame in enumerate(frames)
            }

            for future in concurrent.futures.as_completed(futures):
                frame_list_index = futures[future]
                try:
                    _frame_index, frame_payload = future.result()
                    frame_results[frame_list_index] = frame_payload
                except Exception as exc:
                    if not continue_on_error:
                        raise
                    frame_results[frame_list_index] = {
                        make_frame_key(key_prefix, "error"): f"{type(exc).__name__}: {exc}",
                    }
                finally:
                    frame_progress.update(1)
    finally:
        frame_progress.close()

    output_episode = dict(episode)
    output_frames = list(episode.get("frames", []))
    for frame_list_index, frame in enumerate(output_frames):
        frame = dict(frame)
        frame.update(frame_results.get(frame_list_index, {}))
        output_frames[frame_list_index] = frame

    output_episode["frames"] = output_frames
    output_episode[make_frame_key(key_prefix, "server_url")] = server_url
    output_episode[make_frame_key(key_prefix, "num_samples")] = num_samples
    output_episode[make_frame_key(key_prefix, "num_client_workers")] = num_client_workers
    dump_json(output_path, output_episode)


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be > 0")
    if args.num_client_workers <= 0:
        raise ValueError("--num-client-workers must be > 0")

    input_dir = args.input_dir.resolve()
    output_dir = resolve_output_dir(input_dir, args.output_dir)
    episode_json_paths = resolve_episode_json_paths(input_dir, args.glob, args.recursive)
    pending_episode_json_paths: list[Path] = []
    already_processed_count = 0

    for episode_json_path in tqdm(episode_json_paths, desc="Checking outputs", unit="episode"):
        relative_path = episode_json_path.relative_to(input_dir)
        output_path = (output_dir / relative_path).resolve()
        if not args.overwrite and episode_output_is_processed(
            output_path=output_path,
            max_frames_per_episode=args.max_frames_per_episode,
            key_prefix=args.frame_key_prefix,
        ):
            already_processed_count += 1
            continue
        pending_episode_json_paths.append(episode_json_path)

    print(
        "Episode scan: "
        f"found={len(episode_json_paths)}, "
        f"already_processed={already_processed_count}, "
        f"pending={len(pending_episode_json_paths)}"
    )

    for episode_json_path in tqdm(pending_episode_json_paths, desc="Episodes", unit="episode"):
        relative_path = episode_json_path.relative_to(input_dir)
        output_path = (output_dir / relative_path).resolve()

        enrich_episode(
            episode_json_path=episode_json_path,
            output_path=output_path,
            server_url=args.server_url,
            connect_timeout_sec=args.connect_timeout_sec,
            recv_timeout_sec=args.recv_timeout_sec,
            num_samples=args.num_samples,
            num_client_workers=args.num_client_workers,
            project_root=args.project_root,
            default_prompt=args.default_prompt,
            key_prefix=args.frame_key_prefix,
            continue_on_error=args.continue_on_error,
            max_frames_per_episode=args.max_frames_per_episode,
        )


if __name__ == "__main__":
    main()
