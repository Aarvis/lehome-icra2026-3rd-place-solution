import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from parallel_eval.common import summarize_metrics
from parallel_eval.resume import (
    advance_garment_reset_rng,
    contiguous_valid_prefix,
    load_parent_progress_counts,
    load_parent_worker_states,
    recover_metrics_from_worker_log,
)


class ParallelEvalResumeTest(unittest.TestCase):
    def test_summary_tracks_unavailable_recovered_returns(self) -> None:
        summary = summarize_metrics(
            [
                {
                    "episode": 0,
                    "return": None,
                    "length": 300,
                    "success": True,
                },
                {
                    "episode": 1,
                    "return": 12.0,
                    "length": 600,
                    "success": False,
                },
            ]
        )

        self.assertEqual(summary["episodes"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["avg_return"], 12.0)
        self.assertEqual(summary["return_episode_count"], 1)
        self.assertEqual(summary["missing_return_count"], 1)
        self.assertEqual(summary["return_coverage"], 0.5)

    def test_contiguous_valid_prefix_stops_at_error(self) -> None:
        metrics = [
            {"episode": 0, "return": 1.0, "length": 10, "success": True, "error": None},
            {"episode": 1, "return": 0.0, "length": 3, "success": False, "error": "server down"},
            {"episode": 2, "return": 1.0, "length": 8, "success": True, "error": None},
        ]

        prefix = contiguous_valid_prefix(metrics, target_episodes=3)

        self.assertEqual([row["episode"] for row in prefix], [0])

    def test_contiguous_valid_prefix_ignores_duplicates_and_out_of_range(self) -> None:
        metrics = [
            {"episode": 0, "error": None},
            {"episode": 0, "error": None},
            {"episode": 1, "error": None},
            {"episode": 4, "error": None},
        ]

        prefix = contiguous_valid_prefix(metrics, target_episodes=3)

        self.assertEqual([row["episode"] for row in prefix], [0, 1])

    def test_rng_advance_matches_replayed_resets(self) -> None:
        replayed = np.random.RandomState(42)
        resumed = np.random.RandomState(42)

        # Garment construction consumes six initial-pose draws in both processes.
        for _ in range(6):
            replayed.uniform(0.0, 1.0)
            resumed.uniform(0.0, 1.0)

        for _ in range(30 * 6):
            replayed.uniform(0.0, 1.0)
        advance_garment_reset_rng(resumed, skipped_episodes=30)

        expected_next_reset = [replayed.uniform(0.0, 1.0) for _ in range(6)]
        resumed_next_reset = [resumed.uniform(0.0, 1.0) for _ in range(6)]
        self.assertEqual(expected_next_reset, resumed_next_reset)

    def test_load_parent_worker_states_uses_valid_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            workers_dir = run_dir / "workers"
            workers_dir.mkdir()
            payload = {
                "garment_name": "Top_Long_Seen_0",
                "metrics": [
                    {"episode": 0, "error": None},
                    {"episode": 1, "error": None},
                    {"episode": 2, "error": "connection refused"},
                ],
            }
            with open(workers_dir / "worker_000_Top_Long_Seen_0.json", "w") as f:
                json.dump(payload, f)

            states = load_parent_worker_states(run_dir, target_episodes=50)

            state = states["Top_Long_Seen_0"]
            self.assertEqual(state.start_episode, 2)
            self.assertEqual(len(state.prefix_metrics), 2)
            self.assertFalse(state.recovered_from_log)

    def test_recover_metrics_uses_episode_boundaries_not_success_line_count(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "worker.log"
            log_path.write_text(
                "\n".join(
                    [
                        "[Success Check] Final result: Failed",
                        "[Success Check] Final result: Success",
                        "[Success Check] Final result: Success",
                        json.dumps(
                            {
                                "event": "episode_timing",
                                "episode_index": 0,
                                "num_env_steps": 360,
                            }
                        ),
                        "[Success Check] Final result: Failed",
                        json.dumps(
                            {
                                "event": "episode_timing",
                                "episode_index": 1,
                                "num_env_steps": 600,
                            }
                        ),
                        # This belongs to the interrupted episode and must be ignored.
                        "[Success Check] Final result: Success",
                    ]
                ),
                encoding="utf-8",
            )

            metrics = recover_metrics_from_worker_log(
                log_path,
                episodes_done=2,
                target_episodes=50,
                success_grace_steps=60,
            )

            self.assertEqual(len(metrics), 2)
            self.assertTrue(metrics[0]["success"])
            self.assertEqual(metrics[0]["length"], 300)
            self.assertFalse(metrics[1]["success"])
            self.assertEqual(metrics[1]["length"], 600)
            self.assertIsNone(metrics[0]["return"])

    def test_load_parent_worker_states_recovers_missing_metrics_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            workers_dir = run_dir / "workers"
            workers_dir.mkdir()
            progress_path = workers_dir / "worker_016_Top_Short_Seen_4.progress.json"
            log_path = workers_dir / "worker_016_Top_Short_Seen_4.log"
            progress_path.write_text(
                json.dumps(
                    {
                        "garment_name": "Top_Short_Seen_4",
                        "episodes_done": 1,
                    }
                ),
                encoding="utf-8",
            )
            log_path.write_text(
                "\n".join(
                    [
                        "[Success Check] Final result: Success",
                        json.dumps(
                            {
                                "event": "episode_timing",
                                "episode_index": 0,
                                "num_env_steps": 410,
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )

            states = load_parent_worker_states(
                run_dir,
                target_episodes=50,
                success_grace_steps=60,
            )

            state = states["Top_Short_Seen_4"]
            self.assertTrue(state.recovered_from_log)
            self.assertEqual(state.start_episode, 1)
            self.assertEqual(state.prefix_metrics[0]["length"], 350)
            self.assertIsNone(state.parent_metrics_path)

    def test_load_parent_progress_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            workers_dir = run_dir / "workers"
            workers_dir.mkdir()
            progress = {
                "garment_name": "Pant_Short_Seen_0",
                "episodes_done": 17,
            }
            with open(
                workers_dir / "worker_000_Pant_Short_Seen_0.progress.json",
                "w",
            ) as f:
                json.dump(progress, f)

            counts = load_parent_progress_counts(run_dir)

            self.assertEqual(counts["Pant_Short_Seen_0"], 17)


if __name__ == "__main__":
    unittest.main()
