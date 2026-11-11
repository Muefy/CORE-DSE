"""Regression coverage for content selection, rendering retries and safe publication.

Run from CORE_DSE: python -B -m unittest discover -s tests -v
Fixtures use temporary audio only and never modify a source corpus.
"""

import copy
import io
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.acoustics.rir_rendering import AcousticSamplingError
from data.audio import aligned_audio, audio_plan
from data.audio.waveform_preparation import _read_segments
from data.mixing import mixture_builder
from data.output import dataset_writer as writer
from data.runtime import synthesis_runner as runner
from data.runtime.random_seed import make_rng


SAMPLE_RATE = 16000
FRAMES = 1600
WORDS = [
    {"word": "ONE", "start_sample": 100, "end_sample": 400},
    {"word": "TWO", "start_sample": 1200, "end_sample": 1500},
    {"word": "THREE", "start_sample": 2200, "end_sample": 2500},
]


def selection_config(**overrides):
    result = {
        "seed": 0, "split": "train", "sample_rate": SAMPLE_RATE,
        "num_samples": 1000, "duration": FRAMES / SAMPLE_RATE,
        "noise_max_retries": 32, "speech_max_retries": 32,
        "enrollment_max_retries": 32, "enrollment_count": 1,
        "enrollment_duration": FRAMES / SAMPLE_RATE,
        "word_guard_ms": 0.0, "target_tail_guard_ms": 0.0,
        "max_tail_padding_ms": 0.0, "wav_subtype": "PCM_16",
    }
    result.update(overrides)
    return result


class AudioFixtures(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def record(self, name, audio, *, sample_rate=SAMPLE_RATE, subtype="PCM_16"):
        path = self.root / name
        sf.write(path, audio, sample_rate, subtype=subtype)
        info = sf.info(path)
        stat = path.stat()
        return {
            "path": str(path), "relative_path": name,
            "frames": info.frames, "sample_rate": info.samplerate,
            "channels": info.channels, "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "speaker_id": "17", "word_timestamp_offset": 0,
        }

    @staticmethod
    def bad_then_good_index(stage):
        for index in range(1000):
            first = make_rng(0, "train", index, stage, retry=0).randint(2)
            second = make_rng(0, "train", index, stage, retry=1).randint(2)
            if first == 0 and second == 1:
                return index
        raise AssertionError("Unable to construct deterministic selection fixture")


class NoiseSelectionTests(AudioFixtures):
    def test_silent_window_is_reselected_deterministically(self):
        records = [self.record("silent.wav", np.zeros(FRAMES)),
                   self.record("usable.wav", np.full(FRAMES, 0.125))]
        index = self.bad_then_good_index("noise_audio")
        config = selection_config()
        result = audio_plan._plan_noise_audio(records, config, index, FRAMES)
        self.assertEqual(result["noise_retry"], 1)
        self.assertEqual(result["segments"][0]["relative_path"], "usable.wav")
        self.assertEqual(len(result["rejected_candidates"]), 1)
        self.assertTrue(result["template_sha256"])
        # Worker count and completion order cannot change per-sample selection.
        variants = [dict(config, num_workers=n) for n in (1, 4, 16, 2)]
        with ThreadPoolExecutor(max_workers=4) as executor:
            plans = list(executor.map(
                lambda settings: audio_plan._plan_noise_audio(records, settings, index, FRAMES),
                reversed(variants),
            ))
        self.assertTrue(all(plan == result for plan in plans))

    def test_healthy_first_candidate_keeps_original_file_and_offset(self):
        records = [self.record("first.wav", np.full(2 * FRAMES, 0.125)),
                   self.record("second.wav", np.full(2 * FRAMES, 0.25))]
        rng = make_rng(0, "train", 7, "noise_audio")
        expected = records[int(rng.randint(len(records)))]
        expected_start = int(rng.randint(expected["frames"]))
        plan = audio_plan._plan_noise_audio(records, selection_config(), 7, FRAMES)
        self.assertEqual(plan["noise_retry"], 0)
        self.assertEqual(plan["segments"][0]["path"], expected["path"])
        self.assertEqual(plan["segments"][0]["start"], expected_start)

    def test_all_silent_pool_exhausts_finite_attempts(self):
        from data.audio.audio_quality import UnusableAudioError
        records = [self.record("silent.wav", np.zeros(FRAMES))]
        with patch.object(audio_plan, "make_rng", wraps=audio_plan.make_rng) as rng:
            with self.assertRaises(UnusableAudioError):
                audio_plan._plan_noise_audio(records, selection_config(noise_max_retries=3), 0, FRAMES)
        self.assertEqual(rng.call_count, 3)

    def test_changed_file_identity_is_not_treated_as_retryable_content(self):
        records = [self.record("changed.wav", np.ones(FRAMES) / 8)]
        records[0]["mtime_ns"] -= 1
        with patch.object(audio_plan, "make_rng", wraps=audio_plan.make_rng) as rng:
            with self.assertRaisesRegex(ValueError, "mtime"):
                audio_plan._plan_noise_audio(records, selection_config(), 0, FRAMES)
        self.assertEqual(rng.call_count, 1)

    def test_wrong_sample_rate_is_not_treated_as_retryable_content(self):
        records = [self.record("wrong_rate.wav", np.ones(FRAMES) / 8, sample_rate=8000)]
        with patch.object(audio_plan, "make_rng", wraps=audio_plan.make_rng) as rng:
            with self.assertRaisesRegex(ValueError, "采样率"):
                audio_plan._plan_noise_audio(records, selection_config(), 0, FRAMES)
        self.assertEqual(rng.call_count, 1)


class SpeechSelectionTests(AudioFixtures):
    def test_silent_speech_reselects_same_speaker_and_preserves_enrollment(self):
        records = [self.record("silent.wav", np.zeros(2 * FRAMES)),
                   self.record("usable.wav", np.full(2 * FRAMES, 0.125))]
        index = self.bad_then_good_index("speaker_word_audio")
        config = selection_config()
        with patch.object(aligned_audio, "read_word_timestamps", return_value=copy.deepcopy(WORDS)):
            plan = aligned_audio.plan_aligned_speech(
                records, {}, "17", 0, ["17_00", "17_01"], config, index, FRAMES,
                audio_plan._segment,
            )
            repeated = aligned_audio.plan_aligned_speech(
                records, {}, "17", 0, ["17_00", "17_01"], config, index, FRAMES,
                audio_plan._segment,
            )
        self.assertEqual(plan, repeated)
        self.assertEqual(plan["speaker_id"], "17")
        self.assertEqual(plan["speech_retry"], 1)
        self.assertEqual(plan["segments"][0]["relative_path"], "usable.wav")
        expected_rng = make_rng(0, "train", index, "speaker_enrollment", 0)
        self.assertEqual(plan["enrollment_id"], ["17_00", "17_01"][int(expected_rng.randint(2))])

    def test_registration_rejects_bad_content_and_keeps_whole_file_disjointness(self):
        records = [self.record("silent.wav", np.zeros(2 * FRAMES))]
        records.extend(self.record(f"usable_{i}.wav", np.full(2 * FRAMES, 0.125)) for i in range(3))
        seed = next(value for value in range(1000)
                    if make_rng(value, "train", 0, "enrollment_pool:17").permutation(4)[0] == 0)
        config = selection_config(seed=seed)
        speech_index = {"speaker_ids": ["17"], "files": {"17": records}}
        with patch.object(aligned_audio, "read_word_timestamps", return_value=copy.deepcopy(WORDS)):
            mix, ids, entries, _ = aligned_audio.build_enrollment_pool(
                speech_index, {"statuses": {"aligned": 4}}, config, audio_plan._segment,
            )
        self.assertEqual(ids, {"17": ["17_00"]})
        self.assertEqual(len(entries), 1)
        chosen = entries[0]["segments"][0]["relative_path"]
        self.assertNotEqual(chosen, "silent.wav")
        self.assertTrue(entries[0]["waveform_sha256"])
        self.assertNotIn(chosen, {record["relative_path"] for record in mix["17"]})
        waveform = _read_segments(entries[0], SAMPLE_RATE, {})
        self.assertTrue(np.any(waveform))


class OutputPublicationTests(AudioFixtures):
    @staticmethod
    def config():
        return {"sample_rate": SAMPLE_RATE, "wav_subtype": "PCM_16",
                "peak_limit": 0.9, "target_type": "dry"}

    @staticmethod
    def signals():
        return np.full((2, FRAMES), 0.25), {"dry": np.full((2, FRAMES), 0.125)}

    def test_quantized_silence_has_typed_error_and_no_partial_wav(self):
        with self.assertRaises(writer.QuantizedSilenceError):
            writer._write_wave(self.root / "tiny.wav", np.full(FRAMES, 1e-8), self.config())
        self.assertFalse(any(path.is_file() for path in self.root.rglob("*")))

    def test_bad_target_never_publishes_mixture_or_other_targets(self):
        mixture, targets = self.signals()
        targets["dry"][1] = 1e-8
        with self.assertRaises(writer.QuantizedSilenceError) as caught:
            writer.write_audio_sample(self.root, "train", "000001", mixture, targets,
                                      [[0, 0], [90, 0]], self.config())
        self.assertEqual(caught.exception.speaker_index, 1)
        self.assertEqual(caught.exception.target_type, "dry")
        self.assertFalse(any(path.is_file() for path in self.root.rglob("*")))

    def test_publication_failure_rolls_back_only_owned_files(self):
        mixture, targets = self.signals()
        untouched = self.root / "train/mixture/other.wav"
        untouched.parent.mkdir(parents=True)
        untouched.write_bytes(b"existing-data")
        original = writer._publish_wave
        final_publications = []

        def fail_second_final_publication(staged, destination):
            if ".staging" not in Path(destination).parts:
                final_publications.append(Path(destination))
                if len(final_publications) == 2:
                    raise OSError("injected publication failure")
            return original(staged, destination)

        with patch.object(writer, "_publish_wave", side_effect=fail_second_final_publication):
            with self.assertRaisesRegex(OSError, "injected publication failure"):
                writer.write_audio_sample(self.root, "train", "000001", mixture, targets,
                                          [[0, 0], [90, 0]], self.config())
        self.assertEqual(len(final_publications), 2)
        self.assertEqual([p for p in self.root.rglob("*") if p.is_file()], [untouched])
        self.assertEqual(untouched.read_bytes(), b"existing-data")

    def test_preexisting_sample_is_never_overwritten_or_removed(self):
        mixture, targets = self.signals()
        existing = self.root / "train/targets/dry/speaker_01/000001.wav"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"preexisting-target")
        with self.assertRaises(FileExistsError):
            writer.write_audio_sample(self.root, "train", "000001", mixture, targets,
                                      [[0, 0], [90, 0]], self.config())
        self.assertEqual(existing.read_bytes(), b"preexisting-target")
        self.assertEqual([p for p in self.root.rglob("*") if p.is_file()], [existing])


class RenderedEnergyTests(unittest.TestCase):
    @staticmethod
    def config():
        return {"sample_rate": SAMPLE_RATE, "duration": FRAMES / SAMPLE_RATE,
                "target_type": "dry", "significant_threshold": 1e-4,
                "snr_db": 0.0, "sir_db": 0.0, "rms_dbfs": -25.0, "peak_limit": 0.9}

    def test_delayed_noise_tail_cannot_turn_fft_residual_into_valid_snr_noise(self):
        noise = np.zeros(FRAMES)
        noise[-1] = 1.0
        speech = np.full((1, FRAMES), 0.125)
        rir = np.zeros((2, 2, 32))
        rir[:, 0, 0], rir[:, 1, 20] = 1.0, 1.0
        self.assertFalse(np.any(np.convolve(noise, rir[0, 1])[:FRAMES]))
        with patch.object(mixture_builder, "matching_gain", wraps=mixture_builder.matching_gain) as gain:
            with self.assertRaises(mixture_builder.UnusableRenderedAudioError) as caught:
                mixture_builder.build_mixture(speech, noise, rir, {"num_speakers": 1},
                                              self.config(), np.random.RandomState(0), np.zeros((2, 3)))
        self.assertEqual(caught.exception.source_kind, "noise")
        self.assertIsNone(caught.exception.speaker_index)
        self.assertEqual(gain.call_count, 0)

    def test_delayed_speech_tail_is_rejected_before_using_fft_residual_as_reference(self):
        speech = np.zeros((1, FRAMES))
        speech[0, -1] = 1.0
        noise = np.full(FRAMES, 0.125)
        rir = np.zeros((2, 2, 32))
        rir[:, 0, 20], rir[:, 1, 0] = 1.0, 1.0
        self.assertFalse(np.any(np.convolve(speech[0], rir[0, 0])[:FRAMES]))
        with patch.object(mixture_builder, "matching_gain", wraps=mixture_builder.matching_gain) as gain:
            with self.assertRaises(mixture_builder.UnusableRenderedAudioError) as caught:
                mixture_builder.build_mixture(speech, noise, rir, {"num_speakers": 1},
                                              self.config(), np.random.RandomState(0), np.zeros((2, 3)))
        self.assertEqual(caught.exception.source_kind, "speech")
        self.assertEqual(caught.exception.speaker_index, 0)
        self.assertEqual(gain.call_count, 0)


class RenderingAndStateTests(AudioFixtures):
    def process_fixture(self, *, quiet_second_speaker=False):
        speakers = np.full((2, FRAMES), 0.125)
        if quiet_second_speaker:
            speakers[1] = 1e-8
        plan = {"num_speakers": 2, "sample_id": "000001", "frames": FRAMES,
                "speaker_audio": [{"speaker_id": "17"}, {"speaker_id": "18"}]}
        scene = {"speaker_doas_deg": [[0, 0], [90, 0]]}
        config = {**OutputPublicationTests.config(), "split": "train", "seed": 0,
                  "diffuse_probability": 0.0, "sample_max_retries": 3,
                  "output_max_retries": 3}
        context = {"config": config, "indexes": {}, "root": str(self.root),
                   "array_positions": np.zeros((2, 3)), "scene_sampler": lambda *args: scene}
        return context, plan, speakers, scene

    def test_unreachable_point_noise_reselects_noise_only_with_same_rir_and_levels(self):
        context, plan, speakers, scene = self.process_fixture()
        plan["noise_audio"] = {"noise_retry": 0, "segments": [{"path": "old-noise"}]}
        noise_records = [{"candidate": "replacement"}]
        context["indexes"] = {"noise": {"train": noise_records}}
        initial_noise, replacement_noise = np.full(FRAMES, 0.125), np.full(FRAMES, 0.25)
        replacement_plan = {"noise_retry": 1, "segments": [{"path": "new-noise"}]}
        levels_draws, noise_inputs = [], []

        def mixture(speech, noise, responses, scene_values, config, rng, positions, **kwargs):
            self.assertIs(speech, speakers)
            self.assertIs(scene_values, scene)
            noise_inputs.append(noise)
            levels_draws.append(float(rng.rand()))
            if len(noise_inputs) == 1:
                raise mixture_builder.UnusableRenderedAudioError("injected unreachable noise", "noise")
            return {"mixture": np.full((2, FRAMES), 0.25), "targets": {"dry": speech.copy()},
                    "metadata": {"target_type": "dry"}}

        with (patch.object(runner, "_WORKER", context),
              patch.object(runner, "plan_audio", return_value=plan) as planning,
              patch.object(runner, "prepare_waveforms", side_effect=[
                  (speakers, initial_noise), (speakers * 9, replacement_noise)]) as reading,
              patch.object(runner, "render_rir", return_value=(np.ones((2, 3, 4)), {})) as rendering,
              patch.object(runner, "_sample_annotation", return_value={"speakers": []}),
              patch.object(runner, "build_mixture", side_effect=mixture),
              patch.object(runner, "_plan_noise_audio", return_value=replacement_plan) as replanning,
              patch.object(runner, "_replace_speaker") as replace_speaker):
            result = runner._process_sample(0)
        self.assertEqual(planning.call_count, 1)
        self.assertEqual(reading.call_count, 2)
        self.assertEqual(rendering.call_count, 1)
        self.assertEqual(replanning.call_count, 1)
        self.assertEqual(replanning.call_args.kwargs, {"retry_start": 1})
        self.assertIs(replanning.call_args.args[0], noise_records)
        self.assertEqual(replace_speaker.call_count, 0)
        self.assertIs(noise_inputs[0], initial_noise)
        self.assertIs(noise_inputs[1], replacement_noise)
        self.assertEqual(levels_draws[0], levels_draws[1])
        self.assertEqual(result["detail"]["output_retry"], 1)
        self.assertEqual(result["detail"]["audio_plan"]["noise_audio"], replacement_plan)

    def test_quantized_target_reselects_only_affected_speaker_without_new_rir(self):
        context, plan, speakers, scene = self.process_fixture(quiet_second_speaker=True)
        levels_draws = []

        def mixture(speech, noise, responses, scene_values, config, rng, positions, **kwargs):
            levels_draws.append(float(rng.rand()))
            return {"mixture": np.full((2, FRAMES), 0.25), "targets": {"dry": speech.copy()},
                    "metadata": {"target_type": "dry"}}

        def replace(context_values, plan_values, waveforms, config, index, slot, *, delay=None):
            self.assertEqual(slot, 1)
            self.assertIs(plan_values, plan)
            waveforms[slot] = 0.125
            plan_values["speaker_audio"][slot]["selected"] = "new-content"

        annotation = {"speakers": []}
        with (patch.object(runner, "_WORKER", context),
              patch.object(runner, "plan_audio", return_value=plan) as planning,
              patch.object(runner, "prepare_waveforms", return_value=(speakers, np.full(FRAMES, 0.125))),
              patch.object(runner, "render_rir", return_value=(np.ones((2, 3, 4)), {})) as rendering,
              patch.object(runner, "_sample_annotation", return_value=annotation),
              patch.object(runner, "build_mixture", side_effect=mixture) as mixing,
              patch.object(runner, "_replace_speaker", side_effect=replace) as replacement):
            result = runner._process_sample(0)
        self.assertEqual(planning.call_count, 1)
        self.assertEqual(rendering.call_count, 1)
        self.assertEqual(mixing.call_count, 2)
        self.assertEqual(replacement.call_count, 1)
        self.assertEqual(levels_draws[0], levels_draws[1])
        self.assertEqual(result["detail"]["output_retry"], 1)
        self.assertEqual(result["detail"]["output_failures"][0]["speaker_index"], 1)
        self.assertEqual(result["detail"]["audio_plan"]["speaker_audio"][0], {"speaker_id": "17"})
        self.assertEqual(result["detail"]["scene"], scene)
        self.assertEqual(len(list(self.root.rglob("*.wav"))), 3)

    def test_word_arrival_error_reselects_speaker_without_repeating_fixed_geometry(self):
        context, plan, speakers, _ = self.process_fixture()
        error = runner._SpeechArrivalError("injected word arrival overflow", 1, 90)
        mixed = {"mixture": np.full((2, FRAMES), 0.25), "targets": {"dry": speakers},
                 "metadata": {"target_type": "dry"}}
        with (patch.object(runner, "_WORKER", context),
              patch.object(runner, "plan_audio", return_value=plan),
              patch.object(runner, "prepare_waveforms", return_value=(speakers, np.full(FRAMES, 0.125))),
              patch.object(runner, "render_rir", return_value=(np.ones((2, 3, 4)), {})) as rendering,
              patch.object(runner, "_sample_annotation", side_effect=[error, {"speakers": []}]),
              patch.object(runner, "build_mixture", return_value=mixed),
              patch.object(runner, "_replace_speaker") as replacement):
            result = runner._process_sample(0)
        self.assertEqual(rendering.call_count, 1)
        self.assertEqual(replacement.call_count, 1)
        self.assertEqual(replacement.call_args.args[-1], 1)
        self.assertEqual(replacement.call_args.kwargs, {"delay": 90})
        self.assertEqual(result["detail"]["output_retry"], 1)

    def test_diffuse_retry_changes_only_diffuse_random_stream(self):
        speaker_audio, noise = np.ones((1, 16)), np.ones(16)
        rir, scene, positions = np.ones((2, 1, 8)), {"scene": "fixed"}, np.zeros((2, 3))
        config = {"seed": 0, "split": "train", "diffuse_max_retries": 3}
        draws = []
        expected_result = {"successful": True}

        def fail_then_succeed(speech, noise_values, responses, scene_values, settings,
                              levels, array, noise_type="point", *, diffuse_rng=None):
            self.assertIs(speech, speaker_audio)
            self.assertIs(noise_values, noise)
            self.assertIs(responses, rir)
            self.assertIs(scene_values, scene)
            self.assertIs(array, positions)
            draws.append((float(levels.rand()), float(diffuse_rng.rand())))
            if len(draws) == 1:
                raise AcousticSamplingError("injected diffuse failure")
            return expected_result

        with patch.object(runner, "build_mixture", side_effect=fail_then_succeed) as mixing:
            result, retry, failures = runner._mix_with_retries(
                speaker_audio, noise, rir, scene, config, 8, positions, "diffuse",
            )
        self.assertIs(result, expected_result)
        self.assertEqual(mixing.call_count, 2)
        self.assertEqual(retry, 1)
        self.assertEqual(len(failures), 1)
        self.assertEqual(draws[0][0], draws[1][0])
        self.assertNotEqual(draws[0][1], draws[1][1])

    def test_nonrecoverable_mixing_error_is_not_retried(self):
        with patch.object(runner, "build_mixture", side_effect=ValueError("invalid configuration")) as mixing:
            with self.assertRaisesRegex(ValueError, "invalid configuration"):
                runner._mix_with_retries(np.ones((1, 16)), np.ones(16), np.ones((2, 1, 8)), {},
                                        {"seed": 0, "split": "train", "diffuse_max_retries": 3},
                                        0, np.zeros((2, 3)), "diffuse")
        self.assertEqual(mixing.call_count, 1)

    def test_periodic_state_includes_latest_committed_progress(self):
        path = self.root / "generation_info.json"
        information = {"status": "running", "active_phase": "train 样本生成", "active_split": "train"}
        persist = runner._StateWriter(path, information, interval=0)
        progress = SimpleNamespace(completed=7, written=5, total=20,
                                   started=runner.time.perf_counter() - 2, label="train 样本生成", ordered=True)
        persist(progress)
        first = json.loads(path.read_text())
        self.assertTrue(first["heartbeat_utc"])
        self.assertEqual(first["progress"]["completed"], 7)
        self.assertEqual(first["progress"]["written"], 5)
        self.assertEqual(first["progress"]["total"], 20)
        progress.completed, progress.written = 9, 8
        persist(progress)
        second = json.loads(path.read_text())
        self.assertEqual(second["progress"]["completed"], 9)
        self.assertEqual(second["progress"]["written"], 8)
        self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_state_throttle_eventually_publishes_new_progress_without_forcing(self):
        path = self.root / "generation_info.json"
        information = {"status": "running", "current_split": "train"}
        persist = runner._StateWriter(path, information, interval=2)
        progress = SimpleNamespace(completed=1, written=1, total=20, started=0,
                                   label="train 样本生成", ordered=True)
        with patch.object(runner.time, "perf_counter", side_effect=[0, 1, 3]):
            persist(progress)
            progress.completed = progress.written = 2
            persist(progress)
            self.assertEqual(json.loads(path.read_text())["progress"]["written"], 1)
            progress.completed = progress.written = 3
            persist(progress)
        state = json.loads(path.read_text())
        self.assertEqual(state["progress"]["written"], 3)
        self.assertEqual(state["progress"]["last_written_sample_id"], "000003")
        self.assertEqual(state["progress"]["split"], "train")

    def test_failed_preflight_persists_final_status(self):
        information = {"status": "prepared", "completed_counts": {}}
        with (patch.object(runner, "verify_data_imports"),
              patch.object(runner, "prepare_indexes", side_effect=ValueError("invalid source fixture")),
              redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError, "invalid source fixture"):
                runner._run_prepared_generation({}, None, self.root, information, None)
        persisted = json.loads((self.root / "generation_info.json").read_text())
        self.assertEqual(persisted["status"], "failed")
        self.assertEqual(persisted["error"]["type"], "ValueError")
        self.assertIn("invalid source fixture", persisted["error"]["message"])
        self.assertTrue(persisted["finished_utc"])


if __name__ == "__main__":
    unittest.main()
