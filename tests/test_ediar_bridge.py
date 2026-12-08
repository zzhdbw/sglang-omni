import numpy as np

from sglang_omni.models.nemotron_diarization.ediar_bridge import (
    _labels_to_segments,
    downsample_10ms_to_80ms,
)


def test_downsample_preserves_speaker_peaks():
    probs = np.zeros((16, 8), dtype=np.float32)
    probs[:8, 2] = 0.9
    probs[8:, 5] = 0.7
    out, remaining = downsample_10ms_to_80ms(probs, np.zeros((0, 8), np.float32))
    assert out.shape == (2, 8)
    assert remaining.shape == (0, 8)
    assert np.isclose(out[0, 2], 0.9)
    assert np.isclose(out[1, 5], 0.7)


def test_downsample_keeps_remainder():
    probs = np.ones((10, 8), dtype=np.float32)
    out, remaining = downsample_10ms_to_80ms(probs, np.zeros((0, 8), np.float32))
    assert out.shape == (1, 8)
    assert remaining.shape == (2, 8)


def test_labels_to_segments_merges_gaps():
    segments = _labels_to_segments([[0], [], [0], [1], [1], []], step_s=0.08, gap_s=0.16)
    assert [(round(s.start, 2), round(s.end, 2), s.speaker) for s in segments] == [
        (0.0, 0.24, "speaker_0"),
        (0.24, 0.40, "speaker_1"),
    ]
