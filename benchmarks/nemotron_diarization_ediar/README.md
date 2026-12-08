# eDIAR postprocessor for streaming Nemotron diarization

This directory documents the optional `EDIARBridge` in
`sglang_omni/models/nemotron_diarization/ediar_bridge.py`.

The bridge keeps sglang-omni's existing Nemotron streaming decoder and adds a
global open-set speaker inventory on top of its frame-level 8-slot predictions.
It uses the WeSpeaker ResNet34-LM checkpoint, including the copy packaged with
`pyannote/speaker-diarization-community-1/embedding` (the learned tensors are
the same as `Wespeaker/wespeaker-voxceleb-resnet34-LM`).

## Enable

```bash
export SGLANG_OMNI_EDIAR=1
export EDIAR_REPO=/path/to/eDIAR
export WESPEAKER_MODEL=/path/to/wespeaker_resnet34_lm.avg_model
# Optional; defaults used below.
export EDIAR_REFIT_FRAMES=25
export EDIAR_WINDOW_S=90
export EDIAR_HORIZON_S=10
```

Start the normal sglang-omni server:

```bash
python -m sglang_omni.cli serve \
  --model-path /path/to/Nemotron-3-Diarization \
  --host 0.0.0.0 --port 8000
```

Then use `stream_client.py` or the standard OpenAI-compatible diarization
WebSocket client.

## Implementation notes

- sglang-omni emits **10 ms** frame probabilities.
- eDIAR's slot-conditioned clustering expects **80 ms** frames, so the bridge
  averages each group of 8 consecutive frames (`downsample_10ms_to_80ms`).
- WeSpeaker embeddings are computed causally from the incoming PCM stream.
- The final WebSocket response contains the complete segment list; partial
  streaming updates contain only newly closed segments.
- The default configuration is designed for a 90 s context window and a 2 s
  refit interval.

## LibriSpeech-OpenSpk reproduction

The bridge was evaluated on the 18 LibriSpeech-OpenSpk sessions (K=2/4/6/8/10/12)
used by the eDIAR repository, with DER, 0.25 s collar, overlap scored, and mean
per-recording scoring.

| system | mean DER | speaker-count MAE |
|---|---:|---:|
| sglang-omni Nemotron 8-slot | 19.96 | 1.00 |
| sglang-omni + eDIAR bridge | **10.37** | **0.056** |

Per K:

| K | 8-slot | eDIAR bridge |
|---|---:|---:|
| 2 | 7.7 | **5.5** |
| 4 | 8.4 | **6.5** |
| 6 | 8.6 | **6.2** |
| 8 | 14.4 | **7.9** |
| 10 | 34.5 | **20.5** |
| 12 | 46.1 | **15.6** |

The K=10/12 improvement is the main benefit: the bridge keeps the 8-slot
decoder but registers additional speakers in the global inventory instead of
forcing every frame into one of eight channels.
