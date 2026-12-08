# eDIAR postprocessor for streaming and offline Nemotron diarization

This directory documents the optional `EDIARBridge` and `EDIAROfflineBridge` in
`sglang_omni/models/nemotron_diarization/ediar_bridge.py`.

The bridges keep sglang-omni's existing Nemotron inference and add a global
open-set speaker inventory on top of its frame-level 8-slot predictions. They
use the WeSpeaker ResNet34-LM checkpoint, including the copy packaged with
`pyannote/speaker-diarization-community-1/embedding` (the learned tensors are
the same as `Wespeaker/wespeaker-voxceleb-resnet34-LM`).

## Enable

```bash
export EDIAR_REPO=/path/to/eDIAR
export WESPEAKER_MODEL=/path/to/wespeaker_resnet34_lm.avg_model

# Streaming WebSocket /v1/audio/diarizations/stream
export SGLANG_OMNI_EDIAR=1
# Uploaded-audio /v1/audio/diarizations
export SGLANG_OMNI_EDIAR_OFFLINE=1

# Optional streaming settings; defaults shown.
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

## Streaming

```bash
python benchmarks/nemotron_diarization_ediar/stream_client.py \
  meeting.wav meeting.json \
  --url ws://127.0.0.1:8000/v1/audio/diarizations/stream
```

## Offline

```bash
curl -sS -F file=@meeting.wav \
  http://127.0.0.1:8000/v1/audio/diarizations \
  -o meeting.json
```

## Implementation notes

- sglang-omni emits **10 ms** frame probabilities.
- eDIAR's slot-conditioned clustering expects **80 ms** frames, so both bridges
  average each group of 8 consecutive frames (`downsample_10ms_to_80ms`).
- Streaming uses causal WeSpeaker embeddings and a 90 s inventory window.
- Offline extracts full-recording WeSpeaker embeddings and runs the original
  eDIAR `OfficialEMeansSlotDiarizer` in non-streaming mode.
- The final streaming WebSocket response contains the complete segment list;
  partial streaming updates contain only newly closed segments.

## LibriSpeech-OpenSpk reproduction

18 sessions, K=2/4/6/8/10/12, DER with 0.25 s collar, overlap scored, mean per
recording.

| system | mode | mean DER | speaker-count MAE |
|---|---|---:|---:|
| sglang-omni Nemotron 8-slot | streaming | 19.96 | 1.000 |
| sglang-omni + eDIAR bridge | streaming | **10.37** | **0.056** |
| sglang-omni Nemotron 8-slot | offline | 18.06 | 1.000 |
| sglang-omni + eDIAR offline bridge | offline | **8.65** | **0.111** |

Per K:

| K | streaming 8-slot | streaming eDIAR | offline 8-slot | offline eDIAR |
|---|---:|---:|---:|---:|
| 2 | 7.7 | **5.5** | 7.07 | **6.73** |
| 4 | 8.4 | **6.5** | 8.38 | **7.63** |
| 6 | 8.6 | **6.2** | 8.87 | **8.39** |
| 8 | 14.4 | **7.9** | 10.14 | **7.77** |
| 10 | 34.5 | **20.5** | 31.45 | **11.12** |
| 12 | 46.1 | **15.6** | 42.45 | **10.23** |

The main benefit is at K=10/12, where the 8-slot decoder cannot represent the
speaker count and the eDIAR inventory removes that hard limit.
