# SPDX-License-Identifier: Apache-2.0
"""Optional open-speaker eDIAR postprocessor for streaming Nemotron diarization.

The bridge keeps the original sglang-omni streaming decoder as the 8-slot
predictor. It adds a global speaker inventory driven by the same frame-level
predictions plus WeSpeaker embeddings. The external eDIAR checkout provides the
clustering implementation, so this module stays small and easy to audit.
"""

from __future__ import annotations

import os
import sys
import types
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from sglang_omni.client.types import DiarizationResult, DiarizationSegment


@dataclass(frozen=True)
class EDIARConfig:
    repo: str
    wespeaker_model: str
    window_s: float = 90.0
    horizon_s: float = 10.0
    refit_frames: int = 25

    @classmethod
    def from_env(cls) -> "EDIARConfig":
        repo = os.environ.get("EDIAR_REPO", "/workspace/eDIAR")
        model = os.environ.get(
        "WESPEAKER_MODEL",
        os.path.join(repo, "models", "wespeaker_resnet34_lm.avg_model"),
    )
        return cls(
            repo=repo,
            wespeaker_model=model,
            window_s=float(os.environ.get("EDIAR_WINDOW_S", "90")),
            horizon_s=float(os.environ.get("EDIAR_HORIZON_S", "10")),
            refit_frames=int(os.environ.get("EDIAR_REFIT_FRAMES", "25")),
        )


def _load_wespeaker_state(path: str) -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if any(k.startswith("resnet.") for k in state):
        state = {
            k[len("resnet.") :]: v
            for k, v in state.items()
            if k.startswith("resnet.")
        }
    return {k: v for k, v in state.items() if not k.startswith("projection.")}


def _labels_to_segments(
    labels: list[list[int]], step_s: float = 0.08, gap_s: float = 0.16
) -> list[DiarizationSegment]:
    """Convert per-frame speaker-id lists to merged segments."""
    open_segments: dict[int, float] = {}
    segments: list[DiarizationSegment] = []
    for t, frame_labels in enumerate(labels + [[]]):
        for speaker in list(open_segments):
            if speaker not in frame_labels and t * step_s - open_segments[speaker] >= gap_s:
                segments.append(
                    DiarizationSegment(
                        start=open_segments.pop(speaker),
                        end=t * step_s,
                        speaker=f"speaker_{speaker}",
                    )
                )
        for speaker in frame_labels:
            open_segments.setdefault(speaker, t * step_s)
    for speaker, start in open_segments.items():
        segments.append(
            DiarizationSegment(
                start=start,
                end=len(labels) * step_s,
                speaker=f"speaker_{speaker}",
            )
        )
    segments.sort(key=lambda s: (s.start, s.end, s.speaker))
    return segments




def downsample_10ms_to_80ms(
    probs: np.ndarray, remainder: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average consecutive 10 ms probabilities into eDIAR's 80 ms frame grid."""
    if len(probs) == 0:
        return np.zeros((0, 8), dtype=np.float32), remainder
    merged = np.concatenate([remainder, probs], axis=0)
    n80 = len(merged) // 8
    if n80 == 0:
        return np.zeros((0, 8), dtype=np.float32), merged
    out = merged[: n80 * 8].reshape(n80, 8, 8).mean(axis=1)
    return out, merged[n80 * 8 :]


class EDIARBridge:
    """Session-local eDIAR inventory over sglang-omni frame predictions."""

    def __init__(self, *, device: torch.device) -> None:
        self.config = EDIARConfig.from_env()
        repo = self.config.repo
        for p in (repo, os.path.join(repo, "src")):
            if p not in sys.path:
                sys.path.insert(0, p)

        from live_pipeline import LiveDiarizerInventory, LiveResNet
        from clustering_methods import OfficialEMeansSlotDiarizer
        from wespeaker_resnet import ResNet34
        import librosa

        self.device = device
        self.live_resnet_cls = LiveResNet
        self.inventory_cls = LiveDiarizerInventory
        self.diarizer_cls = OfficialEMeansSlotDiarizer

        state = _load_wespeaker_state(self.config.wespeaker_model)
        resnet = ResNet34(
            feat_dim=80,
            embed_dim=256,
            pooling_func="TSTP",
            two_emb_layer=False,
        )
        resnet.load_state_dict(state, strict=True)
        resnet = resnet.to(device).eval()
        engine = types.SimpleNamespace(
            device=device,
            resnet=resnet,
            mel_basis_80=librosa.filters.mel(
                sr=16000,
                n_fft=512,
                n_mels=80,
                fmin=20.0,
                fmax=8000.0,
                htk=True,
            ),
        )
        self.embedder = LiveResNet(engine)
        self.inventory = self.inventory_cls(
            self.diarizer_cls,
            window_s=self.config.window_s,
            horizon_s=self.config.horizon_s,
        )
        self.inventory.reset()
        self._emitted: set[tuple[float, float, str]] = set()
        self._save_prefix = os.environ.get("EDIAR_SAVE_PREFIX")
        self._prob_remainder = np.zeros((0, 8), dtype=np.float32)

    def append(
        self,
        predictions: torch.Tensor,
        audio: np.ndarray,
        *,
        duration_s: float,
        final: bool = False,
    ) -> DiarizationResult:
        probs = (
            predictions.detach().float().cpu().numpy()
            if predictions.numel()
            else np.zeros((0, 8), np.float32)
        )
        # sglang-omni emits 10 ms frame probabilities; eDIAR uses 80 ms frames.
        if len(probs):
            probs, self._prob_remainder = downsample_10ms_to_80ms(
                probs, self._prob_remainder
            )
        if final:
            e0, e9 = self.embedder.push(audio, flush=True)
        else:
            e0, e9 = self.embedder.push(audio)
        if len(probs):
            self.inventory.probs.extend(probs)
        if len(e0):
            self.inventory.e0.extend(e0)
        if len(e9):
            self.inventory.e9.extend(e9)

        tau = self.inventory.tau()
        if tau >= 20 and (tau - self.inventory.sent >= self.config.refit_frames or final):
            self.inventory.refit()
            self.inventory.sent = tau

        if final and self._save_prefix:
            np.savez(
                self._save_prefix + ".npz",
                probs=np.asarray(self.inventory.probs),
                e0=np.asarray(self.inventory.e0),
                e9=np.asarray(self.inventory.e9),
            )
        labels = list(self.inventory.cur)
        if len(labels) < tau:
            labels.extend([[] for _ in range(tau - len(labels))])
        all_segments = _labels_to_segments(labels)
        if final:
            # The final response carries the complete transcript so offline
            # scoring clients do not need to merge partial updates.
            return DiarizationResult(duration=duration_s, segments=all_segments)
        fresh = []
        for s in all_segments:
            key = (s.start, s.end, s.speaker)
            if s.end <= duration_s - 0.16 and key not in self._emitted:
                fresh.append(s)
                self._emitted.add(key)
        return DiarizationResult(duration=duration_s, segments=fresh)

class EDIAROfflineBridge:
    """Full-recording eDIAR postprocessor for uploaded-audio diarization."""

    def __init__(self, *, device: torch.device) -> None:
        self.config = EDIARConfig.from_env()
        repo = self.config.repo
        for path in (repo, os.path.join(repo, "src")):
            if path not in sys.path:
                sys.path.insert(0, path)

        import librosa

        from clustering_methods import OfficialEMeansSlotDiarizer
        from wespeaker_resnet import ResNet34

        self.device = device
        self.diarizer_cls = OfficialEMeansSlotDiarizer
        state = _load_wespeaker_state(self.config.wespeaker_model)
        self.resnet = ResNet34(
            feat_dim=80,
            embed_dim=256,
            pooling_func="TSTP",
            two_emb_layer=False,
        )
        self.resnet.load_state_dict(state, strict=True)
        self.resnet = self.resnet.to(device).eval()
        self.mel_basis_80 = librosa.filters.mel(
            sr=16000,
            n_fft=512,
            n_mels=80,
            fmin=20.0,
            fmax=8000.0,
            htk=True,
        )

    def _fbank(self, wav: np.ndarray) -> np.ndarray:
        import librosa

        pre = np.append(wav[0], wav[1:] - 0.97 * wav[:-1])
        power = np.abs(
            librosa.stft(
                pre * 32768.0,
                n_fft=512,
                hop_length=160,
                win_length=400,
                window="hann",
                center=False,
            )
        ) ** 2
        return np.log(np.maximum(self.mel_basis_80 @ power, 1e-10)).T.astype(np.float32)

    @torch.inference_mode()
    def _extract_embeddings(self, wav: np.ndarray) -> np.ndarray:
        mel = self._fbank(wav)
        total = mel.shape[0]
        chunk, context = 4800, 160
        chunks: list[torch.Tensor] = []
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            left, right = max(0, start - context), min(total, end + context)
            m = torch.from_numpy(mel[left:right]).to(self.device)
            m = m - m.mean(dim=0, keepdim=True)
            out = self.resnet.layer4(
                self.resnet.layer3(
                    self.resnet.layer2(
                        self.resnet.layer1(
                            F.relu(self.resnet.bn1(self.resnet.conv1(m.unsqueeze(0).permute(0, 2, 1).unsqueeze(1))))
                        )
                    )
                )
            )
            flat = out.squeeze(0).reshape(2560, -1)
            offset = (start - left) // 8
            chunks.append(flat[:, offset : offset + (end - start) // 8].cpu())
        frames = torch.cat(chunks, dim=1).to(self.device)
        window = int(round(1520 / 80.0))
        window += window % 2 == 0
        pad = window // 2
        windows = F.pad(frames.unsqueeze(0), (pad, window - 1 - pad), mode="replicate").squeeze(0).unfold(1, window, 1)
        stats = torch.cat([windows.mean(-1), torch.sqrt(windows.var(-1) + 1e-7)], 0).T
        return F.normalize(self.resnet.seg_1(stats), p=2, dim=-1).cpu().numpy()

    def diarize(
        self,
        waveform: np.ndarray,
        raw_probabilities: np.ndarray,
        *,
        duration_s: float,
    ) -> DiarizationResult:
        embeddings = self._extract_embeddings(np.asarray(waveform, np.float32))
        n80 = len(raw_probabilities) // 8
        if n80 == 0:
            return DiarizationResult(duration=duration_s, segments=[])
        probs80 = raw_probabilities[: n80 * 8].reshape(n80, 8, 8).mean(axis=1)
        n = min(len(embeddings), len(probs80))
        labels, _, _, _ = self.diarizer_cls(stride_ms=80).fit_predict(
            embeddings[:n], probs80[:n]
        )
        segments = _labels_to_segments(labels)
        clipped = [
            DiarizationSegment(
                start=segment.start,
                end=min(segment.end, duration_s),
                speaker=segment.speaker,
            )
            for segment in segments
            if segment.start < duration_s
        ]
        return DiarizationResult(duration=duration_s, segments=clipped)
