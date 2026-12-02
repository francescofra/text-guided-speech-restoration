"""Mini-FlowSE: Lightweight Conditional Flow Matching model for text-guided GSR.

Architecture (Option B + Frozen WavLM-base-plus + Frozen Vocos 24 kHz):
- Target space: normalized 24 kHz Log-Mel spectrogram matching
  ``charactr/vocos-mel-24khz`` (100 mel bins, n_fft=1024, hop_length=256),
  eliminating pointwise waveform phase penalties that caused modality collapse.
- Acoustic conditioning: degraded Log-Mel + frame observation mask + optional
  frozen ``microsoft/wavlm-base-plus`` SSL features (16 kHz, weighted layer sum).
- Linguistic conditioning: ARPAbet phoneme encoder (Transformer) fused via
  Cross-Attention inside a compact 1D Conv-DiT backbone (~12-13M trainable params).
- Anti-collapse training: contiguous audio time-masking (20-30%, 100-300 ms
  blocks) + text dropout (15-20%) + extra loss weight on masked frames.
- Inference: 8-10 step ODE solver (Euler/Midpoint) with native Classifier-Free
  Guidance (CFG) and frozen ``Vocos`` 24 kHz vocoder (invoked only at eval/infer).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from speech_restore.models.pretrained_restoration import (
    bandlimited_resample_waveform,
    in_gap_boundary_align_and_blend,
    project_sample_mask_to_frames,
)
from speech_restore.text.g2p import ARPABET_VOCABULARY


@dataclass
class MiniFlowSEConfig:
    vocab_size: int = len(ARPABET_VOCABULARY.tokens)
    pad_id: int = 0
    bos_id: int = 2
    eos_id: int = 3
    null_id: int = 4
    n_mels: int = 100
    hidden_dim: int = 320
    depth: int = 6
    heads: int = 8
    ff_dim: int = 896
    time_dim: int = 160
    text_layers: int = 2
    dropout: float = 0.1
    use_text: bool = True
    use_wavlm: bool = True
    wavlm_model_id: str = "microsoft/wavlm-base-plus"
    ssl_dim: int = 768
    ssl_proj_dim: int = 128
    ssl_num_layers: int = 13
    vocoder_type: str = "vocos_24k"
    vocos_model_id: str = "charactr/vocos-mel-24khz"
    hifigan_model_id: str = "speechbrain/tts-hifigan-libritts-16kHz"
    sample_rate: int = 16_000
    vocos_sample_rate: int = 24_000
    vocos_n_fft: int = 1024
    vocos_hop_length: int = 256
    mel_mean: float = -1.75
    mel_std: float = 3.85
    sigma_min: float = 1e-4
    prediction_type: str = "x1"
    audio_time_mask_prob: float = 0.70
    audio_time_mask_ratio: tuple[float, float] = (0.20, 0.30)
    audio_time_mask_block_ms: tuple[float, float] = (100.0, 300.0)
    text_dropout_prob: float = 0.20
    masked_loss_weight: float = 2.5
    ctc_loss_weight: float = 0.0
    compose_observed_waveform: bool = False
    time_sampling: str = "uniform"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MiniFlowSEConfig:
        valid_fields = cls.__dataclass_fields__.keys()
        kwargs: dict[str, Any] = {}
        for key, value in payload.items():
            if key not in valid_fields:
                continue
            if key in ("audio_time_mask_ratio", "audio_time_mask_block_ms"):
                kwargs[key] = (float(value[0]), float(value[1]))
            else:
                kwargs[key] = value
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in self.__dict__.items()
        }


@dataclass
class MiniFlowSELossOutput:
    total_loss: torch.Tensor
    masked_loss: torch.Tensor
    observed_loss: torch.Tensor
    masked_frame_fraction: float
    text_dropped_fraction: float
    ctc_loss: torch.Tensor | None = None


@dataclass
class MiniFlowSERestoreOutput:
    restored_waveform: torch.Tensor
    predicted_mel: torch.Tensor
    degraded_mel: torch.Tensor
    frame_observed: torch.Tensor


def _build_htk_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Create an HTK mel filterbank matching torchaudio/Vocos ``mel_scale='htk'``."""
    f_max = float(sample_rate) / 2.0 if f_max is None else float(f_max)

    def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
        return 2595.0 * torch.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    m_min = hz_to_mel(torch.tensor(float(f_min)))
    m_max = hz_to_mel(torch.tensor(float(f_max)))
    m_pts = torch.linspace(m_min, m_max, n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].unsqueeze(0).clamp_min(1e-8)
    up_slopes = slopes[:, 2:] / f_diff[1:].unsqueeze(0).clamp_min(1e-8)
    fb = torch.maximum(torch.zeros(1), torch.minimum(down_slopes, up_slopes))
    return fb.transpose(0, 1).contiguous()  # [n_mels, n_freqs]


class VocosMelExtractor(nn.Module):
    """24 kHz Log-Mel extractor matching ``charactr/vocos-mel-24khz``."""

    def __init__(
        self,
        *,
        sample_rate: int = 24_000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 100,
        mel_mean: float = -1.75,
        mel_std: float = 3.85,
        vocos_feature_extractor: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.mel_mean = float(mel_mean)
        self.mel_std = float(mel_std)
        self._vocos_extractor = vocos_feature_extractor
        self.register_buffer(
            "mel_basis",
            _build_htk_mel_filterbank(sample_rate, n_fft, n_mels),
            persistent=False,
        )
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def extract_raw(self, waveform_24k: torch.Tensor) -> torch.Tensor:
        """Return unnormalized Vocos-scale Log-Mel ``[B, n_mels, T_mel]``."""
        work = waveform_24k.float()
        with torch.amp.autocast(device_type=work.device.type, enabled=False):
            if self._vocos_extractor is not None:
                with torch.no_grad():
                    return self._vocos_extractor(work).float()
            spec = torch.stft(
                work,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window.to(device=work.device, dtype=torch.float32),
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            mag = spec.abs()
            mel = torch.matmul(self.mel_basis.to(device=work.device, dtype=torch.float32), mag)
            return torch.log(mel.clamp_min(1e-7))

    def normalize(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mel_mean) / self.mel_std

    def denormalize(self, mel_norm: torch.Tensor) -> torch.Tensor:
        return mel_norm * self.mel_std + self.mel_mean

    def forward(self, waveform_24k: torch.Tensor) -> torch.Tensor:
        return self.normalize(self.extract_raw(waveform_24k))


def _build_slaney_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Create a Slaney-scale, Slaney-normalized mel filterbank matching torchaudio/SpeechBrain."""
    f_max = float(sample_rate) / 2.0 if f_max is None else float(f_max)
    n_freqs = n_fft // 2 + 1
    try:
        import torchaudio.functional as ta_f  # type: ignore[import-not-found]

        fb = ta_f.melscale_fbanks(
            n_freqs=n_freqs,
            f_min=float(f_min),
            f_max=float(f_max),
            n_mels=int(n_mels),
            sample_rate=int(sample_rate),
            norm="slaney",
            mel_scale="slaney",
        )
        return fb.transpose(0, 1).contiguous().float()  # [n_mels, n_freqs]
    except ImportError:
        pass

    # Pure-PyTorch Slaney mel scale & area normalization (matches librosa/torchaudio exactly)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(freq: float) -> float:
        if freq >= min_log_hz:
            return min_log_mel + math.log(freq / min_log_hz) / logstep
        return freq / f_sp

    def mel_to_hz(mels: torch.Tensor) -> torch.Tensor:
        linear = mels * f_sp
        log_part = min_log_hz * torch.exp(logstep * (mels - min_log_mel))
        return torch.where(mels >= min_log_mel, log_part, linear)

    all_freqs = torch.linspace(0.0, float(sample_rate) / 2.0, n_freqs)
    m_pts = torch.linspace(hz_to_mel(float(f_min)), hz_to_mel(float(f_max)), n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].unsqueeze(0).clamp_min(1e-8)
    up_slopes = slopes[:, 2:] / f_diff[1:].unsqueeze(0).clamp_min(1e-8)
    fb = torch.maximum(torch.zeros(1), torch.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels]).clamp_min(1e-8)
    fb = fb * enorm.unsqueeze(0)
    return fb.transpose(0, 1).contiguous().float()  # [n_mels, n_freqs]


class HiFiGAN16kMelExtractor(nn.Module):
    """Native 16 kHz 80-bin Log-Mel extractor matching ``speechbrain/tts-hifigan-libritts-16kHz``."""

    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: float = 8_000.0,
        mel_mean: float = -5.5,
        mel_std: float = 2.5,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.mel_mean = float(mel_mean)
        self.mel_std = float(mel_std)
        self.pad = (self.n_fft - self.hop_length) // 2
        self.register_buffer(
            "mel_basis",
            _build_slaney_mel_filterbank(sample_rate, n_fft, n_mels, f_min=f_min, f_max=f_max),
            persistent=False,
        )
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def extract_raw(self, waveform_16k: torch.Tensor) -> torch.Tensor:
        """Return unnormalized SpeechBrain HiFi-GAN Log-Mel ``[B, 80, T_mel]``."""
        work = waveform_16k.float()
        with torch.amp.autocast(device_type=work.device.type, enabled=False):
            pad_mode = "reflect" if work.shape[-1] > self.pad else "replicate"
            padded = F.pad(work.unsqueeze(1), (self.pad, self.pad), mode=pad_mode).squeeze(1)
            spec = torch.stft(
                padded,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window.to(device=work.device, dtype=torch.float32),
                center=False,
                return_complex=True,
            )
            mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-9)
            mel = torch.matmul(self.mel_basis.to(device=work.device, dtype=torch.float32), mag)
            return torch.log(mel.clamp_min(1e-5))

    def normalize(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mel_mean) / self.mel_std

    def denormalize(self, mel_norm: torch.Tensor) -> torch.Tensor:
        return mel_norm * self.mel_std + self.mel_mean

    def forward(self, waveform_16k: torch.Tensor) -> torch.Tensor:
        return self.normalize(self.extract_raw(waveform_16k))


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional or scalar-timestep embedding."""

    def __init__(self, dim: int, max_len: int = 4096) -> None:
        super().__init__()
        self.dim = int(dim)
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        half = dim // 2
        freqs = torch.exp(
            torch.arange(half, dtype=torch.float32) * (-math.log(10_000.0) / max(half - 1, 1))
        )
        table = torch.zeros(max_len, dim, dtype=torch.float32)
        table[:, 0::2] = torch.sin(positions * freqs[: table[:, 0::2].shape[1]])
        table[:, 1::2] = torch.cos(positions * freqs[: table[:, 1::2].shape[1]])
        self.register_buffer("table", table, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(x)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.table.shape[0]:
            raise ValueError(f"Sequence length {x.shape[1]} exceeds max_len {self.table.shape[0]}")
        return x + self.table[: x.shape[1]].to(device=x.device, dtype=x.dtype)

    def forward_timestep(self, t: torch.Tensor) -> torch.Tensor:
        """Embed scalar flow time ``t [B]`` in ``[0, 1]`` into ``[B, dim]``."""
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32)
            * (-math.log(10_000.0) / max(half - 1, 1))
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat((torch.sin(args), torch.cos(args)), dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(t.dtype)


class ConvFFN1d(nn.Module):
    """Depthwise-conv augmented FFN for fast spectral continuity convergence."""

    def __init__(self, dim: int, ff_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, ff_dim)
        self.dwconv = nn.Conv1d(ff_dim, ff_dim, kernel_size=5, padding=2, groups=ff_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ff_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(self.act(h))
        return self.drop(self.fc2(h))


class FlowDiTBlock1d(nn.Module):
    """1D Diffusion/Flow Transformer block with AdaLN-Zero and optional phoneme Cross-Attention."""

    def __init__(
        self,
        *,
        dim: int,
        heads: int,
        ff_dim: int,
        time_dim: int,
        dropout: float = 0.1,
        use_text: bool = True,
    ) -> None:
        super().__init__()
        self.use_text = bool(use_text)
        num_mod = 9 if self.use_text else 6
        self.ada_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, num_mod * dim),
        )
        # Initialize shift/scale to 0 and gates to small positive value so text receives gradient from step 1
        nn.init.zeros_(self.ada_proj[1].weight)
        nn.init.zeros_(self.ada_proj[1].bias)
        with torch.no_grad():
            bias = self.ada_proj[1].bias.view(num_mod, dim)
            bias[2].fill_(0.1)  # gate_msa
            if self.use_text:
                bias[5].fill_(0.2)  # gate_ca (prevents cross-attention starvation)
                bias[8].fill_(0.1)  # gate_mlp
            else:
                bias[5].fill_(0.1)  # gate_mlp

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

        if self.use_text:
            self.norm_ca = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        else:
            self.norm_ca = None
            self.cross_attn = None

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ffn = ConvFFN1d(dim, ff_dim, dropout=dropout)

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        *,
        frame_padding: torch.Tensor | None = None,
        phoneme_feats: torch.Tensor | None = None,
        phoneme_padding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_text:
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_ca,
                scale_ca,
                gate_ca,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = self.ada_proj(time_emb).chunk(9, dim=-1)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_proj(
                time_emb
            ).chunk(6, dim=-1)

        h = self._modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.self_attn(h, h, h, key_padding_mask=frame_padding, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out

        if self.use_text and self.cross_attn is not None and self.norm_ca is not None:
            if phoneme_feats is None:
                raise ValueError("phoneme_feats required when use_text=True")
            q = self._modulate(self.norm_ca(x), shift_ca, scale_ca)
            ca_out, _ = self.cross_attn(
                q,
                phoneme_feats,
                phoneme_feats,
                key_padding_mask=phoneme_padding,
                need_weights=False,
            )
            x = x + gate_ca.unsqueeze(1) * ca_out

        h_mlp = self._modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.ffn(h_mlp)
        return x


class MiniFlowSE(nn.Module):
    """Lightweight Conditional Flow Matching model for text-guided GSR."""

    def __init__(
        self,
        config: MiniFlowSEConfig,
        *,
        ssl_encoder: nn.Module | None = None,
        vocos_model: nn.Module | None = None,
        vocoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.ssl_encoder = ssl_encoder
        self.vocos = vocoder if vocoder is not None else vocos_model

        if self.ssl_encoder is not None:
            self.ssl_encoder.eval()
            for p in self.ssl_encoder.parameters():
                p.requires_grad_(False)
        if self.vocos is not None:
            self.vocos.eval()
            for p in self.vocos.parameters():
                p.requires_grad_(False)

        if config.vocoder_type == "hifigan_16k":
            self.mel_extractor: nn.Module = HiFiGAN16kMelExtractor(
                sample_rate=config.sample_rate,
                n_fft=config.vocos_n_fft,
                hop_length=config.vocos_hop_length,
                n_mels=config.n_mels,
                f_min=0.0,
                f_max=float(config.sample_rate) / 2.0,
                mel_mean=config.mel_mean,
                mel_std=config.mel_std,
            )
        elif config.vocoder_type == "vocos_24k":
            vocos_fe = getattr(self.vocos, "feature_extractor", None) if self.vocos is not None else None
            self.mel_extractor = VocosMelExtractor(
                sample_rate=config.vocos_sample_rate,
                n_fft=config.vocos_n_fft,
                hop_length=config.vocos_hop_length,
                n_mels=config.n_mels,
                mel_mean=config.mel_mean,
                mel_std=config.mel_std,
                vocos_feature_extractor=vocos_fe,
            )
        else:
            raise ValueError(f"Unsupported vocoder_type: {config.vocoder_type!r}")
        if config.prediction_type not in ("x1", "velocity"):
            raise ValueError(
                f"Unsupported prediction_type: {config.prediction_type!r}; expected 'x1' or 'velocity'"
            )

        # Learnable tokens replacing time-masked frames in conditioning
        self.mask_mel_token = nn.Parameter(torch.zeros(1, config.n_mels, 1))

        in_channels = config.n_mels * 2 + 1  # [x_t, mel_cond, cond_observed]
        if config.use_wavlm:
            self.ssl_layer_weights = nn.Parameter(torch.zeros(config.ssl_num_layers))
            self.ssl_norm = nn.LayerNorm(config.ssl_dim)
            self.ssl_proj = nn.Linear(config.ssl_dim, config.ssl_proj_dim)
            self.mask_ssl_token = nn.Parameter(torch.zeros(1, config.ssl_proj_dim, 1))
            in_channels += config.ssl_proj_dim
        else:
            self.ssl_layer_weights = None
            self.ssl_norm = None
            self.ssl_proj = None
            self.mask_ssl_token = None

        self.input_stem = nn.Sequential(
            nn.Conv1d(in_channels, config.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(config.hidden_dim, config.hidden_dim, kernel_size=3, padding=1),
        )
        self.pos_emb = SinusoidalPosEmb(config.hidden_dim, max_len=4096)
        self.time_pos = SinusoidalPosEmb(config.time_dim, max_len=16)
        self.time_mlp = nn.Sequential(
            nn.Linear(config.time_dim, config.time_dim * 2),
            nn.SiLU(),
            nn.Linear(config.time_dim * 2, config.time_dim),
        )

        if config.use_text:
            self.phoneme_embedding = nn.Embedding(
                config.vocab_size, config.hidden_dim, padding_idx=config.pad_id
            )
            self.text_pos = SinusoidalPosEmb(config.hidden_dim, max_len=512)
            text_layer = nn.TransformerEncoderLayer(
                d_model=config.hidden_dim,
                nhead=config.heads,
                dim_feedforward=config.ff_dim,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.text_encoder = nn.TransformerEncoder(
                text_layer, num_layers=config.text_layers, enable_nested_tensor=False
            )
        else:
            self.phoneme_embedding = None
            self.text_pos = None
            self.text_encoder = None

        self.blocks = nn.ModuleList(
            FlowDiTBlock1d(
                dim=config.hidden_dim,
                heads=config.heads,
                ff_dim=config.ff_dim,
                time_dim=config.time_dim,
                dropout=config.dropout,
                use_text=config.use_text,
            )
            for _ in range(config.depth)
        )
        self.final_norm = nn.LayerNorm(config.hidden_dim, eps=1e-6)
        self.final_proj = nn.Linear(config.hidden_dim, config.n_mels)
        nn.init.normal_(self.final_proj.weight, std=0.02)
        nn.init.zeros_(self.final_proj.bias)
        if config.use_text and config.ctc_loss_weight > 0.0:
            self.ctc_head: nn.Linear | None = nn.Linear(config.hidden_dim, config.vocab_size)
        else:
            self.ctc_head = None

    @property
    def _mel_sample_rate(self) -> int:
        if self.config.vocoder_type == "hifigan_16k":
            return int(self.config.sample_rate)
        return int(self.config.vocos_sample_rate)

    @property
    def _mel_hop_length(self) -> int:
        return int(self.config.vocos_hop_length)

    def train(self, mode: bool = True) -> MiniFlowSE:
        super().train(mode)
        if self.ssl_encoder is not None:
            self.ssl_encoder.eval()
        if self.vocos is not None:
            self.vocos.eval()
        return self

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return compact state dict excluding frozen WavLM and Vocos weights."""
        return {
            name: tensor.detach().cpu()
            for name, tensor in self.state_dict().items()
            if not name.startswith(("ssl_encoder.", "vocos.", "mel_extractor._vocos_extractor."))
        }

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        incompatible = self.load_state_dict(state, strict=False)
        unexpected = [
            k
            for k in incompatible.unexpected_keys
            if not k.startswith(("ssl_encoder.", "vocos.", "mel_extractor._vocos_extractor."))
        ]
        missing = [
            k
            for k in incompatible.missing_keys
            if not k.startswith(("ssl_encoder.", "vocos.", "mel_extractor._vocos_extractor."))
        ]
        if unexpected or missing:
            raise ValueError(
                f"Trainable checkpoint mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )

    def _extract_ssl_features(
        self,
        degraded_16k: torch.Tensor,
        valid_samples: torch.Tensor,
        target_frames: int,
    ) -> torch.Tensor | None:
        if not self.config.use_wavlm:
            return None
        if self.ssl_encoder is None or self.ssl_proj is None or self.ssl_norm is None:
            # Graceful zeros if WavLM wasn't attached (e.g. lightweight unit test)
            return torch.zeros(
                (degraded_16k.shape[0], self.config.ssl_proj_dim, target_frames),
                device=degraded_16k.device,
                dtype=degraded_16k.dtype,
            )
        self.ssl_encoder.eval()
        ssl_param = next(self.ssl_encoder.parameters(), None)
        ssl_input = (
            degraded_16k.to(dtype=ssl_param.dtype)
            if ssl_param is not None and ssl_param.is_floating_point()
            else degraded_16k
        )
        with torch.no_grad():
            outputs = self.ssl_encoder(
                ssl_input,
                attention_mask=valid_samples.long(),
                output_hidden_states=True,
                return_dict=True,
            )
            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states is not None and self.ssl_layer_weights is not None:
                stacked = torch.stack(list(hidden_states), dim=0).detach()  # [L, B, T_ssl, D]
            else:
                stacked = None
                last_hidden = outputs.last_hidden_state.detach()

        if stacked is not None and self.ssl_layer_weights is not None:
            num_l = stacked.shape[0]
            weights = F.softmax(self.ssl_layer_weights[:num_l], dim=0).view(num_l, 1, 1, 1)
            feat = (stacked.to(weights.dtype) * weights).sum(dim=0)
        else:
            feat = last_hidden

        feat = self.ssl_proj(self.ssl_norm(feat.to(self.ssl_proj.weight.dtype)))  # [B, T_ssl, C]
        feat = feat.transpose(1, 2)  # [B, C, T_ssl]
        return F.interpolate(feat, size=target_frames, mode="linear", align_corners=False)

    def _encode_phonemes(
        self,
        phoneme_ids: torch.Tensor | None,
        phoneme_padding: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.config.use_text:
            return None, None
        if phoneme_ids is None or phoneme_padding is None:
            raise ValueError("phoneme_ids and phoneme_padding are required when use_text=True")
        assert self.phoneme_embedding is not None
        assert self.text_pos is not None
        assert self.text_encoder is not None
        emb = self.text_pos(self.phoneme_embedding(phoneme_ids))
        encoded = self.text_encoder(emb, src_key_padding_mask=phoneme_padding)
        return encoded, phoneme_padding

    def _forward_backbone_with_hidden(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        mel_cond: torch.Tensor,
        cond_observed: torch.Tensor,
        *,
        valid_frames: torch.Tensor | None = None,
        ssl_cond: torch.Tensor | None = None,
        phoneme_feats: torch.Tensor | None = None,
        phoneme_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs_float = cond_observed.to(x_t.dtype).unsqueeze(1)  # [B, 1, T]
        masked_mel = torch.where(
            cond_observed.unsqueeze(1),
            mel_cond.to(x_t.dtype),
            self.mask_mel_token.to(x_t.dtype),
        )
        parts = [x_t, masked_mel, obs_float]
        if self.config.use_wavlm:
            if ssl_cond is None:
                ssl_cond = torch.zeros(
                    (x_t.shape[0], self.config.ssl_proj_dim, x_t.shape[-1]),
                    device=x_t.device,
                    dtype=x_t.dtype,
                )
            assert self.mask_ssl_token is not None
            masked_ssl = torch.where(
                cond_observed.unsqueeze(1),
                ssl_cond.to(x_t.dtype),
                self.mask_ssl_token.to(x_t.dtype),
            )
            parts.append(masked_ssl)

        h = self.input_stem(torch.cat(parts, dim=1)).transpose(1, 2)  # [B, T, D]
        h = self.pos_emb.forward_sequence(h)
        t_emb = self.time_mlp(self.time_pos.forward_timestep(t).to(h.dtype))

        frame_padding = (~valid_frames) if valid_frames is not None else None
        for block in self.blocks:
            h = block(
                h,
                t_emb,
                frame_padding=frame_padding,
                phoneme_feats=phoneme_feats,
                phoneme_padding=phoneme_padding,
            )
        h_norm = self.final_norm(h)
        out = self.final_proj(h_norm).transpose(1, 2)  # [B, n_mels, T]
        return out, obs_float, h_norm

    def _forward_backbone(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        mel_cond: torch.Tensor,
        cond_observed: torch.Tensor,
        *,
        valid_frames: torch.Tensor | None = None,
        ssl_cond: torch.Tensor | None = None,
        phoneme_feats: torch.Tensor | None = None,
        phoneme_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, obs_float, _ = self._forward_backbone_with_hidden(
            x_t,
            t,
            mel_cond,
            cond_observed,
            valid_frames=valid_frames,
            ssl_cond=ssl_cond,
            phoneme_feats=phoneme_feats,
            phoneme_padding=phoneme_padding,
        )
        return out, obs_float

    def predict_x1(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        mel_cond: torch.Tensor,
        cond_observed: torch.Tensor,
        *,
        valid_frames: torch.Tensor | None = None,
        ssl_cond: torch.Tensor | None = None,
        phoneme_feats: torch.Tensor | None = None,
        phoneme_padding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict clean normalized Log-Mel ``x1_hat`` with residual skip on observed frames."""
        delta, obs_float = self._forward_backbone(
            x_t,
            t,
            mel_cond,
            cond_observed,
            valid_frames=valid_frames,
            ssl_cond=ssl_cond,
            phoneme_feats=phoneme_feats,
            phoneme_padding=phoneme_padding,
        )
        # Residual skip anchors observed frames to mel_degraded; masked frames synthesize from scratch
        x1_hat = obs_float * mel_cond.to(delta.dtype) + delta
        if valid_frames is not None:
            x1_hat = x1_hat * valid_frames.to(x1_hat.dtype).unsqueeze(1)
        return x1_hat

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        mel_cond: torch.Tensor,
        cond_observed: torch.Tensor,
        *,
        valid_frames: torch.Tensor | None = None,
        ssl_cond: torch.Tensor | None = None,
        phoneme_feats: torch.Tensor | None = None,
        phoneme_padding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict OT-CFM velocity field ``v_theta(x_t, t | audio, text)`` with shape ``[B, n_mels, T]``."""
        if self.config.prediction_type == "x1":
            x1_hat = self.predict_x1(
                x_t,
                t,
                mel_cond,
                cond_observed,
                valid_frames=valid_frames,
                ssl_cond=ssl_cond,
                phoneme_feats=phoneme_feats,
                phoneme_padding=phoneme_padding,
            )
            one_minus_sigma = 1.0 - self.config.sigma_min
            t_view = t.view(-1, 1, 1).to(x_t.dtype)
            denom = (1.0 - one_minus_sigma * t_view).clamp_min(1e-3)
            velocity = (x1_hat - one_minus_sigma * x_t) / denom
            if valid_frames is not None:
                velocity = velocity * valid_frames.to(velocity.dtype).unsqueeze(1)
            return velocity

        velocity, _ = self._forward_backbone(
            x_t,
            t,
            mel_cond,
            cond_observed,
            valid_frames=valid_frames,
            ssl_cond=ssl_cond,
            phoneme_feats=phoneme_feats,
            phoneme_padding=phoneme_padding,
        )
        if valid_frames is not None:
            velocity = velocity * valid_frames.to(velocity.dtype).unsqueeze(1)
        return velocity

    def _sample_anti_collapse_time_mask(
        self,
        valid_frames: torch.Tensor,
    ) -> torch.Tensor:
        """Generate contiguous 100-300 ms boolean frame masks (True = masked) for training."""
        bsz, num_frames = valid_frames.shape
        device = valid_frames.device
        mask = torch.zeros((bsz, num_frames), dtype=torch.bool, device=device)
        if self.config.audio_time_mask_prob <= 0.0:
            return mask

        frame_ms = 1000.0 * self._mel_hop_length / float(self._mel_sample_rate)
        min_blk = max(1, round(self.config.audio_time_mask_block_ms[0] / frame_ms))
        max_blk = max(min_blk, round(self.config.audio_time_mask_block_ms[1] / frame_ms))
        r_lo, r_hi = self.config.audio_time_mask_ratio

        for b in range(bsz):
            if float(torch.rand((), device=device).item()) >= self.config.audio_time_mask_prob:
                continue
            vlen = int(valid_frames[b].sum().item())
            if vlen <= 2:
                continue
            ratio = r_lo + (r_hi - r_lo) * float(torch.rand((), device=device).item())
            target = max(1, round(vlen * ratio))
            cur_max = min(max_blk, max(min_blk, vlen // 2))
            masked_so_far = 0
            for _ in range(16):
                if masked_so_far >= target:
                    break
                rem = target - masked_so_far
                hi = min(cur_max, max(min_blk, rem))
                blk = int(torch.randint(min_blk, hi + 1, (1,), device=device).item())
                blk = min(blk, vlen)
                start = int(torch.randint(0, max(1, vlen - blk + 1), (1,), device=device).item())
                mask[b, start : start + blk] = True
                masked_so_far = int(mask[b, :vlen].sum().item())
        return mask & valid_frames

    def _apply_text_dropout_with_mask(
        self,
        phoneme_ids: torch.Tensor,
        phoneme_padding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        bsz, seq_len = phoneme_ids.shape
        device = phoneme_ids.device
        no_drop = torch.zeros(bsz, dtype=torch.bool, device=device)
        if not self.config.use_text or self.config.text_dropout_prob <= 0.0:
            return phoneme_ids, phoneme_padding, no_drop, 0.0
        drop = torch.rand(bsz, device=device) < self.config.text_dropout_prob
        if not bool(drop.any()):
            return phoneme_ids, phoneme_padding, no_drop, 0.0
        new_ids = phoneme_ids.clone()
        new_pad = phoneme_padding.clone()
        null_seq = torch.full((seq_len,), self.config.pad_id, dtype=torch.long, device=device)
        null_seq[0] = self.config.bos_id
        if seq_len >= 2:
            null_seq[1] = self.config.null_id
        if seq_len >= 3:
            null_seq[2] = self.config.eos_id
        null_pad = null_seq.eq(self.config.pad_id)
        new_ids[drop] = null_seq
        new_pad[drop] = null_pad
        return new_ids, new_pad, drop, float(drop.float().mean().item())

    def _apply_text_dropout(
        self,
        phoneme_ids: torch.Tensor,
        phoneme_padding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        new_ids, new_pad, _, frac = self._apply_text_dropout_with_mask(
            phoneme_ids, phoneme_padding
        )
        return new_ids, new_pad, frac

    def _compute_auxiliary_ctc_loss(
        self,
        h_norm: torch.Tensor,
        phoneme_ids: torch.Tensor,
        valid_frames: torch.Tensor,
        text_dropped_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute auxiliary monotonic CTC phoneme alignment loss on DiT hidden states."""
        assert self.ctc_head is not None
        device = h_norm.device
        logits = self.ctc_head(h_norm).float()  # [B, T, V]
        log_probs = F.log_softmax(logits, dim=-1)

        special = {
            self.config.pad_id,
            self.config.bos_id,
            self.config.eos_id,
            self.config.null_id,
        }
        keep_indices: list[int] = []
        target_chunks: list[torch.Tensor] = []
        input_lengths: list[int] = []
        target_lengths: list[int] = []

        for b in range(h_norm.shape[0]):
            if bool(text_dropped_mask[b].item()):
                continue
            vlen = int(valid_frames[b].sum().item())
            if vlen <= 1:
                continue
            toks = [int(tok) for tok in phoneme_ids[b].tolist() if int(tok) not in special]
            if not toks or len(toks) > vlen:
                continue
            keep_indices.append(b)
            target_chunks.append(torch.tensor(toks, dtype=torch.long, device=device))
            input_lengths.append(vlen)
            target_lengths.append(len(toks))

        if not keep_indices:
            return torch.zeros((), device=device, dtype=torch.float32)

        idx = torch.tensor(keep_indices, dtype=torch.long, device=device)
        sub_log_probs = log_probs.index_select(0, idx).transpose(0, 1)  # [T, B_keep, V]
        targets_1d = torch.cat(target_chunks, dim=0)
        in_lens = torch.tensor(input_lengths, dtype=torch.long, device=device)
        tgt_lens = torch.tensor(target_lengths, dtype=torch.long, device=device)
        return F.ctc_loss(
            sub_log_probs,
            targets_1d,
            in_lens,
            tgt_lens,
            blank=self.config.pad_id,
            reduction="mean",
            zero_infinity=True,
        )

    def _prepare_mel_and_masks(
        self,
        degraded_16k: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        clean_16k: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        mel_sr = self._mel_sample_rate
        hop = self._mel_hop_length
        ratio = float(mel_sr) / float(self.config.sample_rate)

        if mel_sr == self.config.sample_rate:
            mel_degraded = self.mel_extractor(degraded_16k)
            mel_clean = self.mel_extractor(clean_16k) if clean_16k is not None else None
        else:
            target_mel_len = max(1, round(degraded_16k.shape[-1] * ratio))
            degraded_mel_wav = bandlimited_resample_waveform(
                degraded_16k,
                self.config.sample_rate,
                mel_sr,
                target_length=target_mel_len,
            )
            mel_degraded = self.mel_extractor(degraded_mel_wav)
            mel_clean = None
            if clean_16k is not None:
                clean_mel_wav = bandlimited_resample_waveform(
                    clean_16k,
                    self.config.sample_rate,
                    mel_sr,
                    target_length=target_mel_len,
                )
                mel_clean = self.mel_extractor(clean_mel_wav)

        num_frames = mel_degraded.shape[-1]
        frame_observed = project_sample_mask_to_frames(
            time_observed,
            valid_samples,
            num_frames=num_frames,
            hop_length=hop,
            sample_rate_ratio=ratio,
            conservative_missing=True,
        )
        valid_frames = project_sample_mask_to_frames(
            valid_samples,
            torch.ones_like(valid_samples),
            num_frames=num_frames,
            hop_length=hop,
            sample_rate_ratio=ratio,
            conservative_missing=False,
        )
        return mel_degraded, mel_clean, frame_observed, valid_frames

    def compute_cfm_loss(
        self,
        degraded_waveform: torch.Tensor,
        clean_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        phoneme_ids: torch.Tensor | None = None,
        phoneme_padding: torch.Tensor | None = None,
    ) -> MiniFlowSELossOutput:
        """Compute masked OT-CFM loss with anti-collapse masking and optional auxiliary CTC loss."""
        mel_degraded, mel_clean, frame_observed, valid_frames = self._prepare_mel_and_masks(
            degraded_waveform, time_observed, valid_samples, clean_16k=clean_waveform
        )
        assert mel_clean is not None

        # Anti-collapse audio time-masking on conditioning during training (zeroes waveform for both Mel & WavLM)
        cond_observed = frame_observed & valid_frames
        cond_wav = degraded_waveform
        if self.training and self.config.audio_time_mask_prob > 0.0:
            extra_mask = self._sample_anti_collapse_time_mask(valid_frames)
            cond_observed = cond_observed & (~extra_mask)
            if bool(extra_mask.any()):
                wav_keep = (
                    F.interpolate(
                        (~extra_mask).float().unsqueeze(1),
                        size=degraded_waveform.shape[-1],
                        mode="nearest",
                    )
                    .squeeze(1)
                    .bool()
                )
                cond_wav = torch.where(
                    wav_keep, degraded_waveform, torch.zeros_like(degraded_waveform)
                )
                mel_degraded, _, _, _ = self._prepare_mel_and_masks(
                    cond_wav, time_observed, valid_samples, clean_16k=None
                )

        ssl_cond = self._extract_ssl_features(
            cond_wav, valid_samples, mel_degraded.shape[-1]
        )

        # Anti-collapse text dropout enabling CFG
        bsz = mel_clean.shape[0]
        device = mel_clean.device
        text_dropped_frac = 0.0
        text_drop_mask = torch.zeros(bsz, dtype=torch.bool, device=device)
        if self.config.use_text:
            assert phoneme_ids is not None and phoneme_padding is not None
            if self.training:
                phoneme_ids, phoneme_padding, text_drop_mask, text_dropped_frac = (
                    self._apply_text_dropout_with_mask(phoneme_ids, phoneme_padding)
                )
        phoneme_feats, phoneme_pad = self._encode_phonemes(phoneme_ids, phoneme_padding)

        if self.config.time_sampling == "logit_normal":
            t = torch.sigmoid(torch.randn(bsz, device=device)).clamp(1e-4, 1.0 - 1e-4)
        else:
            t = torch.rand(bsz, device=device).clamp(1e-4, 1.0 - 1e-4)

        x0 = torch.randn_like(mel_clean)
        t_view = t.view(bsz, 1, 1)
        sigma = self.config.sigma_min
        x_t = (1.0 - (1.0 - sigma) * t_view) * x0 + t_view * mel_clean
        target_v = mel_clean - (1.0 - sigma) * x0

        raw_out, obs_float, h_norm = self._forward_backbone_with_hidden(
            x_t,
            t,
            mel_degraded,
            cond_observed,
            valid_frames=valid_frames,
            ssl_cond=ssl_cond,
            phoneme_feats=phoneme_feats,
            phoneme_padding=phoneme_pad,
        )
        if self.config.prediction_type == "x1":
            pred_x1 = obs_float * mel_degraded.to(raw_out.dtype) + raw_out
            pred_x1 = pred_x1 * valid_frames.to(pred_x1.dtype).unsqueeze(1)
            diff = pred_x1 - mel_clean
            frame_loss = (diff.abs() + 0.5 * diff.square()).mean(dim=1)  # [B, T]
        else:
            pred_v = raw_out * valid_frames.to(raw_out.dtype).unsqueeze(1)
            frame_loss = (pred_v - target_v).square().mean(dim=1)  # [B, T]

        # Weight loss higher on time-masked / missing frames to prevent modality collapse
        masked_frames = (~cond_observed) & valid_frames
        observed_frames = cond_observed & valid_frames

        weights = torch.where(
            masked_frames,
            torch.full_like(frame_loss, self.config.masked_loss_weight),
            torch.ones_like(frame_loss),
        )
        weights = weights * valid_frames.to(frame_loss.dtype)
        total_loss = (frame_loss * weights).sum() / weights.sum().clamp_min(1.0)

        ctc_loss: torch.Tensor | None = None
        if (
            self.ctc_head is not None
            and self.config.ctc_loss_weight > 0.0
            and phoneme_ids is not None
        ):
            ctc_loss = self._compute_auxiliary_ctc_loss(
                h_norm, phoneme_ids, valid_frames, text_drop_mask
            )
            total_loss = total_loss + float(self.config.ctc_loss_weight) * ctc_loss.to(
                total_loss.dtype
            )

        masked_count = masked_frames.sum()
        masked_loss = (
            (frame_loss * masked_frames.to(frame_loss.dtype)).sum() / masked_count.clamp_min(1)
            if int(masked_count.item()) > 0
            else torch.zeros((), device=device, dtype=frame_loss.dtype)
        )
        obs_count = observed_frames.sum()
        observed_loss = (
            (frame_loss * observed_frames.to(frame_loss.dtype)).sum() / obs_count.clamp_min(1)
            if int(obs_count.item()) > 0
            else torch.zeros((), device=device, dtype=frame_loss.dtype)
        )
        masked_frac = float(masked_count.float() / valid_frames.sum().clamp_min(1).float())
        return MiniFlowSELossOutput(
            total_loss=total_loss,
            masked_loss=masked_loss,
            observed_loss=observed_loss,
            masked_frame_fraction=masked_frac,
            text_dropped_fraction=text_dropped_frac,
            ctc_loss=ctc_loss,
        )

    @staticmethod
    def _build_time_schedule(
        nfe_steps: int,
        device: torch.device,
        sway_coef: float = 0.0,
    ) -> torch.Tensor:
        if nfe_steps <= 0:
            raise ValueError(f"nfe_steps must be positive, got {nfe_steps}")
        u = torch.linspace(0.0, 1.0, nfe_steps + 1, device=device)
        if sway_coef != 0.0:
            u = u + sway_coef * (torch.cos(math.pi / 2.0 * u) - 1.0 + u)
            if torch.any(u[1:] < u[:-1]):
                raise ValueError(f"Non-monotonic time schedule produced for sway_coef={sway_coef}")
            u = u.clamp(0.0, 1.0)
            u[0] = 0.0
            u[-1] = 1.0
        return u

    @torch.no_grad()
    def sample_mel(
        self,
        degraded_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        phoneme_ids: torch.Tensor | None = None,
        phoneme_padding: torch.Tensor | None = None,
        *,
        nfe_steps: int = 10,
        cfg_scale: float = 1.5,
        sway_coef: float = 0.0,
        solver: str = "midpoint",
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Integrate the OT-CFM ODE to synthesize clean normalized Log-Mel.

        Note on ``cfg_scale``: ``cfg_scale == 0.0`` disables dual-pass CFG and runs a
        single conditional pass (for unconditional/null sampling, pass empty/null tokens);
        ``cfg_scale > 0.0`` applies ``v_uncond + cfg_scale * (v_cond - v_uncond)``.
        """
        if nfe_steps <= 0:
            raise ValueError(f"nfe_steps must be positive, got {nfe_steps}")
        if solver not in ("midpoint", "euler"):
            raise ValueError(f"Unsupported ODE solver {solver!r}; expected 'midpoint' or 'euler'")
        if cfg_scale < 0.0:
            raise ValueError(f"cfg_scale must be non-negative, got {cfg_scale}")

        mel_degraded, _, frame_observed, valid_frames = self._prepare_mel_and_masks(
            degraded_waveform, time_observed, valid_samples, clean_16k=None
        )
        ssl_cond = self._extract_ssl_features(
            degraded_waveform, valid_samples, mel_degraded.shape[-1]
        )
        cond_observed = frame_observed & valid_frames
        bsz = mel_degraded.shape[0]
        device = mel_degraded.device

        use_cfg = self.config.use_text and cfg_scale > 0.0 and phoneme_ids is not None
        phoneme_feats, phoneme_pad = self._encode_phonemes(phoneme_ids, phoneme_padding)
        null_feats = None
        null_pad = None
        if use_cfg:
            assert phoneme_ids is not None
            null_ids = torch.full(
                (bsz, 3), self.config.pad_id, dtype=torch.long, device=device
            )
            null_ids[:, 0] = self.config.bos_id
            null_ids[:, 1] = self.config.null_id
            null_ids[:, 2] = self.config.eos_id
            null_pad_mask = null_ids.eq(self.config.pad_id)
            null_feats, null_pad = self._encode_phonemes(null_ids, null_pad_mask)
            # Align sequence lengths for batched 2B forward pass
            p_len = phoneme_feats.shape[1]
            if p_len > 3:
                null_feats = F.pad(null_feats, (0, 0, 0, p_len - 3))
                null_pad = F.pad(null_pad, (0, p_len - 3), value=True)
            elif p_len < 3:
                phoneme_feats = F.pad(phoneme_feats, (0, 0, 0, 3 - p_len))
                phoneme_pad = F.pad(phoneme_pad, (0, 3 - p_len), value=True)

        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed))
            x = torch.randn(
                mel_degraded.shape, generator=generator, device=device, dtype=mel_degraded.dtype
            )
        else:
            x = torch.randn(mel_degraded.shape, device=device, dtype=mel_degraded.dtype)
        schedule = self._build_time_schedule(nfe_steps, device=device, sway_coef=sway_coef)

        def _vel(x_cur: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
            t_vec = torch.full((bsz,), float(t_scalar), device=device, dtype=x_cur.dtype)
            if not use_cfg:
                return self.predict_velocity(
                    x_cur,
                    t_vec,
                    mel_degraded,
                    cond_observed,
                    valid_frames=valid_frames,
                    ssl_cond=ssl_cond,
                    phoneme_feats=phoneme_feats,
                    phoneme_padding=phoneme_pad,
                )
            assert phoneme_feats is not None and null_feats is not None
            assert phoneme_pad is not None and null_pad is not None
            x_cat = torch.cat((x_cur, x_cur), dim=0)
            t_cat = torch.cat((t_vec, t_vec), dim=0)
            mel_cat = torch.cat((mel_degraded, mel_degraded), dim=0)
            obs_cat = torch.cat((cond_observed, cond_observed), dim=0)
            val_cat = torch.cat((valid_frames, valid_frames), dim=0)
            ssl_cat = torch.cat((ssl_cond, ssl_cond), dim=0) if ssl_cond is not None else None
            p_cat = torch.cat((phoneme_feats, null_feats), dim=0)
            ppad_cat = torch.cat((phoneme_pad, null_pad), dim=0)
            v_both = self.predict_velocity(
                x_cat,
                t_cat,
                mel_cat,
                obs_cat,
                valid_frames=val_cat,
                ssl_cond=ssl_cat,
                phoneme_feats=p_cat,
                phoneme_padding=ppad_cat,
            )
            v_cond, v_uncond = v_both.chunk(2, dim=0)
            return v_uncond + float(cfg_scale) * (v_cond - v_uncond)

        for step in range(nfe_steps):
            t0 = schedule[step]
            t1 = schedule[step + 1]
            dt = t1 - t0
            v0 = _vel(x, t0)
            if solver == "midpoint":
                t_mid = 0.5 * (t0 + t1)
                x_mid = x + 0.5 * dt * v0
                v_mid = _vel(x_mid, t_mid)
                x = x + dt * v_mid
            else:
                x = x + dt * v0

        x = x * valid_frames.to(x.dtype).unsqueeze(1)
        return x, mel_degraded, cond_observed, valid_frames

    @torch.no_grad()
    def decode_mel_to_waveform(
        self,
        mel_norm: torch.Tensor,
        target_length_16k: int,
    ) -> torch.Tensor:
        """Convert normalized Mel back to 16 kHz waveform using frozen HiFi-GAN 16 kHz or Vocos."""
        if self.vocos is None:
            raise RuntimeError("A frozen neural vocoder must be attached to decode Mel to waveform")
        if self.config.vocoder_type == "hifigan_16k":
            mel_raw = self.mel_extractor.denormalize(mel_norm.float()).clamp(-11.6, 4.0)
            wav_16k = self.vocos.decode(mel_raw)
            if wav_16k.ndim == 3:
                wav_16k = wav_16k.squeeze(1)
            cur_len = wav_16k.shape[-1]
            if cur_len > target_length_16k:
                wav_16k = wav_16k[..., :target_length_16k]
            elif cur_len < target_length_16k:
                wav_16k = F.pad(wav_16k, (0, target_length_16k - cur_len))
            return wav_16k.clamp(-1.0, 1.0)

        mel_raw = self.mel_extractor.denormalize(mel_norm.float()).clamp(-16.2, 5.0)
        wav_24k = self.vocos.decode(mel_raw)
        if wav_24k.ndim == 3:
            wav_24k = wav_24k.squeeze(1)
        wav_16k = bandlimited_resample_waveform(
            wav_24k,
            self.config.vocos_sample_rate,
            self.config.sample_rate,
            target_length=target_length_16k,
        )
        return wav_16k.clamp(-1.0, 1.0)

    @torch.no_grad()
    def restore_waveform(
        self,
        degraded_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        phoneme_ids: torch.Tensor | None = None,
        phoneme_padding: torch.Tensor | None = None,
        *,
        nfe_steps: int = 10,
        cfg_scale: float = 1.5,
        sway_coef: float = 0.0,
        solver: str = "midpoint",
        seed: int | None = 20_260_829,
    ) -> MiniFlowSERestoreOutput:
        """End-to-end restoration from degraded 16 kHz audio (+ phonemes) to clean 16 kHz audio."""
        pred_mel, deg_mel, cond_obs, _ = self.sample_mel(
            degraded_waveform,
            time_observed,
            valid_samples,
            phoneme_ids=phoneme_ids,
            phoneme_padding=phoneme_padding,
            nfe_steps=nfe_steps,
            cfg_scale=cfg_scale,
            sway_coef=sway_coef,
            solver=solver,
            seed=seed,
        )
        restored = self.decode_mel_to_waveform(pred_mel, target_length_16k=degraded_waveform.shape[-1])
        if self.config.compose_observed_waveform:
            restored = in_gap_boundary_align_and_blend(
                degraded_waveform,
                restored,
                time_observed,
                valid_samples,
                wave_unet_prediction=None,
                context_window_samples=800,
                edge_ramp_samples=64,
                max_lag_samples=16,
                match_local_rms=True,
                align_polarity=True,
            ).restored_waveform
        restored = torch.where(valid_samples, restored, torch.zeros_like(restored))
        return MiniFlowSERestoreOutput(
            restored_waveform=restored,
            predicted_mel=pred_mel,
            degraded_mel=deg_mel,
            frame_observed=cond_obs,
        )


class HiFiGAN16kVocoderWrapper(nn.Module):
    """Thin ``.decode(mel)`` wrapper around SpeechBrain's frozen 16 kHz HiFi-GAN vocoder."""

    def __init__(
        self,
        hifigan_model: nn.Module,
        device: torch.device | str = "cpu",
        *,
        hop_length: int = 256,
    ) -> None:
        super().__init__()
        self.hifigan = hifigan_model
        self._device = torch.device(device)
        self.hop_length = int(hop_length)
        self.hifigan.eval()
        for p in self.hifigan.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def decode(self, mel: torch.Tensor) -> torch.Tensor:
        """Decode unnormalized 80-bin Log-Mel ``[B, 80, T]`` to time-aligned 16 kHz ``[B, T*256]``."""
        wav = self.hifigan.decode_batch(mel.to(self._device).float())
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        # SpeechBrain HifiganGenerator.inference() pads `inference_padding` frames on BOTH ends
        # (default 5 frames = 1280 samples = 80 ms) and returns the padded waveform uncropped.
        # Symmetrically strip those padding samples so output is sample-aligned with input audio.
        expected_len = mel.shape[-1] * self.hop_length
        extra = wav.shape[-1] - expected_len
        if extra > 0:
            trim_left = extra // 2
            wav = wav[..., trim_left : trim_left + expected_len]
        return wav.to(mel.device)


def load_frozen_wavlm(
    model_id: str = "microsoft/wavlm-base-plus",
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> nn.Module:
    """Load frozen WavLM-base-plus encoder for acoustic feature extraction."""
    from transformers import AutoModel  # type: ignore[import-not-found]

    model = AutoModel.from_pretrained(model_id)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if dtype is not None:
        model = model.to(device=device, dtype=dtype)
    else:
        model = model.to(device=device)
    return model


def load_frozen_vocos(
    model_id: str = "charactr/vocos-mel-24khz",
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load frozen Vocos 24 kHz neural vocoder."""
    from vocos import Vocos  # type: ignore[import-not-found]

    vocos = Vocos.from_pretrained(model_id)
    vocos.eval()
    for p in vocos.parameters():
        p.requires_grad_(False)
    return vocos.to(device)


def load_frozen_hifigan_16k(
    model_id: str = "speechbrain/tts-hifigan-libritts-16kHz",
    device: torch.device | str = "cpu",
    *,
    savedir: str | None = None,
) -> HiFiGAN16kVocoderWrapper:
    """Load frozen SpeechBrain native 16 kHz LibriTTS HiFi-GAN vocoder."""
    from speechbrain.inference.vocoders import HIFIGAN  # type: ignore[import-not-found]

    cache_dir = savedir or f"/tmp/speechbrain_cache/{model_id.replace('/', '_')}"
    dev = torch.device(device)
    sb_device = f"cuda:{dev.index if dev.index is not None else 0}" if dev.type == "cuda" else "cpu"
    hifi = HIFIGAN.from_hparams(
        source=model_id,
        savedir=cache_dir,
        run_opts={"device": sb_device},
    )
    hifi.eval()
    return HiFiGAN16kVocoderWrapper(hifi, device=dev)
