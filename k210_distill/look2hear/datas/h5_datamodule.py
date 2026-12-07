###
# H5DataModule - Drop-in replacement for ThreeSpeakerDataModule
# Reads from a single HDF5 file instead of 108,000 WAV files.
# 10-50x faster I/O, single file deployment.
#
# HDF5 structure expected:
#   /mixtures/{mixture_id}/
#       ├── mix   (float32, shape=[64000])
#       ├── s1    (float32, shape=[64000])
#       ├── s2    (float32, shape=[64000])
#       └── s3    (float32, shape=[64000])
#   /mixture_ids  (string array for fast indexing)
#   Root attrs: sample_rate, n_src, n_samples, target_length
###
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset, DataLoader


def normalize_tensor_wav(wav_tensor, eps=1e-8, std=None):
    mean = wav_tensor.mean(-1, keepdim=True)
    if std is None:
        std = wav_tensor.std(-1, keepdim=True)
    return (wav_tensor - mean) / (std + eps)


def _trim_active_speech(wav: np.ndarray, sample_rate: int, rms_thresh: float = 8e-4) -> np.ndarray:
    """Cắt bỏ khoảng đệm 0 ở đầu/cuối mẫu 4s của H5 để biết biên câu nói thật."""
    if wav.ndim != 1 or len(wav) == 0:
        return wav
    win = max(64, int(0.02 * sample_rate))
    if len(wav) <= win * 2:
        return wav
    n_frames = len(wav) // win
    frames = wav[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(rms.max()) if len(rms) > 0 else 0.0
    thr = max(rms_thresh, 0.04 * peak_rms)
    active = np.flatnonzero(rms >= thr)
    if len(active) == 0:
        return wav
    margin = int(0.04 * sample_rate)
    start = max(0, int(active[0]) * win - margin)
    stop = min(len(wav), int(active[-1] + 1) * win + margin)
    return wav[start:stop] if (stop - start) >= int(0.25 * sample_rate) else wav


def _apply_fade_1d(seg: np.ndarray, fade_samples: int) -> np.ndarray:
    """Vát biên Hann mềm ở đầu và cuối mỗi lượt nói để chống xung (click) khi vào/ra khoảng nghỉ."""
    n = len(seg)
    if fade_samples <= 1 or n < 4:
        return seg
    f = min(fade_samples, n // 4)
    if f <= 1:
        return seg
    out = seg.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
    out[:f] *= ramp
    out[-f:] *= ramp[::-1]
    return out


class ConversationalH5Dataset(Dataset):
    """Ghép động hội thoại 3 người nói nhiều lượt có khoảng nghỉ (`12-16s`) trực tiếp từ `data_30h.h5`.

    Giải quyết 4 sai lệch phân phối giữa Libri3Mix `4.0s` gốc và hội thoại thực tế (`KUL 40s`):
    1. Cùng một người nói (`speaker_id` trích từ `mixture_ids` nội bộ của đúng split hiện tại,
       KHÔNG chạm sang split khác) nói 2-4 câu cách nhau bởi khoảng im lặng `pause_range_sec`
       (`0.5 - 2.8s`), ép trạng thái ẩn GRU giữ danh tính kênh xuyên qua khoảng nghỉ.
    2. Vào câu lệch nhịp (`stagger_onset_prob`, `max_onset_sec`): từng người tham gia cuộc thoại
       ở các thời điểm khác nhau thay vì luôn đồng thanh tại `t = 0`.
    3. Biến thiên âm lượng độc lập từng lượt nói (`±turn_gain_db`), chặn mẹo xếp kênh theo độ to nhỏ.
    4. Pha trộn cả môi trường khô sạch (`clean_mix_prob`, `noise = 0` giống `KUL`) và môi trường
       nhiễu nền thực tế WHAM! (`noise = mix - sum(s)` sẵn có trong H5 ở mức `snr_range_db`).
    """

    def __init__(
        self,
        h5_path: str,
        subset_indices: list,
        segment: float = 12.0,
        sample_rate: int = None,
        n_src: int = None,
        normalize_audio: bool = False,
        virtual_length: int = None,
        pause_range_sec: tuple = (0.5, 2.8),
        stagger_onset_prob: float = 0.75,
        max_onset_sec: float = 2.5,
        turn_len_range_sec: tuple = (1.4, 3.6),
        turn_gain_db: float = 4.5,
        clean_mix_prob: float = 0.5,
        snr_range_db: tuple = (5.0, 20.0),
        deterministic: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        if not subset_indices:
            raise ValueError("ConversationalH5Dataset requires non-empty subset_indices to prevent split leakage")
        self.h5_path = h5_path
        self.normalize_audio = bool(normalize_audio)
        self.EPS = 1e-8
        self._h5file = None
        self.deterministic = bool(deterministic)
        self.seed = int(seed)

        with h5py.File(h5_path, "r") as f:
            actual_sr, actual_src = int(f.attrs["sample_rate"]), int(f.attrs["n_src"])
            if sample_rate is not None and sample_rate != actual_sr:
                raise ValueError(f"H5 sample_rate={actual_sr}, requested {sample_rate}")
            if n_src is not None and n_src != actual_src:
                raise ValueError(f"H5 n_src={actual_src}, requested {n_src}")
            self.sample_rate = actual_sr
            self.n_src = actual_src

            if "mixture_ids" in f:
                all_mids = list(f["mixture_ids"][:])
                if all_mids and isinstance(all_mids[0], bytes):
                    all_mids = [m.decode("utf-8") for m in all_mids]
            else:
                all_mids = list(f["mixtures"].keys())

        if segment is None or float(segment) <= 0.0:
            raise ValueError(f"ConversationalH5Dataset requires positive segment seconds, got {segment}")
        self.segment = float(segment)
        self.seg_len = int(round(self.segment * self.sample_rate))
        self.pause_min = float(pause_range_sec[0])
        self.pause_max = float(pause_range_sec[1])
        self.stagger_onset_prob = float(stagger_onset_prob)
        self.max_onset_sec = float(max_onset_sec)
        self.turn_min_sec = float(turn_len_range_sec[0])
        self.turn_max_sec = float(turn_len_range_sec[1])
        self.turn_gain_db = float(turn_gain_db)
        self.clean_mix_prob = float(clean_mix_prob)
        self.snr_min_db = float(snr_range_db[0])
        self.snr_max_db = float(snr_range_db[1])

        # Chỉ lập chỉ mục trên đúng `subset_indices` được cấp (train hoặc val riêng biệt)
        self.subset_mids = [all_mids[i] for i in subset_indices]
        spk_map: dict[str, list[tuple[str, int]]] = {}
        for local_idx, mid in enumerate(self.subset_mids):
            parts = str(mid).split("_")
            for slot_zero in range(self.n_src):
                if len(parts) == self.n_src and "-" in parts[slot_zero]:
                    spk_id = parts[slot_zero].split("-")[0]
                else:
                    spk_id = f"fallback_{local_idx}_{slot_zero}"
                spk_map.setdefault(spk_id, []).append((mid, slot_zero + 1))

        multi_spks = sorted([k for k, v in spk_map.items() if len(v) >= 2])
        if len(multi_spks) >= self.n_src:
            self.speaker_ids = multi_spks
        else:
            self.speaker_ids = sorted(spk_map.keys())
        if len(self.speaker_ids) < self.n_src:
            raise ValueError(
                f"Need at least {self.n_src} speaker pools in subset, got {len(self.speaker_ids)}"
            )
        self.spk_to_clips = {k: spk_map[k] for k in self.speaker_ids}
        self.length = int(virtual_length) if virtual_length is not None else len(self.subset_mids)

        print(
            f"[ConversationalH5Dataset] len={self.length} (pool={len(self.subset_mids)} clips, "
            f"{len(self.speaker_ids)} speakers) segment={self.segment}s ({self.seg_len} samples) "
            f"clean_prob={self.clean_mix_prob} pause={self.pause_min}..{self.pause_max}s "
            f"deterministic={self.deterministic}"
        )

    def _get_h5file(self):
        if self._h5file is None:
            self._h5file = h5py.File(self.h5_path, "r")
        return self._h5file

    def __len__(self):
        return self.length

    def _sample_speaker_track(
        self,
        f: h5py.File,
        spk_id: str,
        onset_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        track = np.zeros(self.seg_len, dtype=np.float32)
        clips = self.spk_to_clips[spk_id]
        n_clips = len(clips)
        order = rng.permutation(n_clips).tolist()
        ptr = 0
        cursor = int(min(max(0, onset_samples), self.seg_len))
        fade_n = max(16, int(0.010 * self.sample_rate))
        min_turn = max(int(0.4 * self.sample_rate), int(self.turn_min_sec * self.sample_rate))
        max_turn = max(min_turn + 1, int(self.turn_max_sec * self.sample_rate))

        turn_idx = 0
        ref_rms = None
        while cursor < self.seg_len:
            mid, slot_1based = clips[order[ptr % n_clips]]
            ptr += 1
            if ptr % n_clips == 0 and n_clips > 1:
                order = rng.permutation(n_clips).tolist()

            raw = f["mixtures"][mid][f"s{slot_1based}"][:].astype(np.float32)
            seg = _trim_active_speech(raw, self.sample_rate)
            want_len = int(rng.integers(min_turn, max_turn + 1))
            if len(seg) > want_len:
                st = int(rng.integers(0, len(seg) - want_len + 1))
                seg = seg[st : st + want_len]

            seg_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            if ref_rms is None and seg_rms > 1e-4:
                ref_rms = seg_rms
            elif ref_rms is not None and seg_rms > 1e-4:
                seg = seg * (ref_rms / seg_rms)

            if self.turn_gain_db > 0.0 and turn_idx > 0:
                g_db = float(rng.uniform(-self.turn_gain_db, self.turn_gain_db))
                seg = seg * float(10.0 ** (g_db / 20.0))

            rem = self.seg_len - cursor
            write_n = min(len(seg), rem)
            if write_n >= int(0.15 * self.sample_rate):
                chunk = _apply_fade_1d(seg[:write_n], fade_n)
                track[cursor : cursor + write_n] += chunk
            cursor += write_n
            turn_idx += 1
            if cursor >= self.seg_len:
                break
            pause_sec = float(rng.uniform(self.pause_min, self.pause_max))
            cursor += int(round(pause_sec * self.sample_rate))

        return track

    def _sample_wham_noise(self, f: h5py.File, rng: np.random.Generator) -> np.ndarray:
        noise_out = np.zeros(self.seg_len, dtype=np.float32)
        xfade = max(32, int(0.020 * self.sample_rate))
        cursor = 0
        while cursor < self.seg_len:
            mid = self.subset_mids[int(rng.integers(0, len(self.subset_mids)))]
            grp = f["mixtures"][mid]
            n_seg = grp["mix"][:].astype(np.float32)
            for s_i in range(1, self.n_src + 1):
                n_seg = n_seg - grp[f"s{s_i}"][:].astype(np.float32)
            if cursor == 0:
                w = min(len(n_seg), self.seg_len)
                noise_out[:w] = n_seg[:w]
                cursor = w
            else:
                ov = min(xfade, cursor, len(n_seg))
                ramp = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                noise_out[cursor - ov : cursor] = (
                    noise_out[cursor - ov : cursor] * (1.0 - ramp) + n_seg[:ov] * ramp
                )
                rem = self.seg_len - cursor
                tail = n_seg[ov : ov + rem]
                noise_out[cursor : cursor + len(tail)] = tail
                cursor += len(tail)
                if len(tail) == 0:
                    break
        return noise_out

    def __getitem__(self, idx):
        f = self._get_h5file()
        if self.deterministic:
            seed_val = (self.seed * 1000003 + int(idx) * 10007) & 0x7FFFFFFF
        else:
            seed_val = int(torch.randint(0, 2**31 - 1, (1,)).item())
        rng = np.random.default_rng(seed_val)

        chosen_spks = rng.choice(len(self.speaker_ids), size=self.n_src, replace=False)
        spk_names = [self.speaker_ids[int(i)] for i in chosen_spks]

        max_on = min(self.max_onset_sec, max(0.0, self.segment * 0.30))
        onsets = [0, 0, 0]
        if max_on > 0.1 and float(rng.uniform()) < self.stagger_onset_prob:
            perm_on = rng.permutation(self.n_src).tolist()
            onsets[perm_on[0]] = 0
            if self.n_src >= 2:
                onsets[perm_on[1]] = int(round(float(rng.uniform(0.20, 0.55 * max_on)) * self.sample_rate))
            if self.n_src >= 3:
                onsets[perm_on[2]] = int(round(float(rng.uniform(0.45 * max_on, max_on)) * self.sample_rate))
        else:
            jitter = min(0.20, max_on)
            if jitter > 0.0:
                onsets = [int(round(float(rng.uniform(0.0, jitter)) * self.sample_rate)) for _ in range(self.n_src)]

        src_list = [
            self._sample_speaker_track(f, spk_names[i], onsets[i], rng)
            for i in range(self.n_src)
        ]
        sources_np = np.stack(src_list, axis=0)
        clean_sum = sources_np.sum(axis=0)

        if float(rng.uniform()) < self.clean_mix_prob:
            mix_np = clean_sum.copy()
        else:
            noise_np = self._sample_wham_noise(f, rng)
            sig_pow = float(np.mean(clean_sum * clean_sum))
            noi_pow = float(np.mean(noise_np * noise_np))
            if sig_pow > 1e-10 and noi_pow > 1e-10:
                snr_db = float(rng.uniform(self.snr_min_db, self.snr_max_db))
                target_noi_pow = sig_pow / (10.0 ** (snr_db / 10.0))
                noise_np = noise_np * float(np.sqrt(target_noi_pow / noi_pow))
            mix_np = clean_sum + noise_np

        peak = float(max(np.max(np.abs(mix_np)), np.max(np.abs(sources_np)), 1e-8))
        if peak > 0.98:
            scale = 0.95 / peak
            mix_np = mix_np * scale
            sources_np = sources_np * scale

        mixture = torch.from_numpy(mix_np.astype(np.float32))
        sources = torch.from_numpy(sources_np.astype(np.float32))
        if self.normalize_audio:
            m_std = mixture.std(-1, keepdim=True)
            mixture = normalize_tensor_wav(mixture, eps=self.EPS, std=m_std)
            sources = normalize_tensor_wav(sources, eps=self.EPS, std=m_std)

        conv_id = f"conv_{idx:05d}_{'_'.join(spk_names)}"
        return mixture, sources, conv_id

    def close(self) -> None:
        if getattr(self, "_h5file", None) is not None:
            try:
                self._h5file.close()
            except Exception:
                pass
            self._h5file = None

    def __del__(self):
        self.close()


class H5Dataset(Dataset):
    """
    PyTorch Dataset reading directly from HDF5.

    Features:
    - Lazy loading: only reads data when __getitem__ is called
    - Per-worker file handle (thread-safe for DataLoader)
    - Random crop segment for training
    - Compatible with SPMamba's (mixture, sources, name) tuple format

    Parameters:
        h5_path (str): Path to .h5 file
        segment (float): Segment length in seconds. None = full length (test)
        sample_rate (int): Sample rate (read from file attrs if not set)
        n_src (int): Number of speakers (read from file attrs if not set)
        normalize_audio (bool): Zero-mean unit-variance normalization
        subset_indices (list): Only use these indices (for train/val/test split)
    """

    def __init__(
        self,
        h5_path: str,
        segment: float = 4.0,
        sample_rate: int = None,
        n_src: int = None,
        normalize_audio: bool = False,
        subset_indices: list = None,
        random_crop: bool = True,
    ):
        super().__init__()
        self.h5_path = h5_path
        self.normalize_audio = normalize_audio
        self.EPS = 1e-8
        self._h5file = None
        self.random_crop = random_crop

        # Open once to read metadata, then close
        with h5py.File(h5_path, 'r') as f:
            actual_sr, actual_src = int(f.attrs['sample_rate']), int(f.attrs['n_src'])
            if sample_rate is not None and sample_rate != actual_sr:
                raise ValueError(f'H5 sample_rate={actual_sr}, requested {sample_rate}; resample explicitly')
            if n_src is not None and n_src != actual_src:
                raise ValueError(f'H5 n_src={actual_src}, requested {n_src}')
            self.sample_rate = actual_sr
            self.n_src = actual_src
            self.target_length = int(f.attrs.get('target_length', 64000))

            # Read mixture_ids for fast indexing
            if 'mixture_ids' in f:
                self.mixture_ids = list(f['mixture_ids'][:])
                if isinstance(self.mixture_ids[0], bytes):
                    self.mixture_ids = [mid.decode('utf-8') for mid in self.mixture_ids]
            else:
                self.mixture_ids = list(f['mixtures'].keys())

        # Segment length
        if segment is None:
            self.seg_len = None
        else:
            self.seg_len = int(segment * self.sample_rate)

        self.test = self.seg_len is None

        # Subset filtering
        if subset_indices is not None:
            self.mixture_ids = [self.mixture_ids[i] for i in subset_indices]

        self.length = len(self.mixture_ids)

        # File handle (lazy-open per worker)
        self._h5file = None

        print(f"[H5Dataset] Loaded {self.length} samples from {h5_path}")
        print(f"  Sample rate: {self.sample_rate} Hz, Speakers: {self.n_src}")
        if segment:
            print(f"  Segment: {segment}s ({self.seg_len} samples)")
        else:
            print("  Segment: full length (test mode)")

    def _get_h5file(self):
        """Lazy-open. Each DataLoader worker needs its own handle."""
        if self._h5file is None:
            self._h5file = h5py.File(self.h5_path, 'r')
        return self._h5file

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        f = self._get_h5file()
        mid = self.mixture_ids[idx]
        grp = f['mixtures'][mid]

        # Read full-length arrays
        mix_data = grp['mix']
        total_len = len(mix_data)

        # Random crop for training, full length for testing
        if self.test or self.seg_len is None or total_len <= self.seg_len:
            rand_start = 0
            stop = total_len
        else:
            rand_start = np.random.randint(0, total_len - self.seg_len + 1) if self.random_crop else 0
            stop = rand_start + self.seg_len

        # Read data slice (HDF5 supports efficient slicing)
        mixture = torch.from_numpy(mix_data[rand_start:stop].astype(np.float32))

        source_arrays = []
        for i in range(1, self.n_src + 1):
            if grp[f's{i}'].ndim != 1 or len(grp[f's{i}']) != total_len:
                raise ValueError(f'{mid}: source s{i} length/shape differs from mixture')
            s = grp[f's{i}'][rand_start:stop].astype(np.float32)
            source_arrays.append(s)
        sources = torch.from_numpy(np.stack(source_arrays))
        if mixture.ndim != 1 or not torch.isfinite(mixture).all() or not torch.isfinite(sources).all():
            raise ValueError(f'{mid}: audio must be finite mono samples')

        if not self.test and self.seg_len is not None and mixture.shape[-1] < self.seg_len:
            pad_n = self.seg_len - mixture.shape[-1]
            mixture = torch.nn.functional.pad(mixture, (0, pad_n))
            sources = torch.nn.functional.pad(sources, (0, pad_n))

        if self.normalize_audio:
            m_std = mixture.std(-1, keepdim=True)
            mixture = normalize_tensor_wav(mixture, eps=self.EPS, std=m_std)
            sources = normalize_tensor_wav(sources, eps=self.EPS, std=m_std)

        return mixture, sources, mid

    def close(self) -> None:
        if getattr(self, '_h5file', None) is not None:
            try:
                self._h5file.close()
            except Exception:
                pass
            self._h5file = None

    def __del__(self):
        self.close()


class H5DataModule:
    """
    DataModule for SPMamba, reading from a single HDF5 file.
    Drop-in replacement for ThreeSpeakerDataModule.

    Auto-splits train/val/test from 1 file using deterministic seed.

    Config example (spmamba-h5-5080.yml):
        datamodule:
          data_name: H5DataModule
          data_config:
            h5_path: mixdata/storage/data_30h.h5
            n_src: 3
            sample_rate: 16000
            segment: 3.0
            batch_size: 6
            num_workers: 4
            pin_memory: true
    """

    def __init__(
        self,
        h5_path: str,
        val_ratio: float = 0.1,
        test_ratio: float = 0.05,
        segment: float = 3.0,
        normalize_audio: bool = False,
        batch_size: int = 4,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = False,
        seed: int = 42,
        sample_rate: int = 16000,
        n_src: int = 3,
        # Unused params for config compat
        **kwargs,
    ):
        self.h5_path = h5_path
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.segment = segment
        self.normalize_audio = normalize_audio
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers and (num_workers > 0)

        self.seed = seed
        self.sample_rate = sample_rate
        self.n_src = n_src
        self.conversational_cfg = dict(kwargs.get("conversational_mix") or {})

        self.data_train = None
        self.data_val = None
        self.data_test = None

    def setup(self):
        """Split dataset into train/val/test.

        If the H5 carries a predefined ``/split`` dataset (e.g. a
        source-disjoint split written by build_hls_h5.py), it is honoured
        as-is. Otherwise fall back to a deterministic random split by index.
        """
        with h5py.File(self.h5_path, 'r') as f:
            total = int(f.attrs['n_samples'])
            has_split = 'split' in f
            if has_split:
                labels = list(f['split'][:])
                if labels and isinstance(labels[0], bytes):
                    labels = [s.decode('utf-8') for s in labels]

        if has_split:
            # Predefined split (no random reshuffle -> no source leakage)
            train_idx = [i for i, s in enumerate(labels) if s == 'train']
            val_idx = [i for i, s in enumerate(labels) if s == 'val']
            test_idx = [i for i, s in enumerate(labels) if s == 'test']
            n_train, n_val, n_test = len(train_idx), len(val_idx), len(test_idx)
            print(f"[H5DataModule] Predefined split from file: "
                  f"train={n_train}, val={n_val}, test={n_test}")
        else:
            # Deterministic random split by index
            rng = np.random.RandomState(self.seed)
            indices = rng.permutation(total)

            n_test = int(total * self.test_ratio)
            n_val = int(total * self.val_ratio)
            n_train = total - n_val - n_test

            train_idx = sorted(indices[:n_train].tolist())
            val_idx = sorted(indices[n_train:n_train + n_val].tolist())
            test_idx = sorted(indices[n_train + n_val:].tolist())

            print(f"[H5DataModule] Random split: train={n_train}, val={n_val}, test={n_test}")

        conv_enabled = bool(self.conversational_cfg.get("enabled", False))
        if conv_enabled:
            conv_common = {
                "h5_path": self.h5_path,
                "sample_rate": self.sample_rate,
                "n_src": self.n_src,
                "normalize_audio": self.normalize_audio,
                "pause_range_sec": tuple(self.conversational_cfg.get("pause_range_sec", [0.5, 2.8])),
                "stagger_onset_prob": float(self.conversational_cfg.get("stagger_onset_prob", 0.75)),
                "max_onset_sec": float(self.conversational_cfg.get("max_onset_sec", 2.5)),
                "turn_len_range_sec": tuple(self.conversational_cfg.get("turn_len_range_sec", [1.4, 3.6])),
                "turn_gain_db": float(self.conversational_cfg.get("turn_gain_db", 4.5)),
                "clean_mix_prob": float(self.conversational_cfg.get("clean_mix_prob", 0.5)),
                "snr_range_db": tuple(self.conversational_cfg.get("snr_range_db", [5.0, 20.0])),
            }
            train_seg = float(self.conversational_cfg.get("train_segment", self.segment or 12.0))
            train_vlen = self.conversational_cfg.get("train_virtual_length", None)
            self.data_train = ConversationalH5Dataset(
                subset_indices=train_idx,
                segment=train_seg,
                virtual_length=int(train_vlen) if train_vlen is not None else None,
                deterministic=False,
                seed=self.seed,
                **conv_common,
            )
            if bool(self.conversational_cfg.get("val_enabled", True)):
                val_seg = float(self.conversational_cfg.get("val_segment", train_seg))
                val_vlen = self.conversational_cfg.get("val_virtual_length", 600)
                self.data_val = ConversationalH5Dataset(
                    subset_indices=val_idx,
                    segment=val_seg,
                    virtual_length=int(val_vlen) if val_vlen is not None else len(val_idx),
                    deterministic=True,
                    seed=self.seed + 101,
                    **conv_common,
                )
            else:
                self.data_val = H5Dataset(
                    h5_path=self.h5_path,
                    segment=self.segment,
                    sample_rate=self.sample_rate,
                    n_src=self.n_src,
                    normalize_audio=self.normalize_audio,
                    subset_indices=val_idx,
                    random_crop=False,
                )
        else:
            self.data_train = H5Dataset(
                h5_path=self.h5_path,
                segment=self.segment,
                sample_rate=self.sample_rate,
                n_src=self.n_src,
                normalize_audio=self.normalize_audio,
                subset_indices=train_idx,
            )
            self.data_val = H5Dataset(
                h5_path=self.h5_path,
                segment=self.segment,
                sample_rate=self.sample_rate,
                n_src=self.n_src,
                normalize_audio=self.normalize_audio,
                subset_indices=val_idx,
                random_crop=False,
            )
        self.data_test = H5Dataset(
            h5_path=self.h5_path,
            segment=None,  # Full-length for testing
            sample_rate=self.sample_rate,
            n_src=self.n_src,
            normalize_audio=self.normalize_audio,
            subset_indices=test_idx,
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        val_bs = self.batch_size if self.segment is not None else 1
        return DataLoader(
            dataset=self.data_val,
            batch_size=val_bs,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.data_test,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            drop_last=False,
        )

    @property
    def make_loader(self):
        return self.train_dataloader(), self.val_dataloader(), self.test_dataloader()

    @property
    def make_sets(self):
        return self.data_train, self.data_val, self.data_test
