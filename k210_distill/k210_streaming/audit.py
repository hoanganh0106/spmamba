"""Dataset checks; shape/rate checks do not prove acoustic synchronization."""
import numpy as np


def audit_h5(path, expected_rate=16000, limit=0):
    import h5py
    records, errors = [], []
    with h5py.File(path, 'r') as f:
        rate = int(f.attrs['sample_rate'])
        if rate != expected_rate:
            errors.append(f'Rate {rate} != expected {expected_rate}')
        if int(f.attrs['n_src']) != 3:
            errors.append('Expected three clean source datasets')
        ids = list(f['mixture_ids'][:]) if 'mixture_ids' in f else list(f['mixtures'])
        if int(f.attrs['n_samples']) != len(ids):
            errors.append('n_samples disagrees with mixture count')
        if 'split' in f and len(f['split']) != len(ids):
            errors.append('split length disagrees with mixture count')
        for mid in ids[:limit or None]:
            mid = mid.decode() if isinstance(mid, bytes) else mid
            try:
                g = f[f'mixtures/{mid}']
                arrays = [np.asarray(g[name][:], dtype=np.float64) for name in ('mix', 's1', 's2', 's3')]
                if not arrays[0].size or any(x.ndim != 1 or x.shape != arrays[0].shape for x in arrays):
                    raise ValueError('nonempty mono arrays of equal length required')
                if not all(np.isfinite(x).all() for x in arrays):
                    raise ValueError('nonfinite audio')
                mix, *sources = arrays
                residual = mix - np.stack(sources).sum(0)
                mix_rms = float(np.sqrt(np.mean(mix * mix)))
                records.append({'id': mid, 'samples': len(mix), 'duration_s': len(mix) / rate,
                                'mix_rms': mix_rms, 'peak': float(np.abs(mix).max()),
                                'residual_to_mix_rms': float(np.sqrt(np.mean(residual * residual))) / max(mix_rms, 1e-12)})
            except (KeyError, ValueError) as exc:
                errors.append(f'{mid}: {exc}')
    return {'path': str(path), 'sample_rate': rate, 'checked_records': len(records),
            'total_records': len(ids), 'errors': errors, 'records': records,
            'synchronization_proven': False,
            'note': 'Residual may be noise, gain mismatch or misalignment. Verify creation metadata and listening; no automatic alignment claim.'}
