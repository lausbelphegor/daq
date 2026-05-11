"""
Reader for KEMA DAQ binary logs.

Record layout (32 B per sample):
   0-3    timestamp        uint32 LE  (free-running tick counter)
   4-9    IMU1 accel XYZ   int16  BE
  10-11   IMU1 temp        int16  BE
  12-17   IMU1 gyro  XYZ   int16  BE
  18-23   IMU2 accel XYZ   int16  BE
  24-25   IMU2 temp        int16  BE
  26-31   IMU2 gyro  XYZ   int16  BE
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

# ---- Record format -----------------------------------------------------------
RECORD = np.dtype([
    ('ts', '<u4'),
    ('a1', '>i2', 3), ('t1', '>i2'), ('g1', '>i2', 3),
    ('a2', '>i2', 3), ('t2', '>i2'), ('g2', '>i2', 3),
])
assert RECORD.itemsize == 32

# ---- Scaling constants (ICM-20948 / MPU-6xxx defaults) -----------------------
ACCEL_LSB_PER_G  = 16384.0        # ±2 g full scale
GYRO_LSB_PER_DPS = 131.0          # ±250 °/s full scale
TEMP_LSB_PER_C   = 333.87
TEMP_OFFSET_C    = 21.0
TICK_HZ          = 170e6          # timestamp counter rate

# ---- Output column schema (flat, one row per sample) -------------------------
COLUMNS = [
    't_s',
    'a1_x', 'a1_y', 'a1_z', 'g1_x', 'g1_y', 'g1_z', 'T1_C',
    'a2_x', 'a2_y', 'a2_z', 'g2_x', 'g2_y', 'g2_z', 'T2_C',
]


def load_log(path, verbose=True):
    path = Path(path)
    size = path.stat().st_size
    leftover = size % RECORD.itemsize
    if leftover and verbose:
        print(f"warning: {leftover} trailing bytes ignored "
              f"(file size {size} not a multiple of {RECORD.itemsize})")

    raw = np.fromfile(path, dtype=RECORD)
    if raw.size == 0:
        raise ValueError(f"{path} contains no complete records")

    # Trim trailing all-zero padding. Find last record with any non-zero field.
    nz = ((raw['ts'] != 0) |
          raw['a1'].any(axis=1) | raw['g1'].any(axis=1) | (raw['t1'] != 0) |
          raw['a2'].any(axis=1) | raw['g2'].any(axis=1) | (raw['t2'] != 0))
    last = np.flatnonzero(nz)
    if last.size == 0:
        raise ValueError(f"{path} contains no non-zero records")
    raw = raw[: last[-1] + 1]

    # ---- Timestamp decoding --------------------------------------------------
    # A 32-bit counter at 170 MHz wraps every ~25.27 s. Only treat a backward
    # jump of nearly that magnitude as a real wrap; everything else is a write
    # glitch (DMA tear, missed flush) and gets clamped to median dt.
    ts = raw['ts'].astype(np.int64)
    dt = np.diff(ts)

    WRAP_GUARD = -(1 << 31)
    wraps = dt < WRAP_GUARD
    dt[wraps] += 1 << 32

    med = int(np.median(dt[dt > 0])) if np.any(dt > 0) else 0
    glitch_max = 10 * med if med > 0 else (1 << 31)
    bad_mask = (dt < 0) | (dt > glitch_max)
    dt[bad_mask] = med

    t_sec = np.concatenate(([0], np.cumsum(dt))) / TICK_HZ

    return {
        't':  t_sec,
        'a1': raw['a1'].astype(np.float32) / ACCEL_LSB_PER_G,
        'g1': raw['g1'].astype(np.float32) / GYRO_LSB_PER_DPS,
        'T1': raw['t1'].astype(np.float32) / TEMP_LSB_PER_C + TEMP_OFFSET_C,
        'a2': raw['a2'].astype(np.float32) / ACCEL_LSB_PER_G,
        'g2': raw['g2'].astype(np.float32) / GYRO_LSB_PER_DPS,
        'T2': raw['t2'].astype(np.float32) / TEMP_LSB_PER_C + TEMP_OFFSET_C,
        'raw': raw,
        'n_wraps':    int(wraps.sum()),
        'n_glitches': int(bad_mask.sum()),
        'glitch_idx': np.flatnonzero(bad_mask) + 1,
        'median_dt_ticks': med,
    }


def to_columns(d):
    """Flatten the IMU dict into a {name: 1D array} table."""
    return {
        't_s':  d['t'].astype(np.float64),
        'a1_x': d['a1'][:, 0], 'a1_y': d['a1'][:, 1], 'a1_z': d['a1'][:, 2],
        'g1_x': d['g1'][:, 0], 'g1_y': d['g1'][:, 1], 'g1_z': d['g1'][:, 2],
        'T1_C': d['T1'],
        'a2_x': d['a2'][:, 0], 'a2_y': d['a2'][:, 1], 'a2_z': d['a2'][:, 2],
        'g2_x': d['g2'][:, 0], 'g2_y': d['g2'][:, 1], 'g2_z': d['g2'][:, 2],
        'T2_C': d['T2'],
    }


# ---- Exporters ---------------------------------------------------------------
def save_parquet(d, path):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise RuntimeError(
            "parquet output requires pyarrow — install with: pip install pyarrow\n"
            "or pick a different format with --format {csv,npz}"
        )
    cols = to_columns(d)
    table = pa.table({k: pa.array(v) for k, v in cols.items()})
    meta = {
        b'source_tick_hz':       str(TICK_HZ).encode(),
        b'accel_units':          b'g',
        b'gyro_units':           b'deg_per_sec',
        b'temp_units':           b'celsius',
        b'n_samples':            str(len(d['t'])).encode(),
        b'duration_s':           f"{d['t'][-1]:.6f}".encode(),
        b'n_timestamp_glitches': str(d['n_glitches']).encode(),
        b'n_counter_wraps':      str(d['n_wraps']).encode(),
    }
    table = table.replace_schema_metadata(meta)
    pq.write_table(table, path, compression='zstd')


def save_csv(d, path):
    cols = to_columns(d)
    arr = np.column_stack([cols[c] for c in COLUMNS])
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        # Avoid scientific notation; 6 decimals is plenty for IMU data.
        for row in arr:
            w.writerow([f"{v:.6f}" for v in row])


def save_npz(d, path):
    np.savez_compressed(
        path,
        t=d['t'],
        a1=d['a1'], g1=d['g1'], T1=d['T1'],
        a2=d['a2'], g2=d['g2'], T2=d['T2'],
    )


EXPORTERS = {
    'parquet': ('.parquet', save_parquet),
    'csv':     ('.csv',     save_csv),
    'npz':     ('.npz',     save_npz),
}


# ---- Reporting ---------------------------------------------------------------
def summarize(d):
    n, dur = len(d['t']), float(d['t'][-1])
    rate = (n - 1) / dur if dur > 0 else float('nan')
    med_us = d['median_dt_ticks'] / TICK_HZ * 1e6

    print(f"{n} samples, duration {dur:.3f} s, "
          f"mean rate {rate:.1f} Hz, median dt {med_us:.1f} µs")

    if d['n_wraps']:
        print(f"  {d['n_wraps']} counter wrap(s) corrected")
    if d['n_glitches']:
        print(f"  {d['n_glitches']} timestamp glitch(es) clamped "
              f"to median dt ({d['median_dt_ticks']} ticks)")

    if med_us > 0:
        implied_hz = 1e6 / med_us
        if not (0.5e3 < implied_hz < 2e3):
            print(f"  note: median sample period implies {implied_hz:.0f} Hz "
                  f"— verify TICK_HZ ({TICK_HZ:.0f}) matches firmware")


def show_glitches(d):
    for i in d['glitch_idx']:
        print(f"    glitch at sample {int(i):6d}  t = {d['t'][i]:8.3f} s")


# ---- CLI ---------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="KEMA DAQ binary log reader / exporter")
    p.add_argument('paths', nargs='*',
                   default=[r'D:\.temp\KEMA\daq\data\LOG_0000.BIN'],
                   help="one or more .BIN files (globs OK)")
    p.add_argument('--format', choices=list(EXPORTERS),
                   help="export each input to this format (next to the .BIN)")
    p.add_argument('--out-dir', type=Path,
                   help="write exports to this directory instead of alongside input")
    p.add_argument('--show-glitches', action='store_true',
                   help="print sample index and time of each clamped glitch")
    args = p.parse_args()

    # PowerShell does not expand globs — do it ourselves.
    files = []
    for pattern in args.paths:
        matches = sorted(glob.glob(pattern))
        files.extend(matches if matches else [pattern])

    if not files:
        print("no input files", file=sys.stderr)
        sys.exit(2)

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    rc = 0
    for f in files:
        print(f"\n=== {f} ===")
        try:
            d = load_log(f)
        except (FileNotFoundError, ValueError, OSError) as e:
            print(f"  skipped: {e}")
            rc = 1
            continue

        summarize(d)
        if args.show_glitches and d['n_glitches']:
            show_glitches(d)

        if args.format:
            ext, fn = EXPORTERS[args.format]
            src = Path(f)
            out = (args.out_dir / src.stem if args.out_dir
                   else src.with_suffix('')).with_suffix(ext)
            try:
                fn(d, out)
                print(f"  saved → {out}")
            except RuntimeError as e:
                print(f"  export failed: {e}")
                rc = 1

    sys.exit(rc)


if __name__ == '__main__':
    main()