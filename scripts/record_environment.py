"""Record the hardware and software the experiments ran on (the report's experimental-setup section).

    python -m scripts.record_environment            # writes results/final/environment.json

scripts/run_all.py calls this automatically, so the file always describes the machine that did the timing.
"""
import argparse
import datetime
import importlib.metadata as md
import json
import os
import platform
from pathlib import Path

PACKAGES = ('numpy', 'scipy', 'pandas', 'matplotlib', 'psutil', 'datasketch', 'pytest')
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def collect():
    info = {'recorded_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            'os': platform.platform(), 'machine': platform.machine(), 'processor': platform.processor(),
            'python': platform.python_version(), 'logical_cpus': os.cpu_count(),
            'thread_env_in_this_process': {v: os.environ.get(v) for v in THREAD_VARS},
            'note': 'scripts/run_all.py starts every timed run with the thread variables set to 1'}
    try:
        import psutil
        info['ram_gb'] = round(psutil.virtual_memory().total / 2**30, 1)
        info['physical_cpus'] = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    info['packages'] = {}
    for name in PACKAGES:
        try:
            info['packages'][name] = md.version(name)
        except md.PackageNotFoundError:
            info['packages'][name] = None
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='results/final/environment.json')
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(collect(), indent=2) + '\n')
    print(json.dumps(collect(), indent=2))


if __name__ == '__main__':
    main()
