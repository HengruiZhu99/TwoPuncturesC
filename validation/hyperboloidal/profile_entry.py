"""Profile an unchanged bounded CLI; keep raw stats and inclusive/exclusive times.

This wrapper changes no numerical settings. Run one workload at a time.
Inclusive timings overlap and must never be added across parent/child rows.
"""
import argparse
import cProfile
import hashlib
import json
import os
from pathlib import Path
import platform
import pstats
import resource
import runpy
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        parser.error('supply a Python CLI script and its arguments')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    script = Path(command[0]).resolve()
    record = dict(pid=os.getpid(), command=[str(script), *command[1:]],
                  cwd=os.getcwd(), python=sys.executable, version=sys.version,
                  platform=platform.platform(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                  environment={k: os.environ.get(k) for k in
                      ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')})
    (output/'launch.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(dict(profile_pid=os.getpid(), output=str(output))), flush=True)
    profiler = cProfile.Profile()
    wall, cpu = time.perf_counter(), time.process_time()
    code = 0
    sys.argv = record['command']
    sys.path.insert(0, str(script.parent))
    try:
        profiler.enable()
        runpy.run_path(str(script), run_name='__main__')
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else (0 if error.code is None else 1)
        if code:
            raise
    except BaseException:
        code = 1
        raise
    finally:
        profiler.disable()
        record.update(exit_code=code, wall_seconds=time.perf_counter()-wall,
                      cpu_seconds=time.process_time()-cpu,
                      peak_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      rss_units='bytes' if sys.platform=='darwin' else 'KiB')
        profiler.dump_stats(str(output/'profile.pstats'))
        stats = pstats.Stats(profiler)
        rows = []
        for (filename, line, function), (primitive, calls, own, cumulative, callers) in stats.stats.items():
            rows.append(dict(file=filename, line=line, function=function,
                             primitive_calls=primitive, calls=calls,
                             exclusive_seconds=own, inclusive_seconds=cumulative,
                             callers=[dict(file=f[0], line=f[1], function=f[2], stats=v)
                                      for f, v in callers.items()]))
        rows.sort(key=lambda r:r['exclusive_seconds'], reverse=True)
        record.update(profile_total_seconds=stats.total_tt,
                      limitation='ctypes/native work appears in its enclosing Python frame; '
                      'inclusive rows overlap; wall times include profiler overhead')
        (output/'summary.json').write_text(json.dumps(record, indent=2)+'\n')
        (output/'functions.json').write_text(json.dumps(rows, indent=2)+'\n')
        for sort in ('tottime', 'cumtime'):
            with (output/(sort+'.txt')).open('w') as stream:
                pstats.Stats(profiler, stream=stream).sort_stats(sort).print_stats(70)


if __name__ == '__main__':
    main()
