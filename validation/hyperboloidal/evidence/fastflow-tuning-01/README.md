Bounded FastFlow tuning and concurrent-search evidence.

See source/docs/HYPERBOLOIDAL_FASTFLOW_TUNING.md. Each retained file is SHA-256 bound in manifest.json. The raw tree preserves reports, exact accepted trials, losslessly compressed iteration histories, worker provenance/source snapshots, and failed initialization receipts.

Replot from the repository root with:

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=python python validation/hyperboloidal/analyze_fastflow_tuning.py --root validation/hyperboloidal/evidence/fastflow-tuning-01/raw/fastflow-tuning-01 --output build-hyperboloidal/fastflow-replot
```

The numerical archive/native geometry libraries remain dependencies of the previous cpu-optimization-01 evidence; they are not duplicated here.
