"""Versioned C++/OpenMP kernels; HYPERBOLOIDAL_BACKEND=numpy retains the oracle.

No fast-math or precision changes. Native reductions are local to each point.
Frozen diagnostic processes must bind their recorded library before use.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np

_library = None
_receipt = None


def enabled():
    backend = os.environ.get('HYPERBOLOIDAL_BACKEND', 'cpp')
    if backend not in ('cpp', 'numpy'):
        raise ValueError('HYPERBOLOIDAL_BACKEND must be cpp or numpy')
    return backend == 'cpp'


def compiler_options(compiler=None):
    compiler = compiler or os.environ.get('CXX', 'c++')
    compiler = shutil.which(compiler)
    if compiler is None:
        raise RuntimeError('C++ compiler required; set CXX or HYPERBOLOIDAL_BACKEND=numpy')
    flags = ['-std=c++17', '-O3', '-ffp-contract=off', '-shared', '-fPIC']
    if os.environ.get('HYPERBOLOIDAL_OPENMP', '1') == '0':
        return compiler, flags
    if platform.system() == 'Darwin':
        prefix = Path(os.environ.get('HYPERBOLOIDAL_LIBOMP', '/opt/homebrew/opt/libomp'))
        if not (prefix/'lib/libomp.dylib').is_file():
            raise RuntimeError('libomp required: set HYPERBOLOIDAL_LIBOMP, or HYPERBOLOIDAL_OPENMP=0 for serial C++')
        flags += ['-Xpreprocessor', '-fopenmp', '-I'+str(prefix/'include'),
                  '-L'+str(prefix/'lib'), '-Wl,-rpath,'+str(prefix/'lib'), '-lomp']
    else:
        flags += ['-fopenmp']
    return compiler, flags


def bind(receipt):
    """Select exact archived bytes, never rebuild frozen geometry implicitly."""
    global _library, _receipt
    if receipt is None or receipt.get('backend') == 'numpy':
        os.environ['HYPERBOLOIDAL_BACKEND'] = 'numpy'
        _library, _receipt = None, receipt
        return
    path = Path(receipt['library'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt['library_sha256']:
        raise ValueError('frozen CPU kernel library hash mismatch')
    os.environ['HYPERBOLOIDAL_BACKEND'] = 'cpp'
    _library, _receipt = _load(path), receipt


def _load(path):
    lib = ctypes.CDLL(str(path))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    lib.hyperboloidal_cpu_abi.restype = ctypes.c_int
    if lib.hyperboloidal_cpu_abi() != 1:
        raise ValueError('unsupported CPU kernel ABI')
    lib.hyperboloidal_assemble.argtypes = [ctypes.c_size_t]+[ctypes.c_int]*4+[ptr]*16
    lib.hyperboloidal_longitudinal.argtypes = [ctypes.c_size_t]+[ptr]*9
    lib.hyperboloidal_tensor_product.argtypes = [ctypes.c_size_t]+[ptr]*4
    for name in ('assemble', 'longitudinal', 'tensor_product'):
        getattr(lib, 'hyperboloidal_'+name).restype = None
    return lib


def library():
    global _library, _receipt
    if _library is not None:
        return _library
    root = Path(__file__).resolve().parents[1]
    files = ['src/hyperboloidal_cpu.cpp', 'src/hyperboloidal_cpu_threads.hpp']
    hashes = {f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
    compiler, flags = compiler_options()
    version = subprocess.check_output([compiler, '--version'], text=True)
    identity = hashlib.sha256(json.dumps([hashes, compiler, flags, version], sort_keys=True).encode()).hexdigest()[:16]
    directory = root/'build-hyperboloidal/cpu-kernels'; directory.mkdir(parents=True, exist_ok=True)
    path = directory/f'libhyperboloidal-cpu-{identity}.so'
    command = [compiler, *flags, str(root/files[0]), '-o', str(path)]
    if not path.exists():
        temporary = path.with_suffix(f'.{os.getpid()}.tmp.so')
        subprocess.run(command[:-1]+[str(temporary)], check=True, capture_output=True, text=True)
        temporary.replace(path)
    _receipt = dict(backend='cpp', library=str(path), sources=hashes,
        library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), command=command,
        compiler_version=version, openmp=('-fopenmp' in flags))
    (directory/f'{identity}.json').write_text(json.dumps(_receipt, indent=2)+'\n')
    _library = _load(path)
    return _library


def provenance():
    if not enabled():
        return dict(backend='numpy')
    lib = library()
    return dict(_receipt, threads=lib.hyperboloidal_cpu_thread_count())


def assemble(partials, coordinate, basis, trailing, repeat=1, order=2):
    if order not in (1, 2) or repeat < 1:
        raise ValueError('positive repeat and derivative order 1 or 2 required')
    arrays = [np.ascontiguousarray(a, dtype=float) for a in (*partials, *coordinate[2:], *basis)]
    n, nm = basis[0].shape
    nc = int(np.prod(trailing)) if trailing else 1
    expected = [(n//repeat)*nm*nc]*6+[n*3]*2+[n*9]*2+[n*nm,n*nm*3,n*nm*9]
    if n % repeat or len(arrays) != len(expected) or any(a.size != s for a,s in zip(arrays, expected)):
        raise ValueError('invalid Cartesian assembly input shapes')
    value, grad = np.empty((n, nc)), np.empty((n, nc, 3))
    hess = np.empty((n, nc, 3, 3)) if order == 2 else np.empty(0)
    library().hyperboloidal_assemble(n, nm, nc, repeat, order, *arrays, value, grad, hess)
    result = dict(values=value.reshape((n,)+trailing), gradient=grad.reshape((n,)+trailing+(3,)))
    if order == 2:
        result['hessian'] = hess.reshape((n,)+trailing+(3, 3))
    return result


def longitudinal(geometry, W, first, second):
    inputs = (geometry.inverse, geometry.dinverse, geometry.Gamma, geometry.dGamma, W, first, second)
    ranks = (2,3,3,4,1,2,3)
    for a,rank in zip(inputs,ranks):
        if np.shape(a)[-rank:] != (3,)*rank:
            raise ValueError('invalid longitudinal tensor shape')
    shape = np.broadcast_shapes(*(np.shape(a)[:-rank] for a,rank in zip(inputs,ranks)))
    arrays = [np.ascontiguousarray(np.broadcast_to(a,shape+(3,)*rank), dtype=float)
              for a,rank in zip(inputs,ranks)]
    L, div = np.empty(shape+(3, 3)), np.empty(shape+(3,))
    library().hyperboloidal_longitudinal(div.size//3, *arrays, L, div)
    return L, div


def tensor_product(h, A, B):
    if any(np.shape(a)[-2:] != (3,3) for a in (h,A,B)):
        raise ValueError('rank-two Cartesian tensors required')
    shape = np.broadcast_shapes(h.shape[:-2], A.shape[:-2], B.shape[:-2])
    arrays = [np.ascontiguousarray(np.broadcast_to(a, shape+(3, 3)), dtype=float) for a in (h,A,B)]
    out = np.empty(shape)
    library().hyperboloidal_tensor_product(out.size, *arrays, out)
    return out
