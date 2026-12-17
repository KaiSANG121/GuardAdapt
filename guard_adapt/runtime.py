"""Configure the experiment's private runtime before importing policy or simulator libraries."""
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/guard_adapt_gate0"
RUNTIME = OUTPUT / "runtime"


def configure_runtime():
    directories = {
        "TMPDIR": "tmp", "XDG_CACHE_HOME": "xdg", "TORCH_HOME": "torch",
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "JAX_COMPILATION_CACHE_DIR": "jax",
        "TORCHINDUCTOR_CACHE_DIR": "torchinductor", "TRITON_CACHE_DIR": "triton",
        "OPENPI_DATA_HOME": "openpi", "NUMBA_CACHE_DIR": "numba",
        "CUDA_CACHE_PATH": "cuda", "MPLCONFIGDIR": "matplotlib",
        "MESA_SHADER_CACHE_DIR": "mesa", "__GL_SHADER_DISK_CACHE_PATH": "gl",
    }
    for key, relative in directories.items():
        path = RUNTIME / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    tempfile.tempdir = None
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      PYTHONDONTWRITEBYTECODE="1", PYTEST_ADDOPTS="-p no:cacheprovider")
    relative = Path("big_vision/paligemma_tokenizer.model")
    target = RUNTIME / "openpi" / relative
    source = ROOT / "outputs/libero_m0_m1_probe/runtime/openpi" / relative
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as staged:
            temp_path = Path(staged.name)
            try:
                with source.open("rb") as cached_tokenizer:
                    shutil.copyfileobj(cached_tokenizer, staged)
                staged.flush()
                os.replace(temp_path, target)
            finally:
                temp_path.unlink(missing_ok=True)
    return RUNTIME
