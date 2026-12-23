"""Refuse GPU work unless NVIDIA process accounting confirms capacity."""

from subprocess import run
from xml.etree.ElementTree import ParseError

# isort: split
from xml.etree.ElementTree import fromstring


def gpu_guard() -> str:
    """Return GPU 0's UUID when no single client is using over 1 GB."""
    query = run(
        ["nvidia-smi", "-i", "0", "-q", "-x"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if query.returncode:
        message = query.stderr.strip() or query.stdout.strip()
        raise ValueError(f"nvidia-smi exited {query.returncode}: {message}")
    try:
        gpus = fromstring(query.stdout).findall("gpu")
    except ParseError as error:
        raise ValueError(f"Cannot read GPU process accounting: {error}") from error
    if len(gpus) != 1:
        raise ValueError("Expected one queried GPU")
    gpu = gpus[0]
    uuid = gpu.findtext("uuid")
    processes = gpu.find("processes")
    if not uuid or not uuid.startswith("GPU-") or processes is None:
        raise ValueError("GPU UUID or process accounting is unavailable")
    if processes.text and processes.text.strip() and not len(processes):
        raise ValueError("GPU process accounting is unavailable")
    for process in processes.findall("process_info"):
        usage = (process.findtext("used_memory") or "").split()
        pid = process.findtext("pid")
        if len(usage) != 2 or not usage[0].isdigit() or usage[1] != "MiB":
            raise ValueError(f"Cannot verify memory use of GPU process {pid}")
        if int(usage[0]) * 1024**2 > 1_000_000_000:
            raise ValueError(f"GPU busy: process {pid} uses {usage[0]} MiB")
    return uuid


if __name__ == "__main__":
    from subprocess import CalledProcessError, SubprocessError

    try:
        print(gpu_guard())
    except CalledProcessError as error:
        raise SystemExit(error.stderr or str(error)) from error
    except (OSError, SubprocessError, ValueError) as error:
        raise SystemExit(str(error)) from error
