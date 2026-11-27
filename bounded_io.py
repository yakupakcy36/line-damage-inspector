"""Read regular files without trusting path metadata."""

import os
import stat


def read_regular_file(path, *, max_bytes, label):
    # On POSIX, opening a FIFO for inspection must not wait for a writer.
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError(f"{label} path must point to a regular file")
            if not 0 < metadata.st_size <= max_bytes:
                raise ValueError(f"{label} file must contain 1 to {max_bytes} bytes")
            data = stream.read(metadata.st_size + 1)
    except OSError as exc:
        raise ValueError(f"cannot read {label} file {path}") from exc
    if len(data) != metadata.st_size:
        raise ValueError(f"{label} file size changed while reading")
    return data
