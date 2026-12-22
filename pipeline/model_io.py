"""Shared output names, CSV compatibility and solver result checks."""
import csv
import math
import os
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path

from .io_csv import parse_chfem_log


def stretch_token(value):
    """Preserve legacy two-decimal names and distinguish finer sweeps."""
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid stretch ratio: {value}")
    number = Decimal(str(value))
    return format(number, ".2f") if number.as_tuple().exponent >= -2 else format(number, "f")


def append_result(path, columns, values):
    """Append by column name, including to legacy CSVs with a different order."""
    record = dict(zip(columns, values, strict=True))
    path = Path(path)
    if path.exists() and path.stat().st_size:
        with path.open(encoding="utf-8-sig", newline="") as src:
            reader = csv.reader(src)
            header = next(reader)
            missing = [key for key in columns if key not in header]
            if missing:
                with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                                 encoding="utf-8", newline="") as dst:
                    writer = csv.writer(dst)
                    writer.writerow(header + missing)
                    for row in reader:
                        writer.writerow(row + [""] * len(missing))
        if missing:
            os.replace(dst.name, path)
        columns = header + missing
    with path.open("a", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        if not out.tell():
            writer.writeheader()
        writer.writerow(record)


def validate_result(values, mode, backend):
    required = 6 if mode == "mechanics" or (backend == "puma" and mode == "permeability") else 3
    if len(values) < required or any(
        v is None or v == "" or not math.isfinite(float(v)) for v in values[:required]
    ):
        raise RuntimeError(f"{backend} failed or returned an incomplete {mode} tensor")


def run_chfem(command, mode):
    """Only publish the log from this invocation after checking the tensor."""
    log = Path(command[command.index("-m") + 1])
    with tempfile.TemporaryDirectory(dir=log.parent) as work:
        fresh = Path(work) / log.name
        cmd = list(command)
        cmd[cmd.index("-m") + 1] = str(fresh)
        subprocess.run(cmd, check=True)
        values, seconds = parse_chfem_log(fresh)
        validate_result(values, mode, "chfem")
        fresh.replace(log)
        return values, seconds
