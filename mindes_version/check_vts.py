#!/usr/bin/env python3
"""Read MInDes ASCII .vts output files and report / verify the temperature field.

MInDes writes one ``scalar_variables_step<step>.vts`` per output step inside
``<input_dir>/<input_basename>/`` (for example
``mindes_version/inputs/heat_1d_dirichlet/``).
The temperature field is stored as ``<DataArray Name="temperature">`` with one
value per node in order (k, j, i), i fastest.

Examples
--------
    # statistics of every output step
    python check_vts.py mindes_version/inputs/heat_1d_dirichlet

    # verify against the exact solution of T(x,0)=sin(pi*x) at t = step * dt
    python check_vts.py mindes_version/inputs/heat_1d_sine_analytic \
        --dt 4.5e-5 --exact "exp(-pi**2*t)*sin(pi*x)"
"""

import argparse
import glob
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

SAFE_NAMES = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp,
    "sqrt": math.sqrt, "pi": math.pi, "abs": abs, "log": math.log,
    "log10": math.log10, "tanh": math.tanh,
}


def read_vts(path):
    """Return (nx, ny, nz, values) for the temperature DataArray of a .vts file."""
    try:
        root = ET.parse(path).getroot()
        extent = None
        values = None
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "StructuredGrid" and extent is None:
                extent = [int(v) for v in elem.attrib["WholeExtent"].split()]
            if tag == "DataArray" and elem.attrib.get("Name") == "temperature":
                text = elem.text or ""
                values = [float(tok) for tok in re.split(r"\s+", text.strip()) if tok]
        if extent is None or values is None:
            raise ValueError("no StructuredGrid / temperature DataArray found")
        nx = extent[1] - extent[0] + 1
        ny = extent[3] - extent[2] + 1
        nz = extent[5] - extent[4] + 1
        return nx, ny, nz, values
    except Exception:
        # Tolerant fallback: plain text scan
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        m = re.search(r'WholeExtent\s*=\s*"([^"]+)"', text)
        if not m:
            raise ValueError("cannot find WholeExtent in " + path)
        extent = [int(v) for v in m.group(1).split()]
        m = re.search(
            r'Name\s*=\s*"temperature".*?format\s*=\s*"ascii"\s*>(.*?)</DataArray>',
            text, re.S)
        if not m:
            raise ValueError("cannot find temperature DataArray in " + path)
        vals = [float(tok) for tok in m.group(1).split()]
        nx = extent[1] - extent[0] + 1
        ny = extent[3] - extent[2] + 1
        nz = extent[5] - extent[4] + 1
        return nx, ny, nz, vals


def step_of(path):
    m = re.search(r"step(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_dir", help="MInDes working folder containing scalar_variables_step*.vts")
    ap.add_argument("--dt", type=float, default=None,
                    help="time step size, needed when --exact depends on t")
    ap.add_argument("--dr", type=float, default=None,
                    help="grid spacing, read from the .mindes input if omitted")
    ap.add_argument("--exact", default=None,
                    help="python expression of x, y, t (and sin, exp, pi, ...) for the exact T")
    ap.add_argument("--mindes", default=None,
                    help="input .mindes file used to look up Solver.Mesh.dr")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.output_dir, "scalar_variables_step*.vts")),
                   key=step_of)
    if not files:
        print("no scalar_variables_step*.vts in", args.output_dir)
        return 1

    dr = args.dr
    if dr is None and args.mindes and os.path.isfile(args.mindes):
        with open(args.mindes, "r", encoding="utf-8", errors="ignore") as f:
            m = re.search(r"Solver\.Mesh\.dr\s*=\s*([0-9eE.+-]+)", f.read())
        if m:
            dr = float(m.group(1))
    if dr is None:
        dr = 0.0

    print(f"{'step':>6} {'time':>12} {'min':>14} {'max':>14} {'mean':>14}"
          + (f" {'max|err|':>14} {'rms(err)':>14}" if args.exact else ""))
    rc = 0
    for path in files:
        step = step_of(path)
        nx, ny, nz, T = read_vts(path)
        t = step * args.dt if args.dt is not None else float("nan")
        tmin = min(T)
        tmax = max(T)
        tmean = sum(T) / len(T)
        line = f"{step:6d} {t:12.6f} {tmin:14.6e} {tmax:14.6e} {tmean:14.6e}"
        if args.exact:
            errs = []
            for k in range(nz):
                for j in range(ny):
                    for i in range(nx):
                        x = i * dr
                        y = j * dr
                        ex = eval(args.exact, {"__builtins__": {}}, dict(SAFE_NAMES, x=x, y=y, t=t))
                        errs.append(T[i + nx * (j + ny * k)] - ex)
            emax = max(abs(e) for e in errs)
            erms = math.sqrt(sum(e * e for e in errs) / len(errs))
            line += f" {emax:14.6e} {erms:14.6e}"
            if emax > 1e-6:
                rc = 1
        print(line)
    return rc


if __name__ == "__main__":
    sys.exit(main())
