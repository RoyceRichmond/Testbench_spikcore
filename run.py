"""
run.py - Ejecuta los experimentos del testbench del Spikcore con el Analog Discovery 3.

  python run.py list
  python run.py swmatrix --mock                     # gemelo del banco, sin hardware
  python run.py ah_neuron --board mi_placa.json
  python run.py ah_neuron --set i_scale=6 v_bias=0.55
  python run.py synapse --set "vs_list=[1.3,3.3]" n_avg=32
  python run.py all --mock                          # todos, en orden de puesta en marcha
  python run.py show-config ah_tuning               # parámetros por defecto

Opciones:
  --board FILE    descripción de la placa (ver board_example.json)
  --mock          usa el gemelo (twin.py) en lugar del AD3
  --yes           no pide confirmaciones (asume que la placa ya está como se indica)
  --show          abre las gráficas al final
  --out DIR       carpeta base de resultados (default: results/)
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import sys
from datetime import datetime

import experiments as E
from board import load_board

ORDER = ["swmatrix", "ah_neuron", "ah_tuning", "ah_array", "synapse", "synapse_bias", "network",
         "lif", "lif_tuning"]


def parse_sets(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def open_device(board, mock):
    if mock:
        from twin import TwinAD3
        return TwinAD3(board)
    from ad3 import AD3
    ch = board["chip"]
    return AD3(v_limits=(ch["v_pin_min"], ch["v_pin_max"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Testbench Spikcore + Analog Discovery 3",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("experiment", help="nombre, 'all', 'list' o 'show-config'")
    ap.add_argument("extra", nargs="?", help="experimento para show-config")
    ap.add_argument("--board")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", nargs="*", default=[], metavar="clave=valor")
    args = ap.parse_args(argv)

    if args.experiment == "list":
        for n in ORDER:
            print(f"  {n:13s} {E.EXPERIMENTS[n][0].__doc__.strip().splitlines()[0] if E.EXPERIMENTS[n][0].__doc__ else ''}")
        return
    if args.experiment == "show-config":
        print(json.dumps(E.EXPERIMENTS[args.extra][1], indent=2))
        return
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")

    board = load_board(args.board)
    names = ORDER if args.experiment == "all" else [args.experiment]
    for n in names:
        if n not in E.EXPERIMENTS:
            sys.exit(f"Experimento desconocido: {n}. Usa 'python run.py list'.")
    overrides = parse_sets(args.set)

    dev = open_device(board, args.mock)
    dev.open()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        bench = None
        for n in names:
            fn, defaults = E.EXPERIMENTS[n]
            p = copy.deepcopy(defaults)
            unknown = [k for k in overrides if k not in p]
            if unknown and args.experiment != "all":
                sys.exit(f"Parámetros desconocidos para {n}: {unknown}. Ver: python run.py show-config {n}")
            p.update({k: v for k, v in overrides.items() if k in p})
            outdir = os.path.join(args.out, f"{stamp}_{n}{'_mock' if args.mock else ''}")
            if bench is None:
                bench = E.Bench(dev, board, outdir, mock=args.mock, interactive=not args.yes)
                bench.power_up()
            else:
                bench.out = outdir
                os.makedirs(outdir, exist_ok=True)
            with open(os.path.join(outdir, "run.json"), "w", encoding="utf-8") as f:
                json.dump({"experiment": n, "params": p, "mock": args.mock, "board": board,
                           "time": datetime.now().isoformat()}, f, indent=2, default=str)
            print(f"\n[RUN] {n} -> {outdir}")
            fn(bench, p)
    finally:
        dev.close()
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
