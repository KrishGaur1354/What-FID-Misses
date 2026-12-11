"""Build a calibrated INT8 (+FP16 fallback) TensorRT engine of the denoiser on the Jetson.

    python build_int8.py --onnx ~/onnx_test/denoiser_fixed_trt.onnx --calib ~/onnx_test/calib_pack.npz \
        --out ~/onnx_test/denoiser_int8cal.engine

The calibration pack is made on the laptop (`tools/jetson_gen.py make-calib`): denoiser
inputs (x, t, text_emb) recorded while the FP32 model samples TRAIN-split captions, for
the sampler steps the INT8 engine will run (steps 1-8 of the recipe). No motion data.
Entropy calibration (IInt8EntropyCalibrator2); the cache is written next to the engine.
After the build the script reports how many layers TensorRT actually runs in INT8.

Build in the session and power mode in which the engine will be timed.

Rebuild from an existing calibration cache, with TensorRT's verbose log written to a file
(it records, for each layer, which formats and tactics were tried and their times):
    python build_int8.py --onnx ~/onnx_test/denoiser_fixed_trt.onnx \
        --cache ~/onnx_test/denoiser_int8cal.engine.calib.cache \
        --out ~/onnx_test/denoiser_int8cal_1018.engine --verbose-log ~/phasej/int8cal_build_verbose.log
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np

try:
    import tensorrt as trt
except ImportError:                                       # JetPack installs it for the system Python
    sys.path.append("/usr/lib/python3.10/dist-packages")
    import tensorrt as trt
import torch


class FileLogger(trt.ILogger):
    """Every message to a file; warnings and errors also to the console."""
    def __init__(self, path: str):
        trt.ILogger.__init__(self)
        self.fh = open(path, "w", encoding="utf-8")

    def log(self, severity, msg):
        print(f"[{severity.name}] {msg}", file=self.fh)
        if int(severity) <= int(trt.ILogger.Severity.WARNING):
            print(f"[TRT] [{severity.name}] {msg}", flush=True)


class PackCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, pack, dtypes: dict, cache: str, limit: int):
        super().__init__()
        self.pack, self.dtypes, self.cache = pack, dtypes, cache
        n = len(pack["x"]) if pack is not None else 0     # no pack: the cache must supply every scale
        self.n = min(n, limit) if limit else n
        self.i, self.cur = 0, {}

    def get_batch_size(self):
        return int(self.pack["x"].shape[1]) if self.pack is not None else 2

    def get_batch(self, names):
        if self.i >= self.n:
            return None
        self.cur = {n: torch.from_numpy(np.ascontiguousarray(self.pack[n][self.i])).to("cuda", self.dtypes[n]).contiguous()
                    for n in names}                       # kept alive until the next call
        self.i += 1
        if self.i % 50 == 0 or self.i == self.n:
            print(f"  calibration batch {self.i}/{self.n}", flush=True)
        return [int(self.cur[n].data_ptr()) for n in names]

    def read_calibration_cache(self):
        if os.path.exists(self.cache):
            print(f"using the calibration cache {self.cache}")
            with open(self.cache, "rb") as fh:
                return fh.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache, "wb") as fh:
            fh.write(cache)
        print(f"wrote the calibration cache {self.cache}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--calib", default="", help="calib_pack.npz from `jetson_gen.py make-calib`")
    ap.add_argument("--cache", default="", help="existing calibration cache to build from (no pack needed); "
                    "default: <out>.calib.cache")
    ap.add_argument("--verbose-log", default="", help="write TensorRT's verbose log to this file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N calibration batches (0 = all)")
    ap.add_argument("--no-fp16", action="store_true", help="INT8 with FP32 fallback instead of FP16")
    args = ap.parse_args()
    onnx, out = os.path.expanduser(args.onnx), os.path.expanduser(args.out)
    cache = os.path.expanduser(args.cache) if args.cache else out + ".calib.cache"
    if args.calib:
        pack = dict(np.load(os.path.expanduser(args.calib), allow_pickle=False))     # read once
        if str(pack.get("split")) != "train":
            sys.exit("the calibration pack is not marked split = train")
        print(f"calibration: {len(pack['x'])} batches, {int(pack['n_clips'])} train captions, seed {int(pack['seed'])}, "
              f"sampler steps {pack['steps'].tolist()}")
    elif os.path.exists(cache):
        pack = None
        print(f"no pack: building from the calibration cache {cache}")
    else:
        sys.exit("give --calib, or --cache pointing to an existing calibration cache")

    logger = FileLogger(os.path.expanduser(args.verbose_log)) if args.verbose_log else trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        sys.exit("ONNX parsing failed")
    to_torch = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
                trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64}
    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    dtypes = {t.name: to_torch[t.dtype] for t in inputs}
    for t in inputs:
        if pack is not None and tuple(t.shape) != tuple(pack[t.name].shape[1:]):
            sys.exit(f"input {t.name}: the network expects {tuple(t.shape)}, the pack has {tuple(pack[t.name].shape[1:])}")

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    if not args.no_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.int8_calibrator = PackCalibrator(pack, dtypes, cache, args.limit)
    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        sys.exit("the engine build failed")
    with open(out, "wb") as fh:
        fh.write(plan)
    print(f"built in {time.time() - t0:.0f} s; wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")

    try:                                                  # which precision does each layer really run in?
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
        kinds = collections.Counter()
        for layer in info.get("Layers", []):
            outs = layer.get("Outputs", []) if isinstance(layer, dict) else []
            fmt = (outs[0].get("Format/Datatype", "?") if outs else "?").lower()   # e.g. "Row major Int8 format", "Half"
            kinds[next((k for k, words in (("INT8", ("int8",)), ("FP16", ("fp16", "half")), ("FP32", ("fp32", "float")))
                        if any(w in fmt for w in words)), "other")] += 1
        print(f"{sum(kinds.values())} engine layers by output precision: {dict(kinds)}")
        with open(out + ".layers.json", "w") as fh:
            json.dump(info, fh)
    except Exception as exc:
        print(f"layer report not available ({exc})")


if __name__ == "__main__":
    main()
