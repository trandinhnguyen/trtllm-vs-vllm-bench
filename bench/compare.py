"""Compact TensorRT-LLM vs vLLM table (means of repeated runs) with the vLLM/TRT-LLM difference.
    python3 bench/compare.py"""
import glob, json, os, re, statistics
from collections import defaultdict
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "bench")
PAT = re.compile(r"serve_fp8_isl(\d+)_osl(\d+)_c(\d+)(?:_prefix(\d+))?_r\d+\.json$")
k = lambda n: f"{n // 1024}k" if n >= 1024 else str(n)
for mdir in sorted(glob.glob(os.path.join(ROOT, "qwen3-*"))):
    d = defaultdict(dict)
    for eng in os.listdir(mdir):
        runs = defaultdict(list)
        for f in glob.glob(os.path.join(mdir, eng, "*_r*.json")):
            m = PAT.search(f)
            if m: runs[tuple(int(x or 0) for x in m.groups())].append(json.load(open(f)))
        for key, rs in runs.items():
            d[key][eng] = {x: statistics.mean(r[x] for r in rs) for x in ("output_throughput", "mean_ttft_ms", "mean_tpot_ms")}
    print(f"\n{os.path.basename(mdir)}\n| Scenario | TRT-LLM tok/s | vLLM tok/s | vLLM vs TRT-LLM | TRT-LLM TTFT | vLLM TTFT | TRT-LLM TPOT | vLLM TPOT |")
    for key in sorted(d, key=lambda s: (s[3] > 0, s[0] > 8192, -s[0], s[2])):
        t, v = d[key].get("trtllm"), d[key].get("vllm")
        if not (t and v): continue
        isl, osl, c, p = key
        name = f"{k(isl)}/{k(osl)} c{c}" + (f" +{p} prefix" if p else "")
        f = lambda x: f"{x:,.1f}" if x < 100 else f"{x:,.0f}"
        print(f"| {name} | {f(t['output_throughput'])} | {f(v['output_throughput'])} | {(v['output_throughput']/t['output_throughput']-1)*100:+.0f}% | "
              f"{t['mean_ttft_ms']:,.0f} ms | {v['mean_ttft_ms']:,.0f} ms | {t['mean_tpot_ms']:.2f} | {v['mean_tpot_ms']:.2f} |")
        for e in sorted(x for x in d[key] if x not in ("trtllm", "vllm")):
            o = d[key][e]
            print(f"|   ({e}) | {f(o['output_throughput'])} | | {(o['output_throughput']/t['output_throughput']-1)*100:+.0f}% vs TRT-LLM | {o['mean_ttft_ms']:,.0f} ms | | {o['mean_tpot_ms']:.2f} | |")
