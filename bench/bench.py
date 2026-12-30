#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Artur Andrzejczak
"""Speed of llama-server on fixed prompts or on a growing conversation.

usage: bench.py [--conversation TURNS --corpus FILE [--chars N]] [--out FILE.csv] CONFIG.json [NAME...]

CONFIG.json maps a name to {"build": "stock" | "m10", "env": {...}, "args": "..."}. A "base" key names
another entry whose env and args come first. {models} and {repo} in args and env are replaced.

  STOCK_BIN, M10_BIN   directories with llama-server of the two builds
  MODELS               directory with the GGUF files

Prompt mode sends four prompts: three coding tasks with 512 new tokens each and one text of about
4000 tokens with 256 new tokens. Conversation mode adds N characters of the corpus (default 12000) and
a question per turn, with 128 new tokens per answer, and keeps the whole history. Sampling is greedy.
The server log and the answers go to a directory named after the CSV file.
A run starts when every GPU is below 55 C.
"""
import argparse, csv, json, os, shlex, subprocess, sys, threading, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8099"
FIELDS = ["name", "step", "prompt_tokens", "cached_tokens", "prompt_tps", "gen_tokens", "gen_tps",
          "drafted", "accepted", "vram_mib", "host_ram_gib", "temp_c"]


def smi(query):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [float(x) for x in out.split()]


def mem_available():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 1048576


class Server:
    def __init__(self, name, cfg, log_dir):
        sub = {"{models}": os.environ["MODELS"], "{repo}": str(HERE.parent)}
        def fill(s):
            for k, v in sub.items():
                s = s.replace(k, v)
            return s
        bin_dir = os.environ["STOCK_BIN" if cfg["build"] == "stock" else "M10_BIN"]
        env = {**os.environ, "LD_LIBRARY_PATH": bin_dir, **{k: fill(str(v)) for k, v in cfg["env"].items()}}
        while max(smi("temperature.gpu")) >= 55:
            time.sleep(5)
        self.ram_before = self.ram_min = mem_available()
        self.vram = self.temp = 0
        self.log = open(log_dir / (name.replace("/", "-") + ".log"), "w")
        cmd = [f"{bin_dir}/llama-server", "--host", "127.0.0.1", "--port", "8099", "--jinja", "-fa", "on",
               "-np", "1", "-lzm", "off", "--cache-ram", "0", *shlex.split(fill(cfg["args"]))]
        self.log.write(shlex.join(cmd) + "\n")
        self.log.flush()
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        threading.Thread(target=self.sample, daemon=True).start()

    def sample(self):
        while self.proc.poll() is None:
            self.vram = max(self.vram, *smi("memory.used"))
            self.temp = max(self.temp, *smi("temperature.gpu"))
            self.ram_min = min(self.ram_min, mem_available())
            time.sleep(2)

    def wait_ready(self):
        while self.proc.poll() is None:
            try:
                urllib.request.urlopen(URL + "/health", timeout=2)
                return True
            except OSError:
                time.sleep(1)
        return False

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.log.close()


def ask(messages, max_tokens, cache):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_k": 1, "seed": 1,
            "cache_prompt": cache}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(req, timeout=7200))
    message = reply["choices"][0]["message"]
    return message.get("content") or "", message.get("reasoning_content") or "", reply["timings"]


def steps(args):
    if not args.conversation:
        for name in ("gen", "edit", "tests", "long"):
            text = (HERE / "prompts" / f"{name}.txt").read_text()
            answer, reasoning, timings = ask([{"role": "user", "content": text}], 256 if name == "long" else 512, False)
            yield name, reasoning + answer, timings
        return
    corpus, history = Path(args.corpus).read_text(), []
    for i in range(args.conversation):
        part = corpus[i * args.chars:(i + 1) * args.chars]
        history.append({"role": "user", "content": f"Part {i + 1} of a C++ file follows. Name the two functions in it "
                        f"that are most likely to hide a bug and say why in three sentences.\n\n```cpp\n{part}\n```"})
        answer, reasoning, timings = ask(history, 128, True)
        history.append({"role": "assistant", "content": answer})
        yield f"turn{i + 1}", reasoning + answer, timings


def resolve(configs, name):
    cfg = configs[name]
    if "base" not in cfg:
        return {"env": {}, **cfg}
    base = resolve(configs, cfg["base"])
    return {"build": cfg.get("build", base["build"]), "env": {**base["env"], **cfg.get("env", {})},
            "args": base["args"] + " " + cfg.get("args", "")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("names", nargs="*")
    p.add_argument("--conversation", type=int, metavar="TURNS")
    p.add_argument("--corpus", help="text file for the conversation, src/llama-context.cpp in the published runs")
    p.add_argument("--chars", type=int, default=12000)
    p.add_argument("--out", default="bench.csv")
    args = p.parse_args()
    configs = json.loads(Path(args.config).read_text())
    log_dir = Path(args.out).resolve().with_suffix("")
    log_dir.mkdir(parents=True, exist_ok=True)
    new = not Path(args.out).exists()
    with open(args.out, "a", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        if new:
            out.writeheader()
        for name in args.names or [n for n in configs if not configs[n].get("abstract")]:
            server = Server(name, resolve(configs, name), log_dir)
            try:
                if not server.wait_ready():
                    print(f"{name}: server exited, see {server.log.name}", flush=True)
                    continue
                for step, text, t in steps(args):
                    (log_dir / f"{name.replace('/', '-')}-{step}.txt").write_text(text)
                    row = dict(name=name, step=step, prompt_tokens=t["prompt_n"], cached_tokens=t.get("cache_n", 0),
                               prompt_tps=round(t["prompt_per_second"], 2), gen_tokens=t["predicted_n"],
                               gen_tps=round(t["predicted_per_second"], 2), drafted=t.get("draft_n", ""),
                               accepted=t.get("draft_n_accepted", ""), vram_mib=int(server.vram),
                               host_ram_gib=round(server.ram_before - server.ram_min, 1), temp_c=int(server.temp))
                    out.writerow(row)
                    f.flush()
                    print(" ".join(str(v) for v in row.values()), flush=True)
            except (OSError, ValueError, KeyError) as e:
                print(f"{name}: {e!r}, see {server.log.name}", flush=True)
            finally:
                server.stop()


if __name__ == "__main__":
    sys.exit(main())
