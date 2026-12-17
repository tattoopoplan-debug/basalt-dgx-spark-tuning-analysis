"""KV int8 vs nvfp4 A/B on Spark: long-context decode speed + needle retrieval
+ greedy output identity check. Reports engine-measured decode_tok_s from /metrics.
Usage: python kv_ab.py <label> [--needle] [--identity]
"""
import json, random, sys, time, urllib.request

URL = "http://localhost:8889/v1/chat/completions"
METRICS = "http://localhost:8889/metrics"
MODEL = "Qwen4-35B-A3B"

VOCAB_A = ["the","system","process","request","server","module","cache","thread","kernel","buffer",
           "packet","queue","table","index","value","pointer","function","method","class","object",
           "network","storage","memory","register","signal","channel","stream","block","frame","node"]
VOCAB_B = ["handles","returns","maps","allocates","releases","forwards","validates","schedules","buffers","resolves",
           "encodes","decodes","merges","splits","filters","routes","locks","unlocks","copies","parses"]
VOCAB_C = ["after","before","while","unless","until","because","although","however","therefore","instead"]

def sentence(rng):
    n = rng.randint(6, 14)
    parts = []
    for _ in range(n):
        v = rng.random()
        if v < 0.55: w = rng.choice(VOCAB_A)
        elif v < 0.8: w = rng.choice(VOCAB_B)
        elif v < 0.92: w = rng.choice(VOCAB_C)
        else: w = str(rng.randint(0, 999))
        parts.append(w)
    s = " ".join(parts)
    return s[0].upper() + s[1:] + "."

def build_filler(rng, target_chars):
    out = []
    total = 0
    while total < target_chars:
        para = " ".join(sentence(rng) for _ in range(rng.randint(8, 16)))
        out.append(para)
        total += len(para) + 1
    return "\n\n".join(out)

def chat(messages, max_tokens=256, temp=0.0):
    body = json.dumps({"model": MODEL, "messages": messages,
                       "max_tokens": max_tokens, "temperature": temp}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    wall = time.time() - t0
    return d, wall

def last_request_metrics():
    with urllib.request.urlopen(METRICS, timeout=10) as r:
        m = json.loads(r.read())
    return m["requests"][0] if m.get("requests") else None

def wait_engine_ready(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://localhost:8889/v1/models", timeout=3) as r:
                d = json.loads(r.read())
            if d["data"][0]["status"]["value"] == "loaded":
                return True
        except Exception:
            pass
        time.sleep(3)
    return False

label = sys.argv[1] if len(sys.argv) > 1 else "run"

# --- 1. long-context decode (~120K tokens like Hermes traffic) ---
# ~4 chars/token for this vocab mix; aim 115K tokens -> ~460K chars filler, split around needle
rng = random.Random(7)
filler1 = build_filler(rng, 420_000)
needle = "IMPORTANT RECORD: The secret codeword for operation NIGHTINGALE is ZULU-7741-epsilon."
filler2 = build_filler(rng, 200_000)
long_prompt = ("You are a document analysis assistant. Below is a long operations log. "
               "Answer the final question precisely.\n\n" + filler1 + "\n\n" + needle +
               "\n\n" + filler2 + "\n\nQuestion: According to the log, what is the secret "
               "codeword for operation NIGHTINGALE? Answer in one short sentence.")

if not wait_engine_ready():
    print("engine not ready"); sys.exit(1)

d, wall = chat([{"role": "user", "content": long_prompt}], max_tokens=256)
rm = last_request_metrics()
u = d.get("usage", {})
print(f"[{label}] LONG run1: prompt={rm.get('prompt_tokens')} reused={rm.get('reused')} "
      f"ttft={rm.get('ttft_s')}s decode={rm.get('decode_tok_s')} tok/s "
      f"acc={rm.get('drafts_accepted')}/{rm.get('drafts_offered')} wall={wall:.1f}s")
needle_ok = "ZULU-7741-epsilon" in d["choices"][0]["message"]["content"]
print(f"[{label}] needle hit: {needle_ok} | answer: {d['choices'][0]['message']['content'][:80]!r}")

d, wall = chat([{"role": "user", "content": long_prompt}], max_tokens=256)
rm = last_request_metrics()
print(f"[{label}] LONG run2(cached): prompt={rm.get('prompt_tokens')} reused={rm.get('reused')} "
      f"ttft={rm.get('ttft_s')}s decode={rm.get('decode_tok_s')} tok/s "
      f"acc={rm.get('drafts_accepted')}/{rm.get('drafts_offered')}")

# --- 2. greedy identity check (mid-length, temp 0) ---
if "--identity" in sys.argv:
    mid_prompt = ("Explain in detail how a CPU branch predictor works, including TAGE, "
                  "perceptron predictors, and speculative execution side channels. "
                  "Use concrete examples.")
    d1, _ = chat([{"role": "user", "content": mid_prompt}], max_tokens=320)
    out1 = d1["choices"][0]["message"]["content"]
    rm = last_request_metrics()
    print(f"[{label}] IDENTITY: decode={rm.get('decode_tok_s')} tok/s acc="
          f"{rm.get('drafts_accepted')}/{rm.get('drafts_offered')}")
    with open(f"/home/tattoo/.hermes/cache/scratch/identity_{label}.txt", "w") as f:
        f.write(out1)
    print(f"[{label}] identity output saved ({len(out1)} chars)")

print("DONE", label)
