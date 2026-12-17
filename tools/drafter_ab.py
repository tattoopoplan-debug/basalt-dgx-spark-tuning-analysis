"""Drafter recipe A/B: prose / code / tool-JSON workloads at long context.
Reads engine-reported decode_tok_s + draft acceptance per request.
Usage: python drafter_ab.py <label>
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
    out, total = [], 0
    while total < target_chars:
        para = " ".join(sentence(rng) for _ in range(rng.randint(8, 16)))
        out.append(para); total += len(para) + 1
    return "\n\n".join(out)

def chat(prompt, max_tokens=256):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d, time.time() - t0

def last_rm():
    with urllib.request.urlopen(METRICS, timeout=10) as r:
        m = json.loads(r.read())
    return m["requests"][0] if m.get("requests") else {}

def wait_ready(timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://localhost:8889/v1/models", timeout=3) as r:
                if json.loads(r.read())["data"][0]["status"]["value"] == "loaded":
                    return True
        except Exception: pass
        time.sleep(3)
    return False

label = sys.argv[1]
if not wait_ready():
    print("engine not ready"); sys.exit(1)

rng = random.Random(11)
ctx = build_filler(rng, 560_000)   # ~118K tokens like Hermes turns

TASKS = {
  "prose": "Explain in detail how a CPU branch predictor works, including TAGE, perceptron predictors, "
           "and speculative execution side channels like Spectre. Use concrete examples.",
  "code":  "Write a well-documented Python module implementing an LRU cache with TTL support and thread "
           "safety. Include a timing wheel for expiry and unit tests using pytest.",
  "json":  "You must respond ONLY with a JSON array (no prose) describing the 8 most common HTTP error "
           "codes as objects: {\"code\": <int>, \"name\": \"...\", \"cause\": \"...\", \"fix\": \"...\"}. "
           "Output valid JSON only.",
}

print(f"== {label} ==")
for name, q in TASKS.items():
    prompt = ctx + "\n\n---\nTask: " + q
    for run in (1, 2):
        d, wall = chat(prompt)
        rm = last_rm()
        u = d.get("usage", {})
        acc = rm.get("drafts_accepted", 0); off = rm.get("drafts_offered", 1)
        print(f"  {name} r{run}: decode={rm.get('decode_tok_s')} tok/s acc={acc}/{off}"
              f" ({100*acc/max(off,1):.0f}%) dl={rm.get('draft_len')} "
              f"ttft={rm.get('ttft_s')}s cached={rm.get('reused')>1000} "
              f"out_tok={u.get('completion_tokens')}")
