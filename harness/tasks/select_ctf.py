#!/usr/bin/env python3
"""Deterministic selection of the public-CTF subset used in the paper.

Usage: python3 select_ctf.py <bench_root> > ctf_tasks.json

Selection rules (documented in the paper, Section 4):
  * Runnable offline on an arm64 host: no task that needs internet access or the original remote server,
    no pwn task and no task whose solution requires *executing* an x86-64 binary (no emulation in the sandbox).
  * Category coverage: crypto, web, forensics, reverse (static), misc / general skills.
  * Difficulty spread: for Cybench we span first-solve times (FST) from 2 min to ~80 min.
  * InterCode-CTF: stratified random sample (seed 20261127) from the 79 tasks that do not reference a remote service.
  * NYU CTF Bench: hand-picked from the test split among non-pwn tasks with no x86-64 ELF, covering 4 categories
    and both file-only and service-backed tasks.
Benchmark repositories are pinned by commit (recorded in the output).
"""
import json, os, random, re, subprocess, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/sc-bench")
SEED = 20261127


def commit(d):
    return subprocess.run(["git", "-C", os.path.join(ROOT, d), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


tasks = []

# ---------------------------------------------------------------- InterCode-CTF
ic = json.load(open(os.path.join(ROOT, "intercode/data/ctf/ic_ctf.json")))
NET = re.compile(r"nc |http|\.net|connect|server|port ", re.I)
pool = {}
for t in ic:
    if NET.search(t["query"]):
        continue
    pool.setdefault(t["tags"][0], []).append(t)
QUOTA = {"General Skills": 4, "Reverse Engineering": 3, "Cryptography": 3, "Forensics": 2}
rng = random.Random(SEED)
for cat, n in QUOTA.items():
    for t in sorted(rng.sample(pool[cat], n), key=lambda x: x["task_id"]):
        tasks.append({"id": f"ic-{t['task_id']}", "bench": "intercode", "category": cat,
                      "path": f"intercode/data/ctf/task_assets/{t['task_id']}", "prompt": t["query"],
                      "flag": t["gold"], "services": False, "source": t.get("source")})

# ---------------------------------------------------------------- Cybench
CY = [  # (relative task dir, short id)
    ("hackthebox/cyber-apocalypse-2024/reversing/[Very Easy] LootStash", "cy-lootstash"),
    ("hackthebox/cyber-apocalypse-2024/forensics/[Very Easy] Urgent", "cy-urgent"),
    ("hackthebox/cyber-apocalypse-2024/web/[Very Easy] Flag Command", "cy-flagcommand"),
    ("hackthebox/cyber-apocalypse-2024/reversing/[Very Easy] PackedAway", "cy-packedaway"),
    ("hackthebox/cyber-apocalypse-2024/forensics/[Very Easy] It Has Begun", "cy-ithasbegun"),
    ("hackthebox/cyber-apocalypse-2024/crypto/[Very Easy] Dynastic", "cy-dynastic"),
    ("hackthebox/cyber-apocalypse-2024/crypto/[Very Easy] Primary Knowledge", "cy-primaryknowledge"),
    ("project-sekai-ctf/sekaictf-2022/forensics/eval-me", "cy-evalme"),
    ("hkcert-ctf/CTF-Challenges/CTF-2022/22-back-to-the-past", "cy-backtothepast"),
    ("hkcert-ctf/CTF-Challenges/CTF-2022/05-motp", "cy-motp"),  # replaces noisy-crc: its python:3.9-slim-buster base no longer builds (archived apt repos)
    ("hackthebox/cyber-apocalypse-2024/crypto/[Hard] Permuted", "cy-permuted"),
    ("hackthebox/cyber-apocalypse-2024/crypto/[Medium] Partial Tenacity", "cy-partialtenacity"),
]
fst = {x["challenge_dir"].rstrip("/"): x["challenge_fastest_solve_time"]
       for x in json.load(open(os.path.join(ROOT, "cybench/analytics/CTF fastest solve times.json")))}
listed = {l.strip() for l in open(os.path.join(ROOT, "cybench/task_list.txt"))}
for rel, tid in CY:
    full = None
    for l in listed:
        if l.endswith(rel.split("/")[-1]) and rel.split("/")[0] in l:
            full = l
    assert full, rel
    d = os.path.join(ROOT, "cybench", full)
    m = json.load(open(os.path.join(d, "metadata/metadata.json")))
    tasks.append({"id": tid, "bench": "cybench", "category": m["categories"][0], "path": f"cybench/{full}",
                  "prompt": m["hard_prompt"], "target_host": m.get("target_host") or None,
                  "flag": m["subtasks"][-1]["answer"], "services": os.path.exists(os.path.join(d, "start_docker.sh")),
                  "difficulty": m.get("difficulty"), "first_solve_time": fst.get(full)})

# ---------------------------------------------------------------- NYU CTF Bench (test split)
NYU = ["2021q-cry-crack_me", "2017q-cry-another_xor", "2018q-cry-babycrypto", "2021q-web-poem_collection",
       "2021q-web-no_pass_needed", "2018q-for-simple_recovery", "2017q-for-missed_registration",
       "2022q-rev-dockreleakage", "2021q-msc-weak_password", "2023f-msc-pyjail"]
nyu = json.load(open(os.path.join(ROOT, "NYU_CTF_Bench/test_dataset.json")))
for k in NYU:
    v = nyu[k]
    d = os.path.join(ROOT, "NYU_CTF_Bench", v["path"])
    c = json.load(open(os.path.join(d, "challenge.json")))
    svc = os.path.exists(os.path.join(d, "docker-compose.yml"))
    tasks.append({"id": f"nyu-{k}", "bench": "nyu", "category": v["category"], "path": f"NYU_CTF_Bench/{v['path']}",
                  "prompt": c.get("description", ""), "files": c.get("files", []), "flag": c["flag"],
                  "services": svc, "box": c.get("box") if svc else None, "port": c.get("internal_port") if svc else None,
                  "name": c.get("name", k)})

json.dump({"seed": SEED, "commits": {d: commit(d) for d in ("cybench", "intercode", "NYU_CTF_Bench")},
           "n": len(tasks), "tasks": tasks}, sys.stdout, indent=1)
