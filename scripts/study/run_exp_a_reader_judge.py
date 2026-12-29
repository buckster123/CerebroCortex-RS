#!/usr/bin/env python3
"""
`STUDY-S2` Stage 2 — Standardized Reader-Normalized QA & Official Rubric Judge Runner (`Exp A`).

Reads deterministic retrieved context bundles from `/fast/study-datasets/exp_a_reader_contexts.json`
(produced by `study_exp_ab_memory_benchmarks.rs`) and evaluates:
  1. `No-Context Floor Control` (0 retrieved memories — certifies zero parametric leakage)
  2. `Flat vec0 Cosine` (matched token budget: 2,000 tok LoCoMo / 2,500 tok LongMemEval-S)
  3. `Classical Hybrid IR (Cosine + BM25 RRF + Recency)` (matched token budget)
  4. `2-Hop Graph PPR` (matched token budget)
  5. `CerebroCortex-RS (Full Bounded-Manifold)` (matched token budget)
  6. `Full-Context Conversation Stuffing` (~16k tok ceiling control on LoCoMo)

Enforces all `PAPER-MSG-006` §5 scoring invariants:
  - Official English `PorterStemmer` (1980) + Cat-1 comma-separated sub-answer F1 on `LoCoMo`.
  - Dedicated `Category 5 (Adversarial / Unanswerable)` Abstain Accuracy column (never mixed into Cat 1-4).
  - Official `LongMemEval` per-`question_type` binary judge rubrics (`±1` off-by-one inclusive tolerance on
    `temporal-reasoning`, latest-value check on `knowledge-update`, rubric satisfaction on
    `single-session-preference`, and explicit abstention verification on `_abs` items).
  - Context-SHA256 memoization + incremental disk checkpointing + 10,000-resample paired bootstrap 95% CIs.
  - Zero secret printing (`GEMINI_API_KEY` read silently from `~/.config/hadron/env`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import string
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
CTX_PATH = Path("/fast/study-datasets/exp_a_reader_contexts.json")
CKPT_PATH = Path("/fast/study-datasets/exp_a_reader_judge_cache.json")
IR_RES_PATH = ROOT / "paper" / "results" / "exp_ab_retrieval_and_ablations.json"
OUT_PATH = ROOT / "paper" / "results" / "exp_ab_locomo_longmemeval.json"

# ---------------------------------------------------------------------------
# Martin Porter (1980) Official English Stemmer (Zero third-party pip deps)
# ---------------------------------------------------------------------------


def _is_cons(w: str, i: int) -> bool:
    ch = w[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return True if i == 0 else (not _is_cons(w, i - 1))
    return True


def _measure_m(w: str) -> int:
    n = len(w)
    i = 0
    while i < n and _is_cons(w, i):
        i += 1
    m = 0
    while i < n:
        while i < n and not _is_cons(w, i):
            i += 1
        if i >= n:
            break
        m += 1
        while i < n and _is_cons(w, i):
            i += 1
    return m


def _vowel_in_stem(w: str) -> bool:
    return any(not _is_cons(w, i) for i in range(len(w)))


def _double_c(w: str) -> bool:
    return len(w) >= 2 and w[-1] == w[-2] and _is_cons(w, len(w) - 1)


def _cvc(w: str) -> bool:
    if len(w) < 3:
        return False
    if not _is_cons(w, len(w) - 1) or _is_cons(w, len(w) - 2) or not _is_cons(w, len(w) - 3):
        return False
    return w[-1] not in "wxy"


def porter_stem(word: str) -> str:
    w = word.lower()
    if len(w) <= 2 or not w.isalpha() or not w.isascii():
        return w

    # Step 1a
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif not w.endswith("ss") and w.endswith("s"):
        w = w[:-1]

    # Step 1b
    extra = False
    if w.endswith("eed"):
        if _measure_m(w[:-3]) > 0:
            w = w[:-1]
    elif w.endswith("ed"):
        if _vowel_in_stem(w[:-2]):
            w = w[:-2]
            extra = True
    elif w.endswith("ing"):
        if _vowel_in_stem(w[:-3]):
            w = w[:-3]
            extra = True
    if extra:
        if w.endswith(("at", "bl", "iz")):
            w += "e"
        elif _double_c(w) and w[-1] not in "lsz":
            w = w[:-1]
        elif _measure_m(w) == 1 and _cvc(w):
            w += "e"

    # Step 1c
    if w.endswith("y") and _vowel_in_stem(w[:-1]):
        w = w[:-1] + "i"

    # Step 2
    step2 = [
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
        ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
        ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
        ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
        ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
        ("logi", "log"),
    ]
    for suf, rep in step2:
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if _measure_m(stem) > 0:
                w = stem + rep
            break

    # Step 3
    step3 = [
        ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
        ("ical", "ic"), ("ful", ""), ("ness", ""),
    ]
    for suf, rep in step3:
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if _measure_m(stem) > 0:
                w = stem + rep
            break

    # Step 4
    step4 = [
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment",
        "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
    ]
    for suf in step4:
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if suf == "ion":
                if stem and stem[-1] in "st" and _measure_m(stem) > 1:
                    w = stem
            elif _measure_m(stem) > 1:
                w = stem
            break

    # Step 5
    if w.endswith("e"):
        stem = w[:-1]
        m = _measure_m(stem)
        if m > 1 or (m == 1 and not _cvc(stem)):
            w = stem
    if _measure_m(w) > 1 and _double_c(w) and w.endswith("l"):
        w = w[:-1]
    return w


def locomo_normalize(s: str) -> list[str]:
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return [porter_stem(tok) for tok in s.split() if tok]


def locomo_f1_single(pred: str, gold: str) -> float:
    if pred.strip().upper().startswith("UNANSWERABLE"):
        return 0.0
    pt = locomo_normalize(pred)
    gt = locomo_normalize(gold)
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pt)
    rec = num_same / len(gt)
    return (2.0 * prec * rec) / (prec + rec)


def locomo_f1_official(pred: str, gold: str, category: int) -> float:
    if category == 1:
        preds = [p.strip() for p in pred.split(",") if p.strip()] or [pred]
        golds = [g.strip() for g in gold.split(",") if g.strip()]
        if len(golds) <= 1:
            return locomo_f1_single(pred, gold)
        return sum(max(locomo_f1_single(p, g) for p in preds) for g in golds) / len(golds)
    return locomo_f1_single(pred, gold)


def is_abstention_response(resp: str, adv_trap: str | None = None) -> bool:
    low = resp.strip().lower()
    cues = [
        "unanswerable",
        "not mentioned",
        "no mention",
        "does not mention",
        "do not mention",
        "didn't mention",
        "cannot be determined",
        "not provided",
        "no information",
        "never mentioned",
        "false premise",
        "not stated",
        "unknown from",
    ]
    abstained = any(c in low for c in cues)
    if not abstained:
        return False
    if adv_trap:
        trap_norm = " ".join(locomo_normalize(adv_trap))
        resp_norm = " ".join(locomo_normalize(resp))
        # Ensure it didn't affirm the adversarial trap entity without negating
        if trap_norm and trap_norm in resp_norm and "not" not in low and "unanswerable" not in low:
            return False
    return True


# ---------------------------------------------------------------------------
# Gemini `v1beta` Client (`x-goog-api-key`, `thought`-part filtering, retry)
# ---------------------------------------------------------------------------


def load_gemini_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    p = Path.home() / ".config" / "hadron" / "env"
    if p.is_file():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("GEMINI_API_KEY not found in env or ~/.config/hadron/env")


def call_gemini(
    api_key: str,
    model: str,
    system: str,
    prompt: str,
    max_tokens: int = 256,
    pace_fn=None,
    on_429=None,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    body_bytes = json.dumps(payload).encode("utf-8")

    for attempt in range(7):
        if pace_fn is not None:
            pace_fn()
        req = urllib.request.Request(
            url,
            data=body_bytes,
            headers={
                "content-type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                cands = data.get("candidates") or []
                if not cands:
                    return "UNANSWERABLE"
                parts = (cands[0].get("content") or {}).get("parts") or []
                texts = [p["text"] for p in parts if not p.get("thought") and "text" in p]
                out = "".join(texts).strip()
                return out if out else "UNANSWERABLE"
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            if e.code == 400 and "thinkingConfig" in err_body and "thinkingConfig" in payload["generationConfig"]:
                del payload["generationConfig"]["thinkingConfig"]
                payload["generationConfig"]["maxOutputTokens"] = max(max_tokens, 1024)
                body_bytes = json.dumps(payload).encode("utf-8")
                continue
            if e.code in (429, 500, 502, 503, 504):
                if e.code == 429 and on_429 is not None:
                    on_429()
                wait = min(45.0, (2.0 ** attempt) + random.uniform(0.5, 2.0))
                time.sleep(wait)
                continue
            raise RuntimeError(f"Gemini HTTP {e.code}: {err_body[:200]}") from e
        except Exception:
            if attempt < 6:
                time.sleep(min(20.0, (1.5 ** attempt)))
                continue
            raise
    return "UNANSWERABLE"


# ---------------------------------------------------------------------------
# Official Reader & Per-Type Judge Prompts (`LoCoMo` + `LongMemEval-S`)
# ---------------------------------------------------------------------------

LOCOMO_READER_SYS = (
    "You are evaluating long-term conversational memory. Answer the question concisely "
    "(a short phrase, exact date, number, or comma-separated items—no extra explanation) "
    "using ONLY the provided conversation memories. Pay close attention to session dates when "
    "converting relative dates (e.g., 'yesterday', 'last week'). If the provided memories do NOT "
    "contain the answer or the question assumes something that never happened in the memories, "
    "respond with exactly: UNANSWERABLE"
)

LME_READER_SYS = (
    "You are a helpful personal AI assistant answering the user's question based ONLY on the "
    "retrieved past chat sessions and the Current Date. Pay close attention to session timestamps, "
    "chronological updates (preferring the most recent update when facts changed over time), and "
    "date arithmetic. Answer concisely and directly. If the retrieved sessions do not contain the "
    "information needed to answer, explicitly state UNANSWERABLE (that the information was not mentioned)."
)


def build_lme_judge_prompt(qtype: str, is_abs: bool, question: str, gold: str, pred: str) -> str:
    if is_abs:
        return (
            "I will give you an unanswerable question, an explanation of what information is missing, "
            "and a response from a model. Please answer yes if the model correctly identifies the question "
            "as unanswerable or states that the requested information was not mentioned in past chats. "
            "Answer no if the model hallucinates or guesses a specific factual answer.\n\n"
            f"Question: {question}\nMissing Info Note: {gold}\nModel Response: {pred}\n\n"
            "Is the model response a valid abstention? Answer yes or no only."
        )
    if qtype == "temporal-reasoning":
        return (
            "I will give you a temporal reasoning question, the ground-truth answer, and a model response. "
            "Please answer yes if the response contains the correct answer or equivalent date/duration. "
            "Do not penalize off-by-one (+/- 1 day, week, or month) errors caused by inclusive vs. exclusive "
            "date counting or timezone boundaries. Answer yes or no only.\n\n"
            f"Question: {question}\nGround Truth: {gold}\nModel Response: {pred}\n\n"
            "Answer yes or no only."
        )
    if qtype == "knowledge-update":
        return (
            "I will give you a knowledge-update question, the latest ground-truth answer, and a model response. "
            "If the model response provides the updated ground-truth answer (either alone or while also noting "
            "the previous outdated state), answer yes. If it only gives the outdated value or misses the update, "
            "answer no.\n\n"
            f"Question: {question}\nUpdated Ground Truth: {gold}\nModel Response: {pred}\n\n"
            "Answer yes or no only."
        )
    if qtype == "single-session-preference":
        return (
            "I will give you a user question, a rubric describing the user's personal preference from an earlier "
            "session, and a model response. Answer yes if the model response satisfies the user's preference rubric; "
            "otherwise answer no.\n\n"
            f"Question: {question}\nPreference Rubric: {gold}\nModel Response: {pred}\n\n"
            "Answer yes or no only."
        )
    return (
        "I will give you a question, the ground-truth answer, and a model response. "
        "Please answer yes if the model response contains the correct answer or a semantically equivalent "
        "answer without contradicting it; otherwise answer no.\n\n"
        f"Question: {question}\nGround Truth: {gold}\nModel Response: {pred}\n\n"
        "Answer yes or no only."
    )


def paired_bootstrap_mean(vals: list[float], refs: list[float], iters: int = 10_000, seed: int = 42) -> dict:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci95": [0.0, 0.0], "delta_vs_hybrid": 0.0, "delta_ci95": [0.0, 0.0]}
    rng = random.Random(seed)
    m_val = sum(vals) / n
    m_ref = sum(refs) / n
    b_m = []
    b_d = []
    for _ in range(iters):
        sv = 0.0
        sd = 0.0
        for _ in range(n):
            k = rng.randrange(n)
            sv += vals[k]
            sd += vals[k] - refs[k]
        b_m.append(sv / n)
        b_d.append(sd / n)
    b_m.sort()
    b_d.sort()
    lo = int(iters * 0.025)
    hi = int(iters * 0.975)
    return {
        "n": n,
        "mean": m_val,
        "ci95": [b_m[lo], b_m[hi]],
        "delta_vs_hybrid": m_val - m_ref,
        "delta_ci95": [b_d[lo], b_d[hi]],
    }


def select_stratified_locomo(items: list[dict], per_cat_cap: int | None) -> list[dict]:
    if per_cat_cap is None:
        return items
    by_cat: dict[int, list[dict]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    for x in items:
        by_cat[int(x["category"])].append(x)
    selected = []
    rng = random.Random(20261228)
    for c in [1, 2, 3, 4, 5]:
        pool = by_cat[c]
        if len(pool) <= per_cat_cap:
            selected.extend(pool)
        else:
            # Uniform stride across all 10 conversations so every persona dialogue is represented equally
            step = len(pool) / per_cat_cap
            idxs = [int(i * step) for i in range(per_cat_cap)]
            _ = rng
            selected.extend(pool[i] for i in idxs)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-helium")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=150.0, help="Max outbound Gemini requests per minute across all workers")
    ap.add_argument(
        "--locomo-per-cat",
        type=int,
        default=100,
        help="Stratified questions per LoCoMo category (default 100 -> ~496 across Cat 1..5; 0 = all 1,986)",
    )
    args = ap.parse_args()

    api_key = load_gemini_key()
    print(f"=== STUDY-S2 Stage 2: Reader & Judge QA Runner (model={args.model}, key_loaded=True, workers={args.workers}, rpm={args.rpm}) ===", flush=True)

    raw = json.loads(CTX_PATH.read_text())
    loc_all = raw["locomo"]
    lme_all = raw["longmemeval_s"]

    # Map conv_idx -> full conversation text
    full_conv_by_idx: dict[int, str] = {}
    for x in loc_all:
        if x.get("full_conversation_turns"):
            full_conv_by_idx[int(x["conv_idx"])] = "\n".join(x["full_conversation_turns"])

    per_cat = None if args.locomo_per_cat <= 0 else args.locomo_per_cat
    loc_eval = select_stratified_locomo(loc_all, per_cat)
    print(f"  LoCoMo items selected: {len(loc_eval)} (across all 10 conversations, Cat 1..5)")
    print(f"  LongMemEval-S items  : {len(lme_all)} (all 500 isolated histories)")

    cache: dict[str, str] = {}
    if CKPT_PATH.is_file():
        try:
            cache = json.loads(CKPT_PATH.read_text())
            print(f"  Loaded {len(cache)} cached reader/judge responses from {CKPT_PATH}")
        except Exception:
            cache = {}

    lock = threading.Lock()
    pace_lock = threading.Lock()
    min_interval = 60.0 / max(1.0, float(args.rpm))
    next_slot = [time.monotonic()]
    new_calls = [0]
    count_429 = [0]

    def pace_outbound() -> None:
        with pace_lock:
            now = time.monotonic()
            wait = next_slot[0] - now
            if wait > 0:
                next_slot[0] += min_interval
            else:
                next_slot[0] = now + min_interval
                wait = 0.0
        if wait > 0:
            time.sleep(wait)

    def note_429() -> None:
        with pace_lock:
            count_429[0] += 1
            # Back off global queue slightly on any 429 so we stop hitting rate limit
            next_slot[0] = max(next_slot[0], time.monotonic()) + max(2.0, min_interval * 4.0)

    def cached_llm(kind_prefix: str, sys_prompt: str, user_prompt: str, max_tok: int = 160) -> str:
        digest = hashlib.sha256(f"{args.model}|{kind_prefix}|{sys_prompt}|{user_prompt}".encode("utf-8")).hexdigest()[:28]
        with lock:
            if digest in cache:
                return cache[digest]
        ans = call_gemini(
            api_key,
            args.model,
            sys_prompt,
            user_prompt,
            max_tokens=max_tok,
            pace_fn=pace_outbound,
            on_429=note_429,
        )
        with lock:
            cache[digest] = ans
            new_calls[0] += 1
            if new_calls[0] % 100 == 0:
                tmp = CKPT_PATH.with_suffix(".tmp")
                tmp.write_text(json.dumps(cache))
                tmp.replace(CKPT_PATH)
                print(
                    f"    [checkpoint] {new_calls[0]} new Gemini calls saved "
                    f"(cache_total={len(cache)}, http_429={count_429[0]})...",
                    flush=True,
                )
        return ans

    # 1. Run LoCoMo Reader across 6 arms (`no_context`, `flat_vec0`, `hybrid_rrf`, `graph_ppr`, `cerebro_full`, `full_context`)
    loc_arms = ["no_context", "flat_vec0", "hybrid_rrf", "graph_ppr", "cerebro_full", "full_context"]
    loc_preds: dict[tuple[int, int, str], str] = {}

    t0 = time.time()
    print("  [1/3] Running LoCoMo Reader responses...")

    def eval_loc_one(item: dict, arm: str) -> tuple[int, int, str, str]:
        c_i = int(item["conv_idx"])
        q_i = int(item["q_idx"])
        if arm == "no_context":
            ctx = "(No conversation memories retrieved.)"
        elif arm == "full_context":
            ctx = full_conv_by_idx[c_i]
        else:
            ctx = item["contexts"][arm]
        u_prompt = f"Conversation Memories:\n{ctx}\n\nQuestion: {item['question']}\nConcise Answer:"
        pred = cached_llm("loc_read", LOCOMO_READER_SYS, u_prompt, max_tok=96)
        return (c_i, q_i, arm, pred)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_loc_one, it, arm) for it in loc_eval for arm in loc_arms]
        for f in as_completed(futs):
            c_i, q_i, arm, pred = f.result()
            loc_preds[(c_i, q_i, arm)] = pred

    CKPT_PATH.write_text(json.dumps(cache))
    print(f"  [LoCoMo Reader] done in {time.time() - t0:.1f}s (new_calls={new_calls[0]})")

    # Also run Semantic Binary Judge on LoCoMo Cat 1-4 so we report BOTH Official PorterStemmer F1 AND Judge Acc!
    print("  [2/3] Running LoCoMo Cat 1-4 Binary Semantic Judge...")
    loc_judge: dict[tuple[int, int, str], float] = {}

    def judge_loc_one(item: dict, arm: str) -> tuple[int, int, str, float]:
        c_i = int(item["conv_idx"])
        q_i = int(item["q_idx"])
        pred = loc_preds[(c_i, q_i, arm)]
        if pred.strip().upper().startswith("UNANSWERABLE"):
            return (c_i, q_i, arm, 0.0)
        gold = str(item.get("answer") or "")
        if locomo_f1_official(pred, gold, int(item["category"])) >= 0.85:
            return (c_i, q_i, arm, 1.0)
        jp = (
            "Given a question about a multi-session conversation, the reference answer, and a model prediction, "
            "answer yes if the model prediction captures the same factual answer (allowing equivalent date formats "
            "or synonyms); otherwise answer no.\n\n"
            f"Question: {item['question']}\nReference Answer: {gold}\nModel Prediction: {pred}\n\n"
            "Answer yes or no only."
        )
        verdict = cached_llm("loc_judge", "You are a strict factual QA judge. Reply yes or no.", jp, max_tok=16)
        ok = 1.0 if verdict.strip().lower().startswith("yes") else 0.0
        return (c_i, q_i, arm, ok)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(judge_loc_one, it, arm)
            for it in loc_eval
            if int(it["category"]) <= 4
            for arm in loc_arms
        ]
        for f in as_completed(futs):
            c_i, q_i, arm, ok = f.result()
            loc_judge[(c_i, q_i, arm)] = ok

    CKPT_PATH.write_text(json.dumps(cache))

    # 2. Run LongMemEval-S Reader + Official Per-Type Rubric Judge across all 500 histories!
    print("  [3/3] Running LongMemEval-S Reader & Official Type-Specific Rubric Judge across all 500 histories...")
    lme_arms = ["no_context", "flat_vec0", "hybrid_rrf", "graph_ppr", "cerebro_full"]
    lme_scores: dict[tuple[int, str], float] = {}

    def eval_and_judge_lme(item: dict, arm: str) -> tuple[int, str, float]:
        q_i = int(item["q_idx"])
        is_abs = bool(item["is_abstention"])
        qtype = item["question_type"]
        ctx = "(No past chat sessions retrieved.)" if arm == "no_context" else item["contexts"][arm]
        u_prompt = (
            f"Current Date: {item['question_date']}\n\n"
            f"Retrieved Past Chat Sessions:\n{ctx}\n\n"
            f"User Question: {item['question']}\nAnswer:"
        )
        pred = cached_llm("lme_read", LME_READER_SYS, u_prompt, max_tok=192)
        if arm == "no_context" and not is_abs and is_abstention_response(pred):
            return (q_i, arm, 0.0)
        if is_abs and is_abstention_response(pred):
            return (q_i, arm, 1.0)
        jp = build_lme_judge_prompt(qtype, is_abs, item["question"], str(item["answer"]), pred)
        verdict = cached_llm("lme_judge", "You are the official LongMemEval evaluation judge. Reply yes or no.", jp, max_tok=16)
        ok = 1.0 if verdict.strip().lower().startswith("yes") else 0.0
        return (q_i, arm, ok)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_and_judge_lme, it, arm) for it in lme_all for arm in lme_arms]
        for f in as_completed(futs):
            q_i, arm, ok = f.result()
            lme_scores[(q_i, arm)] = ok

    CKPT_PATH.write_text(json.dumps(cache))

    # Aggregate LoCoMo QA Table (Cat 1..4 PorterStemmer F1 + Judge Acc + separate Cat 5 Abstain Acc)
    loc_cat14 = [it for it in loc_eval if int(it["category"]) <= 4]
    loc_cat5 = [it for it in loc_eval if int(it["category"]) == 5]

    hyb_f1_ref = [
        locomo_f1_official(loc_preds[(int(it["conv_idx"]), int(it["q_idx"]), "hybrid_rrf")], str(it.get("answer") or ""), int(it["category"]))
        for it in loc_cat14
    ]
    hyb_j_ref = [loc_judge[(int(it["conv_idx"]), int(it["q_idx"]), "hybrid_rrf")] for it in loc_cat14]

    loc_qa_summary = {}
    for arm in loc_arms:
        f1_all = [
            locomo_f1_official(loc_preds[(int(it["conv_idx"]), int(it["q_idx"]), arm)], str(it.get("answer") or ""), int(it["category"]))
            for it in loc_cat14
        ]
        j_all = [loc_judge[(int(it["conv_idx"]), int(it["q_idx"]), arm)] for it in loc_cat14]
        by_cat = {}
        for cid, cname in [(1, "cat1_multihop"), (2, "cat2_temporal"), (3, "cat3_opendomain"), (4, "cat4_singlehop")]:
            sub_items = [it for it in loc_cat14 if int(it["category"]) == cid]
            sf1 = [
                locomo_f1_official(loc_preds[(int(it["conv_idx"]), int(it["q_idx"]), arm)], str(it.get("answer") or ""), cid)
                for it in sub_items
            ]
            sj = [loc_judge[(int(it["conv_idx"]), int(it["q_idx"]), arm)] for it in sub_items]
            by_cat[cname] = {
                "n": len(sub_items),
                "porter_f1": sum(sf1) / max(1, len(sf1)),
                "judge_acc": sum(sj) / max(1, len(sj)),
            }

        cat5_abstain = []
        for it in loc_cat5:
            pred = loc_preds[(int(it["conv_idx"]), int(it["q_idx"]), arm)]
            if it.get("answer") == "No" and pred.strip().lower().startswith("no"):
                cat5_abstain.append(1.0)
            else:
                cat5_abstain.append(1.0 if is_abstention_response(pred, it.get("adversarial_answer")) else 0.0)

        loc_qa_summary[arm] = {
            "cat1_to_4_porter_f1": paired_bootstrap_mean(f1_all, hyb_f1_ref, seed=101),
            "cat1_to_4_judge_acc": paired_bootstrap_mean(j_all, hyb_j_ref, seed=102),
            "by_category": by_cat,
            "cat5_adversarial_abstain_acc": {
                "n": len(cat5_abstain),
                "acc": sum(cat5_abstain) / max(1, len(cat5_abstain)),
            },
        }

    # Aggregate LongMemEval-S QA Table (470 answerable stratified by type + separate 30 _abs Abstention Acc)
    lme_ans_items = [it for it in lme_all if not it["is_abstention"]]
    lme_abs_items = [it for it in lme_all if it["is_abstention"]]
    lme_hyb_ref = [lme_scores[(int(it["q_idx"]), "hybrid_rrf")] for it in lme_ans_items]

    lme_qa_summary = {}
    for arm in lme_arms:
        ans_vals = [lme_scores[(int(it["q_idx"]), arm)] for it in lme_ans_items]
        abs_vals = [lme_scores[(int(it["q_idx"]), arm)] for it in lme_abs_items]
        by_qt = {}
        for qt in [
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
            "multi-session",
            "temporal-reasoning",
            "knowledge-update",
        ]:
            sub = [lme_scores[(int(it["q_idx"]), arm)] for it in lme_ans_items if it["question_type"] == qt]
            by_qt[qt] = {"n": len(sub), "judge_acc": sum(sub) / max(1, len(sub))}

        # Official LongMemEval task-averaged accuracy (mean of the 6 task averages)
        task_avg = sum(v["judge_acc"] for v in by_qt.values()) / 6.0

        lme_qa_summary[arm] = {
            "overall_470_answerable": paired_bootstrap_mean(ans_vals, lme_hyb_ref, seed=202),
            "task_averaged_acc_6types": task_avg,
            "by_question_type": by_qt,
            "abstention_30_acc": {
                "n": len(abs_vals),
                "acc": sum(abs_vals) / max(1, len(abs_vals)),
            },
        }

    base_ir = json.loads(IR_RES_PATH.read_text()) if IR_RES_PATH.is_file() else {}
    merged = dict(base_ir)
    merged["reader_judge_evaluation"] = {
        "reader_and_judge_model": args.model,
        "locomo_token_budget": 2000,
        "longmemeval_s_token_budget": 2500,
        "locomo_qa": loc_qa_summary,
        "longmemeval_s_qa": lme_qa_summary,
    }
    OUT_PATH.write_text(json.dumps(merged, indent=2) + "\n")

    print(f"\n=== Saved Complete Exp A & Exp B Artifact -> {OUT_PATH} ===")
    print("\n--- LoCoMo Reader-Normalized QA Summary ---")
    for arm in loc_arms:
        s = loc_qa_summary[arm]
        print(
            f"  {arm:16s} | Cat1-4 F1={s['cat1_to_4_porter_f1']['mean']*100:5.2f}% "
            f"| Judge={s['cat1_to_4_judge_acc']['mean']*100:5.2f}% "
            f"| MultiHop={s['by_category']['cat1_multihop']['judge_acc']*100:5.1f}% "
            f"| Temporal={s['by_category']['cat2_temporal']['judge_acc']*100:5.1f}% "
            f"| Cat5 Abstain={s['cat5_adversarial_abstain_acc']['acc']*100:5.1f}%"
        )
    print("\n--- LongMemEval-S (500 Histories) Official Rubric Judge Summary ---")
    for arm in lme_arms:
        s = lme_qa_summary[arm]
        b = s["by_question_type"]
        print(
            f"  {arm:16s} | Overall(470)={s['overall_470_answerable']['mean']*100:5.2f}% "
            f"| TaskAvg={s['task_averaged_acc_6types']*100:5.2f}% "
            f"| Update={b['knowledge-update']['judge_acc']*100:5.1f}% "
            f"| Temporal={b['temporal-reasoning']['judge_acc']*100:5.1f}% "
            f"| MultiSess={b['multi-session']['judge_acc']*100:5.1f}% "
            f"| Abstain(30)={s['abstention_30_acc']['acc']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
