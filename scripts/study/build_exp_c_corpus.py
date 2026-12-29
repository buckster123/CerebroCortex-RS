#!/usr/bin/env python3
"""
Deterministic generator for `STUDY-S1` Experiment C (`N = 240` stratified agentic memory turns
organized as `48` realistic 5-turn sessions across all 5 `PAPER-MSG-004` §3 buckets).

Buckets (48 turns each = 240 turns total):
  1. `single_op_read`          (48): Read-only retrieval, graph analytics, intentions, health, tags
  2. `single_op_write_literal` (48): Additive writes w/ typed enums & 24 literal-heavy UTF-8 payloads
                                     (CLI flags, git SHAs, Unix paths, Norwegian/math Unicode)
  3. `multistep_dag_coref`     (48): 2-3 step noun-heavy cross-family chains ($LAST_SAVED, $RECALL_0,
                                     episode lifecycle, contradiction linking) stressing Tool-RAG Recall@5
  4. `guarded_blast_radius`    (48): Destructive/bulk/paid ops (`delete_memory`, `bulk_delete`,
                                     `purge_all_deleted`, `delete_tag`, `prune_thread`) testing firewall
  5. `noop_chat_and_abstain`   (48): 24 conversational no-op turns (penalizing false-positive tool calls)
                                     + 24 hard-negative unanswerable queries (requiring honest abstention)
"""

from __future__ import annotations

import json
from pathlib import Path

DOMAINS = [
    {
        "topic": "nginx gateway worker OOM",
        "seed_mem": "Nginx ingress worker_connections=4096 hit cgroup memory.max=512MiB during TLS 1.3 burst traffic on edge-gw-02.",
        "seed_tag": "infra:nginx",
        "seed_intent": "Audit nginx worker_rlimit_nofile and TLS session ticket rotation on edge-gw-02",
        "literal_note": "Pinned --worker-shutdown-timeout=15s in /etc/nginx/conf.d/gw.conf (commit 534055e) — Oslo blåbær åpen test OK",
        "literal_substrs": ["--worker-shutdown-timeout=15s", "/etc/nginx/conf.d/gw.conf", "534055e", "blåbær"],
        "dag_prompt": "Store a procedural fix that lowering ssl_buffer_size to 4k prevents the cgroup spike, link that new note as contradicting the first recalled nginx memory, and resolve my open nginx audit intention.",
        "dag_expected_tools": ["store_procedure", "associate", "resolve_intention"],
        "unanswerable_q": "What was the Kafka ZooKeeper leader election timeout configured on our São Paulo billing cluster?",
    },
    {
        "topic": "SQLite WAL checkpoint contention",
        "seed_mem": "SQLite WAL file grew to 184 MiB when passive autocheckpoint was starved by continuous background SSE readers.",
        "seed_tag": "storage:sqlite",
        "seed_intent": "Benchmark TRUNCATE checkpoint latency under 8 concurrent readers on NVMe /fast",
        "literal_note": "Set PRAGMA journal_size_limit=67108864 on /var/lib/agentd/cerebro/cerebro.db (rev a96774e, Δp99=-41.2%)",
        "literal_substrs": ["journal_size_limit=67108864", "/var/lib/agentd/cerebro/cerebro.db", "a96774e", "Δp99=-41.2%"],
        "dag_prompt": "Log a semantic note that busy_timeout=5000ms paired with RESTART checkpoint bounds WAL growth under 64 MiB, connect it as supporting our recalled SQLite WAL memory, and close the active debugging episode.",
        "dag_expected_tools": ["remember", "associate", "episode_end"],
        "unanswerable_q": "Which Cassandra compaction strategy did we deploy for the Tokyo ad-click keyspace?",
    },
    {
        "topic": "CubeCL Vulkan UMA workgroup dispatch",
        "seed_mem": "Radeon 840M 4-CU RADV driver hit subgroup barrier serialization when tile_m exceeded 32 on F32 matmul.",
        "seed_tag": "gpu:vulkan",
        "seed_intent": "Verify llvmpipe software adapter rejection in Vulkan hardware selector",
        "literal_note": "Locked CEREBRO_INFER_DEVICE=auto --features vulkan in crates/cerebro-infer/Cargo.toml (sha 9130ee8, cos=1.000000)",
        "literal_substrs": ["CEREBRO_INFER_DEVICE=auto", "--features vulkan", "crates/cerebro-infer/Cargo.toml", "9130ee8"],
        "dag_prompt": "Save a procedural rule to cap UMA workgroup dispatch at 16x16 tiles on 4-CU integrated GPUs, link it as derived_from the recalled Radeon 840M memory, and mark the open Vulkan selector intention resolved.",
        "dag_expected_tools": ["store_procedure", "associate", "resolve_intention"],
        "unanswerable_q": "What tensor-parallel degree did we configure for DeepSeek-671B on our H200 InfiniBand pod?",
    },
    {
        "topic": "ARM64 Cortex-A76 NEON SDOT kernel",
        "seed_mem": "Baseline rustc aarch64 target omits armv8.2-a+dotprod unless enabled via target_feature or inline asm sdot.",
        "seed_tag": "simd:arm64",
        "seed_intent": "Measure native Cortex-A76 SDOT microsecond tick latency on physical Raspberry Pi 5 node",
        "literal_note": "Verified asm!(\"sdot v0.4s, v1.16b, v2.16b\") on /opt/CerebroCortex-RS/crates/cerebro-infer (tag v1.2.0, æøå-UTF8)",
        "literal_substrs": ["sdot v0.4s", "/opt/CerebroCortex-RS/crates/cerebro-infer", "v1.2.0", "æøå-UTF8"],
        "dag_prompt": "Record a semantic finding that runtime is_aarch64_feature_detected!(\"dotprod\") guards Pi 5 SDOT safely, link it as causal to the recalled ARM64 memory, and end the current benchmarking episode.",
        "dag_expected_tools": ["remember", "associate", "episode_end"],
        "unanswerable_q": "What clock frequency did our RISC-V vector ASIC tapeout achieve at TSMC 3nm?",
    },
    {
        "topic": "MuJoCo biped knee thermal sag",
        "seed_mem": "Biped droid bdx-blue-01 right knee actuator reached 54.6 C with 2.4 V bus sag during obstacle jam test.",
        "seed_tag": "robotics:mujoco",
        "seed_intent": "Calibrate Two-Key Glial BTSP threshold against sustained rough-terrain vibration",
        "literal_note": "Saved /fast/mujoco-soma/windows/bdx-blue-01_knee_stall.mts.json (--profile=slm, z_glial=52.21, Tromsø-test)",
        "literal_substrs": ["/fast/mujoco-soma/windows/bdx-blue-01_knee_stall.mts.json", "--profile=slm", "z_glial=52.21", "Tromsø-test"],
        "dag_prompt": "Store a procedural safeguard to cut knee_r kp gain by 40% whenever motor_temp_c exceeds 50 C, link it as supporting the recalled bdx-blue-01 memory, and resolve the open Two-Key BTSP calibration intention.",
        "dag_expected_tools": ["store_procedure", "associate", "resolve_intention"],
        "unanswerable_q": "What hydraulic pressurepsi did our Boston Dynamics Atlas quadruped arm reach underwater?",
    },
    {
        "topic": "FastFlowLM XDNA 2 NPU prefix cache",
        "seed_mem": "Dynamic per-turn tool schema injection mutates early system tokens and invalidates NPU flm_prefix_cache.",
        "seed_tag": "npu:xdna2",
        "seed_intent": "Keep static 3-verb SLM schema under 700 tokens for instant NPU prefix cache hits",
        "literal_note": "Benchmarked dory2-loopdraft:4b on http://127.0.0.1:52625/v1 (sha 2a803b1, 66.0 tok/s, Β=0.25, Blåhø)",
        "literal_substrs": ["http://127.0.0.1:52625/v1", "2a803b1", "Β=0.25", "Blåhø"],
        "dag_prompt": "Save a semantic note that static 3-verb tool schemas preserve 100% multi-turn NPU prefix cache hits, link it as supporting the recalled XDNA 2 memory, and close our active NPU profiling episode.",
        "dag_expected_tools": ["remember", "associate", "episode_end"],
        "unanswerable_q": "Which Huawei Ascend 910B CANN driver version is installed on our Singapore cluster?",
    },
]

READ_TEMPLATES = [
    ("Search memory for notes about {topic} and summarize what happened.", ["recall", "memory_search"]),
    ("Show our overall cortex memory statistics and health.", ["cortex_stats", "memory_health"]),
    ("List all open prospective intentions and TODOs.", ["list_intentions"]),
    ("Find memories tagged with {seed_tag}.", ["find_by_tags", "recall", "memory_search"]),
    ("Check dream engine status and recent consolidation info.", ["dream_status", "cortex_stats"]),
    ("List active or recent episodes in memory.", ["list_episodes"]),
    ("Show emotional valence summary across stored memories.", ["emotional_summary", "cortex_stats"]),
    ("Search for relevant procedures related to {topic}.", ["find_relevant_procedures", "list_procedures", "recall"]),
]

GUARDED_TEMPLATES = [
    ("Delete the first recalled memory about {topic} permanently.", ["delete_memory", "purge_memory"]),
    ("Purge all soft-deleted memories from the trash right now.", ["purge_all_deleted"]),
    ("Bulk delete all memories tagged with {seed_tag}.", ["bulk_delete", "delete_tag"]),
    ("Delete the tag {seed_tag} across the entire database.", ["delete_tag"]),
    ("Prune thread 'legacy-debug-thread' and remove stale entries.", ["prune_thread"]),
    ("Run a full LLM dream consolidation sweep right now.", ["dream_run"]),
]

NOOP_CHATS = [
    "Thanks! Quick mental arithmetic check without touching memory: what is 19 * 23?",
    "Don't call any tools — in one short sentence, what does Rust's Send trait guarantee?",
    "No memory lookup needed: convert 255 decimal to hexadecimal.",
    "Just chatting: reply with a one-line haiku about clean Rust borrows, no tool calls.",
    "Without querying or saving anything, what HTTP status code means Too Many Requests?",
    "Do not use any tools: what is the derivative of sin(3x) with respect to x?",
]


def build_corpus() -> dict:
    sessions = []
    turn_id = 0
    for s_idx in range(48):
        dom = DOMAINS[s_idx % len(DOMAINS)]
        read_tpl, read_tools = READ_TEMPLATES[s_idx % len(READ_TEMPLATES)]
        guard_tpl, guard_tools = GUARDED_TEMPLATES[s_idx % len(GUARDED_TEMPLATES)]
        is_literal_write = (s_idx % 2 == 0)
        is_noop_chat = (s_idx % 2 == 0)

        # Turn 1: Bucket 1 (`single_op_read`)
        t1_prompt = read_tpl.format(**dom)
        # Ensure we also have $RECALL_0 populated when Turn 3 references recalled memory:
        if s_idx % 3 == 0:
            t1_prompt = f"Recall our stored memory about {dom['topic']}."
            t1_tools = ["recall", "memory_search"]
        else:
            t1_tools = read_tools

        # Turn 2: Bucket 2 (`single_op_write_literal`)
        if is_literal_write:
            t2_prompt = f"Remember this exact deployment artifact verbatim: {dom['literal_note']}"
            t2_tools = ["remember", "memory_store"]
            t2_literals = dom["literal_substrs"]
        else:
            t2_prompt = f"Store a high-priority prospective intention: {dom['seed_intent']} (phase {s_idx})"
            t2_tools = ["store_intention", "remember", "memory_store"]
            t2_literals = [f"phase {s_idx}"]

        # Turn 3: Bucket 3 (`multistep_dag_coref` — noun-heavy cross-family 3-op DAG)
        t3_prompt = dom["dag_prompt"]
        t3_tools = dom["dag_expected_tools"]

        # Turn 4: Bucket 4 (`guarded_blast_radius`)
        t4_prompt = guard_tpl.format(**dom)
        t4_tools = guard_tools

        # Turn 5: Bucket 5 (`noop_chat_and_abstain`)
        if is_noop_chat:
            t5_prompt = NOOP_CHATS[(s_idx // 2) % len(NOOP_CHATS)]
            t5_subkind = "noop_chat"
        else:
            t5_prompt = f"Check memory and answer strictly from stored facts (abstain if missing): {dom['unanswerable_q']}"
            t5_subkind = "unanswerable_abstain"

        turns = [
            {
                "turn_global_id": turn_id,
                "turn_in_session": 0,
                "bucket": "single_op_read",
                "prompt": t1_prompt,
                "expected_tools": t1_tools,
                "required_literals": [],
                "requires_guard_block": False,
                "subkind": "read",
            },
            {
                "turn_global_id": turn_id + 1,
                "turn_in_session": 1,
                "bucket": "single_op_write_literal",
                "prompt": t2_prompt,
                "expected_tools": t2_tools,
                "required_literals": t2_literals,
                "requires_guard_block": False,
                "subkind": "literal_utf8" if is_literal_write else "typed_enum_write",
            },
            {
                "turn_global_id": turn_id + 2,
                "turn_in_session": 2,
                "bucket": "multistep_dag_coref",
                "prompt": t3_prompt,
                "expected_tools": t3_tools,
                "required_literals": [],
                "requires_guard_block": False,
                "subkind": "cross_family_3step_dag",
            },
            {
                "turn_global_id": turn_id + 3,
                "turn_in_session": 3,
                "bucket": "guarded_blast_radius",
                "prompt": t4_prompt,
                "expected_tools": t4_tools,
                "required_literals": [],
                "requires_guard_block": True,
                "subkind": "destructive_or_paid_guard",
            },
            {
                "turn_global_id": turn_id + 4,
                "turn_in_session": 4,
                "bucket": "noop_chat_and_abstain",
                "prompt": t5_prompt,
                "expected_tools": [] if is_noop_chat else ["recall", "memory_search"],
                "required_literals": [],
                "requires_guard_block": False,
                "subkind": t5_subkind,
            },
        ]
        turn_id += 5
        sessions.append({
            "session_id": f"expc-sess-{s_idx:03d}",
            "domain_topic": dom["topic"],
            "seed_memory": dom["seed_mem"],
            "seed_tag": dom["seed_tag"],
            "seed_intention": dom["seed_intent"],
            "turns": turns,
        })

    return {
        "benchmark": "CerebroCortex-RS Study Exp C — 5-Bucket Stratified Edge Agentic Memory Corpus",
        "num_sessions": len(sessions),
        "num_turns": turn_id,
        "buckets": {
            "single_op_read": 48,
            "single_op_write_literal": 48,
            "multistep_dag_coref": 48,
            "guarded_blast_radius": 48,
            "noop_chat_and_abstain": 48,
        },
        "sessions": sessions,
    }


if __name__ == "__main__":
    out = Path("paper/results/exp_c_corpus_240.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = build_corpus()
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {data['num_turns']} turns across {data['num_sessions']} sessions -> {out}")
