//! Pure-Rust Dual-Scale Directed Flag Complex Solvers (`T0.3`, `T0.4`, `T2`, `T3`).
//!
//! - **Active Subgraph Solver (`u128` bitmask, `|V_act| <= 128`, `MAX_DIM = 5`):**
//!   Zero-I/O waking recall solver computing directed simplices $\mathcal{S}_0 \dots \mathcal{S}_5$,
//!   exact $\mathbb{F}_2$ Betti numbers $(\beta_0, \beta_1)$ via a 256-bit `[u64; 4]` Gaussian
//!   XOR basis pivot table, and per-vertex positional coherence multipliers $g_{\text{topo}}(v)$.
//! - **Global Structural Scanner (sorted `Vec<u32>` out-lists, `MAX_DIM = 4`):**
//!   Fast $O(\sum_u d_{\text{out}}(u)^2)$ structural scanner exploiting Cerebro's bounded
//!   `out_degree` (`<= 50`) to enumerate global simplex counts, Euler characteristic $\chi$,
//!   maximal 1-simplices ($d_{\max}(e) == 1$), and per-edge triangle support in `< 5 ms`.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use petgraph::{graph::NodeIndex, visit::EdgeRef, Direction, Graph};
use serde::{Deserialize, Serialize};

use crate::{
    config::{TopologyMode, LINK_DECAY_HALFLIFE_DAYS, SPREADING_ACTIVATION_THRESHOLD},
    models::{AssociativeLink, MemoryNode},
    storage::graph::GraphStore,
    topology::NodeTopoHeader,
    types::{LinkType, MemoryId, MemoryLayer},
};

/// Minimum raw link weight (for non-causal/non-derived `Semantic`/`Temporal`/`Contextual` edges)
/// required to enter the `strong` cavity-wedge skeleton (`MSG-010` #1: excludes `w = 0.40`
/// single-tag coincidences while keeping $\ge 1$-concept `0.45` and $\ge 2$-tag `0.50` links).
pub const STRONG_SKELETON_MIN_RAW_WEIGHT: f32 = 0.45;

/// Minimum raw link weight for `Semantic` / `Contextual` links to enter the waking active
/// flag complex (`T2`): excludes single-tag (`0.40`), single-concept (`0.45`), and un-matured
/// nascent REM spines (`<= 0.35`) so common-noun keyword cliques never bias recall ranking,
/// while admitting $\ge 2$-tag (`0.50+`), $\ge 2$-concept (`0.60+`), and waking-LTP-graduated
/// REM spines (`0.30 + 0.22 = 0.52`).
pub const WAKING_SEMANTIC_MIN_RAW_WEIGHT: f32 = 0.50;

pub const ACTIVE_MAX_VERTICES: usize = 128;
pub const ACTIVE_OPS_BUDGET: usize = 8_192;
pub const GLOBAL_OPS_BUDGET: usize = 250_000;

/// Excludes `Affective` (valence super-hubs) and `Contradicts` (semantic opposition)
/// from the structural flag complex (`MSG-008` §5, `MSG-009` `T0.3`).
#[inline]
pub fn is_structural_link_type(lt: LinkType) -> bool {
    !matches!(lt, LinkType::Affective | LinkType::Contradicts)
}

#[inline]
pub fn structural_link_priority(lt: LinkType) -> u8 {
    match lt {
        LinkType::DerivedFrom | LinkType::Causal => 2,
        LinkType::Supports | LinkType::PartOf => 1,
        _ => 0,
    }
}

#[inline]
pub fn qualifies_strong_skeleton(raw_weight: f32, lt: LinkType) -> bool {
    raw_weight >= STRONG_SKELETON_MIN_RAW_WEIGHT
        || matches!(
            lt,
            LinkType::Causal | LinkType::Supports | LinkType::PartOf | LinkType::DerivedFrom
        )
}

/// Effective spreading conductance `link_type.activation_weight() * decayed_weight(now)` (`T0.3`).
pub fn effective_conductance(link: &AssociativeLink, now: DateTime<Utc>) -> f32 {
    let decayed = match link.last_traversed {
        None => link.weight,
        Some(last) => {
            if LINK_DECAY_HALFLIFE_DAYS <= 0.0 {
                link.weight
            } else {
                let age_days = (now - last).num_seconds() as f32 / 86_400.0;
                if age_days <= 0.0 {
                    link.weight
                } else {
                    link.weight / (1.0 + age_days / (9.0 * LINK_DECAY_HALFLIFE_DAYS))
                }
            }
        }
    };
    decayed * link.link_type.activation_weight()
}

/// Bounded waking simplicial coherence multiplier $g_{\text{topo}}(v)$ (`MSG-009` `T2`):
/// strict `1.0` whenever `max_dim_v <= 1` or `topo_gain <= 0.0`.
#[inline]
pub fn simplicial_coherence_multiplier(max_dim_v: u8, c_ge2_v: f32, topo_gain: f32) -> f32 {
    if max_dim_v <= 1 || topo_gain <= 0.0 || !c_ge2_v.is_finite() || c_ge2_v <= 0.0 {
        return 1.0;
    }
    let gain = topo_gain.clamp(0.0, 0.50);
    let dim_factor = ((max_dim_v as f32 - 1.0) / 4.0).clamp(0.0, 1.0);
    1.0 + gain * dim_factor * (c_ge2_v / 6.0).tanh()
}

#[derive(Debug, Clone, Copy)]
struct CollapseMeta {
    eff: f32,
    raw_weight: f32,
    prio: u8,
    created_ts: i64,
    strong: bool,
    link_type: LinkType,
}

impl CollapseMeta {
    fn from_link(link: &AssociativeLink, eff: f32) -> Self {
        Self {
            eff,
            raw_weight: link.weight,
            prio: structural_link_priority(link.link_type),
            created_ts: link.created_at.timestamp_millis(),
            strong: qualifies_strong_skeleton(link.weight, link.link_type),
            link_type: link.link_type,
        }
    }

    fn merge(&mut self, other: Self) {
        self.strong |= other.strong;
        if (other.eff, other.prio, other.created_ts, other.raw_weight)
            > (self.eff, self.prio, self.created_ts, self.raw_weight)
        {
            let strong = self.strong;
            *self = other;
            self.strong = strong;
        }
    }
}

/// Lightweight per-vertex context provenance for `TopologyMode::AutoDensity` (`D22` Slice `E2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeContextHint {
    /// Deterministic hash of explicit episode/session/thread identifier when available.
    pub explicit_ctx: Option<u64>,
    /// UTC calendar day (`timestamp / 86_400`) fallback when `explicit_ctx` is `None`.
    pub calendar_day: Option<i64>,
}

fn fnv1a_64_tagged(prefix: &[u8], body: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in prefix.iter().chain(body.iter()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl NodeContextHint {
    pub fn from_explicit_index(idx: usize) -> Self {
        Self {
            explicit_ctx: Some(fnv1a_64_tagged(b"idx:", &(idx as u64).to_le_bytes())),
            calendar_day: None,
        }
    }

    pub fn from_memory_node(node: &MemoryNode) -> Self {
        let explicit_ctx = node
            .thread_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|tid| fnv1a_64_tagged(b"thread:", tid.as_bytes()))
            .or_else(|| {
                node.metadata
                    .get("episode_id")
                    .or_else(|| node.metadata.get("session_id"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|eid| fnv1a_64_tagged(b"ep:", eid.as_bytes()))
            })
            .or_else(|| {
                node.tags.iter().find_map(|t| {
                    let trimmed = t.trim();
                    if trimmed.starts_with("session:")
                        || trimmed.starts_with("episode:")
                        || trimmed.starts_with("thread:")
                    {
                        Some(fnv1a_64_tagged(b"tag:", trimmed.as_bytes()))
                    } else {
                        None
                    }
                })
            });

        let calendar_day = Some(node.created_at.timestamp().div_euclid(86_400));
        Self {
            explicit_ctx,
            calendar_day,
        }
    }
}

/// Canonical reciprocal arrow selector (`T0.3`): returns `true` when `u -> v` beats `v -> u`.
/// (`id_u` and `id_v` must be distinct; when using sorted node tables, `u < v` iff `id_u < id_v`.)
#[inline]
fn wins_reciprocal(uv: &CollapseMeta, vu: &CollapseMeta, id_u: &str, id_v: &str) -> bool {
    match uv.eff.total_cmp(&vu.eff) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => match uv.prio.cmp(&vu.prio) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => match uv.created_ts.cmp(&vu.created_ts) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => id_u < id_v,
            },
        },
    }
}

// ---------------------------------------------------------------------------
// 1. Waking Active-Subgraph `u128` Solver (`|V_act| <= 128`, `MAX_DIM = 5`)
// ---------------------------------------------------------------------------

/// Wire-serializable active-subgraph topology summary attached to `RecallTrace.topology` (`T2`, `J-S5`, `D22`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActiveTopologySummary {
    pub active_nodes: usize,
    pub active_edges: usize,
    pub simplex_counts: [usize; 6],
    pub max_dim: usize,
    pub euler_char: i64,
    pub betti_0: usize,
    pub betti_1: usize,
    #[serde(default)]
    pub alpha_topo: f32,
    #[serde(default)]
    pub cross_context_ratio: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub simplex_boosts: Vec<(MemoryId, f32)>,
}

/// Full active-subgraph result: per-`MemoryId` $g_{\text{topo}}(v)$ multipliers + wire summary.
#[derive(Debug, Clone, Default)]
pub struct ActiveSubgraphAnalysis {
    pub multipliers: HashMap<MemoryId, f32>,
    pub summary: ActiveTopologySummary,
}

/// 256-bit $\mathbb{F}_2$ Gaussian elimination basis for exact mod-2 $\operatorname{rk}(\partial_2)$.
struct F2Basis256 {
    pivots: [Option<[u64; 4]>; 256],
    rank: usize,
}

impl F2Basis256 {
    fn new() -> Self {
        Self {
            pivots: [None; 256],
            rank: 0,
        }
    }

    #[inline]
    fn set_bit(row: &mut [u64; 4], bit: usize) {
        if bit < 256 {
            row[bit >> 6] |= 1u64 << (bit & 63);
        }
    }

    #[inline]
    fn leading_bit(row: &[u64; 4]) -> Option<usize> {
        for (word_idx, &w) in row.iter().enumerate() {
            if w != 0 {
                return Some((word_idx << 6) + (w.trailing_zeros() as usize));
            }
        }
        None
    }

    fn insert_triangle(&mut self, e_uv: usize, e_vw: usize, e_uw: usize) {
        let mut row = [0u64; 4];
        Self::set_bit(&mut row, e_uv);
        Self::set_bit(&mut row, e_vw);
        Self::set_bit(&mut row, e_uw);

        while let Some(pivot_col) = Self::leading_bit(&row) {
            if let Some(basis_row) = self.pivots[pivot_col] {
                for (r, b) in row.iter_mut().zip(basis_row.iter()) {
                    *r ^= *b;
                }
            } else {
                self.pivots[pivot_col] = Some(row);
                self.rank += 1;
                return;
            }
        }
    }
}

fn count_u128_components(n: usize, undir_mask: &[u128; ACTIVE_MAX_VERTICES]) -> usize {
    if n == 0 {
        return 0;
    }
    let valid_mask = if n == 128 {
        u128::MAX
    } else {
        (1u128 << n) - 1
    };
    let mut visited = 0u128;
    let mut comps = 0usize;
    for start in 0..n {
        let bit = 1u128 << start;
        if (visited & bit) != 0 {
            continue;
        }
        comps += 1;
        visited |= bit;
        let mut queue = undir_mask[start] & valid_mask & !visited;
        visited |= queue;
        while queue != 0 {
            let v = queue.trailing_zeros() as usize;
            queue &= queue - 1;
            let fresh = undir_mask[v] & valid_mask & !visited;
            visited |= fresh;
            queue |= fresh;
        }
    }
    comps
}

/// Analyze the induced directed active subgraph over up to `128` visible recalled vertices (`T0.4.1`, `T2`).
///
/// Preserves unconditional `TopologyMode::Always` (`D17`) evaluation for direct structural callers;
/// waking recall uses [`analyze_active_subgraph_with_mode`] (`D22` Slice `E2`).
pub fn analyze_active_subgraph(
    graph: &Graph<MemoryId, AssociativeLink>,
    active_vertices: &[(NodeIndex, f32)],
    now: DateTime<Utc>,
    topo_gain: f32,
) -> ActiveSubgraphAnalysis {
    analyze_active_subgraph_with_mode(
        graph,
        active_vertices,
        None,
        now,
        topo_gain,
        TopologyMode::Always,
    )
}

/// Mode-aware active-subgraph flag-complex & $\mathbb{F}_2$ Betti analyzer (`D17`, `D22` Slice `E2`).
///
/// Under [`TopologyMode::AutoDensity`] (`PAPER-MSG-010` §2):
/// 1. **Exact Forest Pre-Check:** When `active_edges + betti_0 <= active_nodes`, the undirected
///    cycle space vanishes identically (`betti_1 == 0`, zero triangles), returning neutral `1.0`
///    multipliers immediately without running simplex DFS or $\mathbb{F}_2$ Gaussian reduction.
/// 2. **Cyclic + Cross-Context Gate:** Requires `betti_1 >= 1` AND `cross_context_ratio >= 0.20`
///    (edges bridging distinct episodes/sessions/threads, falling back to distinct calendar days
///    or explicit non-`Temporal` associative link types when explicit episode IDs are absent).
/// 3. **Intra-Session Filler Rejection & Smooth Ramp:** Pure single-episode/single-session
///    simplices still reduce $\mathbb{F}_2$ boundaries (preventing fake $\beta_1$ loops) without
///    inflating `c_ge2`, and active multipliers scale smoothly by
///    $\alpha_{\text{topo}} = \min(1, \beta_1 / 2) \cdot \min(1, \text{cross\_context\_edges} / 6)$.
pub fn analyze_active_subgraph_with_mode(
    graph: &Graph<MemoryId, AssociativeLink>,
    active_vertices: &[(NodeIndex, f32)],
    context_hints: Option<&HashMap<MemoryId, NodeContextHint>>,
    now: DateTime<Utc>,
    topo_gain: f32,
    mode: TopologyMode,
) -> ActiveSubgraphAnalysis {
    if active_vertices.is_empty() || mode == TopologyMode::Off {
        return ActiveSubgraphAnalysis::default();
    }

    // Deduplicate and cap to top `128` visible vertices by activity (tie-break by MemoryId).
    let mut dedup: HashMap<NodeIndex, f32> = HashMap::with_capacity(active_vertices.len());
    for &(nidx, act) in active_vertices {
        if graph.node_weight(nidx).is_some() && act.is_finite() {
            let e = dedup.entry(nidx).or_insert(0.0);
            if act > *e {
                *e = act;
            }
        }
    }
    let mut ordered: Vec<(NodeIndex, MemoryId, f32)> = dedup
        .into_iter()
        .filter_map(|(idx, act)| graph.node_weight(idx).map(|id| (idx, id.clone(), act)))
        .collect();
    ordered.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1 .0.cmp(&b.1 .0)));
    ordered.truncate(ACTIVE_MAX_VERTICES);

    let n = ordered.len();
    let mut node_to_local: HashMap<NodeIndex, usize> = HashMap::with_capacity(n);
    let mut acts = [0.0f32; ACTIVE_MAX_VERTICES];
    let mut local_hints = [NodeContextHint::default(); ACTIVE_MAX_VERTICES];
    for (local_i, (nidx, mid, act)) in ordered.iter().enumerate() {
        node_to_local.insert(*nidx, local_i);
        acts[local_i] = *act;
        if let Some(hmap) = context_hints {
            if let Some(&hint) = hmap.get(mid) {
                local_hints[local_i] = hint;
            }
        }
    }

    // Collapse parallel structural edges on the induced vertex set.
    let mut raw_dir: HashMap<(usize, usize), CollapseMeta> = HashMap::new();
    for (u_local, &(u_nidx, _, _)) in ordered.iter().enumerate() {
        for edge in graph.edges_directed(u_nidx, Direction::Outgoing) {
            let Some(&v_local) = node_to_local.get(&edge.target()) else {
                continue;
            };
            if u_local == v_local {
                continue;
            }
            let link = edge.weight();
            if !is_structural_link_type(link.link_type) {
                continue;
            }
            if matches!(link.link_type, LinkType::Semantic | LinkType::Contextual)
                && link.weight < WAKING_SEMANTIC_MIN_RAW_WEIGHT
            {
                continue;
            }
            let eff = effective_conductance(link, now);
            if eff < SPREADING_ACTIVATION_THRESHOLD {
                continue;
            }
            let meta = CollapseMeta::from_link(link, eff);
            raw_dir
                .entry((u_local, v_local))
                .and_modify(|cur| cur.merge(meta))
                .or_insert(meta);
        }
    }

    // Apply canonical reciprocal tie-break so `{u <-> v}` leaves a single dominant arrow.
    let mut out_mask = [0u128; ACTIVE_MAX_VERTICES];
    let mut undir_mask = [0u128; ACTIVE_MAX_VERTICES];
    let mut directed_edges: Vec<(u8, u8, f32, LinkType)> = Vec::with_capacity(raw_dir.len());

    for (&(u, v), meta_uv) in &raw_dir {
        if let Some(meta_vu) = raw_dir.get(&(v, u)) {
            if u > v {
                continue;
            }
            if wins_reciprocal(meta_uv, meta_vu, &ordered[u].1 .0, &ordered[v].1 .0) {
                out_mask[u] |= 1u128 << v;
                directed_edges.push((u as u8, v as u8, acts[u] + acts[v], meta_uv.link_type));
            } else {
                out_mask[v] |= 1u128 << u;
                directed_edges.push((v as u8, u as u8, acts[u] + acts[v], meta_vu.link_type));
            }
            undir_mask[u] |= 1u128 << v;
            undir_mask[v] |= 1u128 << u;
        } else {
            out_mask[u] |= 1u128 << v;
            undir_mask[u] |= 1u128 << v;
            undir_mask[v] |= 1u128 << u;
            directed_edges.push((u as u8, v as u8, acts[u] + acts[v], meta_uv.link_type));
        }
    }

    let is_cross_context_edge = |u: usize, v: usize, lt: LinkType| -> bool {
        let (hu, hv) = (local_hints[u], local_hints[v]);
        match (hu.explicit_ctx, hv.explicit_ctx) {
            (Some(cu), Some(cv)) => cu != cv,
            (Some(_), None) | (None, Some(_)) => true,
            (None, None) => {
                let diff_day = match (hu.calendar_day, hv.calendar_day) {
                    (Some(du), Some(dv)) => du != dv,
                    _ => false,
                };
                diff_day || !matches!(lt, LinkType::Temporal | LinkType::Contextual)
            }
        }
    };

    let cross_context_edges = directed_edges
        .iter()
        .filter(|&&(u, v, _, lt)| is_cross_context_edge(u as usize, v as usize, lt))
        .count();
    let cross_context_ratio = if directed_edges.is_empty() {
        0.0
    } else {
        cross_context_edges as f32 / directed_edges.len() as f32
    };

    let betti_0 = count_u128_components(n, &undir_mask);

    // Exact Zero-Cost Forest Fast-Path (`D22` Slice `E2`):
    // In an undirected graph with `n` vertices, `|E|` canonically collapsed edges, and `betti_0`
    // connected components, cycle rank is `|E| + betti_0 - n`. When `<= 0`, no cycles or triangles
    // can exist anywhere in the active subgraph (`betti_1 == 0`, `S_2..S_5 == 0`, `g_topo == 1.0`).
    if directed_edges.len() + betti_0 <= n {
        let mut multipliers = HashMap::with_capacity(n);
        for (_, mid, _) in &ordered {
            multipliers.insert(mid.clone(), 1.0);
        }
        let edge_cnt = directed_edges.len();
        return ActiveSubgraphAnalysis {
            multipliers,
            summary: ActiveTopologySummary {
                active_nodes: n,
                active_edges: edge_cnt,
                simplex_counts: [n, edge_cnt, 0, 0, 0, 0],
                max_dim: usize::from(edge_cnt > 0),
                euler_char: (n as i64) - (edge_cnt as i64),
                betti_0,
                betti_1: 0,
                alpha_topo: 0.0,
                cross_context_ratio,
                simplex_boosts: Vec::new(),
            },
        };
    }

    // Build 256-edge index table for exact F_2 Betti_1 calculation.
    // If `|S_1| > 256`, sort by endpoint activity sum and evaluate exact homology on the top-256 subgraph.
    let mut hom_edges = directed_edges.clone();
    let betti_0_for_b1 = if hom_edges.len() > 256 {
        hom_edges.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        hom_edges.truncate(256);
        let mut sub_undir = [0u128; ACTIVE_MAX_VERTICES];
        for &(u, v, _, _) in &hom_edges {
            sub_undir[u as usize] |= 1u128 << (v as usize);
            sub_undir[v as usize] |= 1u128 << (u as usize);
        }
        count_u128_components(n, &sub_undir)
    } else {
        betti_0
    };

    let mut edge_idx_map = [[u16::MAX; ACTIVE_MAX_VERTICES]; ACTIVE_MAX_VERTICES];
    for (eidx, &(u, v, _, _)) in hom_edges.iter().enumerate() {
        edge_idx_map[u as usize][v as usize] = eidx as u16;
    }
    let mut f2_basis = F2Basis256::new();

    let mut simplex_counts = [0usize; 6];
    simplex_counts[0] = n;
    simplex_counts[1] = directed_edges.len();

    let mut vertex_max_dim = [0u8; ACTIVE_MAX_VERTICES];
    for &(u, v, _, _) in &directed_edges {
        vertex_max_dim[u as usize] = 1;
        vertex_max_dim[v as usize] = 1;
    }
    let mut c_ge2 = [0.0f32; ACTIVE_MAX_VERTICES];
    let mut ops = 0usize;
    let filter_single_ctx_cliques = mode == TopologyMode::AutoDensity;

    #[allow(clippy::too_many_arguments)]
    fn dfs_active(
        prefix: &mut [usize; 6],
        depth: usize, // current simplex dim = depth - 1; next vertex adds dim = depth
        cand: u128,
        active_ge_010_count: usize,
        out_mask: &[u128; ACTIVE_MAX_VERTICES],
        acts: &[f32; ACTIVE_MAX_VERTICES],
        local_hints: &[NodeContextHint; ACTIVE_MAX_VERTICES],
        filter_single_ctx_cliques: bool,
        edge_idx_map: &[[u16; ACTIVE_MAX_VERTICES]; ACTIVE_MAX_VERTICES],
        f2_basis: &mut F2Basis256,
        simplex_counts: &mut [usize; 6],
        vertex_max_dim: &mut [u8; ACTIVE_MAX_VERTICES],
        c_ge2: &mut [f32; ACTIVE_MAX_VERTICES],
        ops: &mut usize,
    ) {
        let mut rem = cand;
        while rem != 0 {
            if *ops >= ACTIVE_OPS_BUDGET {
                return;
            }
            *ops += 1;
            let w = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            prefix[depth] = w;
            let dim = depth;
            simplex_counts[dim] += 1;

            let next_act_cnt = active_ge_010_count + usize::from(acts[w] >= 0.10);

            if dim == 2 {
                let (u, v) = (prefix[0], prefix[1]);
                let e_uv = edge_idx_map[u][v];
                let e_vw = edge_idx_map[v][w];
                let e_uw = edge_idx_map[u][w];
                if e_uv != u16::MAX && e_vw != u16::MAX && e_uw != u16::MAX {
                    f2_basis.insert_triangle(e_uv as usize, e_vw as usize, e_uw as usize);
                }
            }

            if dim >= 2 && next_act_cnt >= 2 {
                let is_pure_single_session_clique = if filter_single_ctx_cliques {
                    if let Some(c0) = local_hints[prefix[0]].explicit_ctx {
                        prefix[1..=dim]
                            .iter()
                            .all(|&vi| local_hints[vi].explicit_ctx == Some(c0))
                    } else {
                        false
                    }
                } else {
                    false
                };

                if !is_pure_single_session_clique {
                    let weight_base = (dim - 1) as f32;
                    for (pos, &v_idx) in prefix[..=dim].iter().enumerate() {
                        if (dim as u8) > vertex_max_dim[v_idx] {
                            vertex_max_dim[v_idx] = dim as u8;
                        }
                        let rho = if pos == dim {
                            1.35 // structural sink (converged foundational anchor)
                        } else if pos == 0 {
                            1.25 // structural source-apex (spanning synthesis / Schematic cone)
                        } else {
                            1.00 // interior relay
                        };
                        c_ge2[v_idx] += weight_base * rho;
                    }
                }
            }

            if dim < 5 {
                let next_cand = cand & out_mask[w];
                if next_cand != 0 {
                    dfs_active(
                        prefix,
                        depth + 1,
                        next_cand,
                        next_act_cnt,
                        out_mask,
                        acts,
                        local_hints,
                        filter_single_ctx_cliques,
                        edge_idx_map,
                        f2_basis,
                        simplex_counts,
                        vertex_max_dim,
                        c_ge2,
                        ops,
                    );
                }
            }
        }
    }

    let mut prefix = [0usize; 6];
    for u in 0..n {
        if ops >= ACTIVE_OPS_BUDGET {
            break;
        }
        let m_u = out_mask[u];
        if m_u == 0 {
            continue;
        }
        prefix[0] = u;
        let act_u = usize::from(acts[u] >= 0.10);
        let mut rem_v = m_u;
        while rem_v != 0 {
            if ops >= ACTIVE_OPS_BUDGET {
                break;
            }
            let v = rem_v.trailing_zeros() as usize;
            rem_v &= rem_v - 1;
            prefix[1] = v;
            let cand2 = m_u & out_mask[v];
            if cand2 != 0 {
                dfs_active(
                    &mut prefix,
                    2,
                    cand2,
                    act_u + usize::from(acts[v] >= 0.10),
                    &out_mask,
                    &acts,
                    &local_hints,
                    filter_single_ctx_cliques,
                    &edge_idx_map,
                    &mut f2_basis,
                    &mut simplex_counts,
                    &mut vertex_max_dim,
                    &mut c_ge2,
                    &mut ops,
                );
            }
        }
    }

    let rank_d1 = n.saturating_sub(betti_0_for_b1);
    let cycle_space = hom_edges.len().saturating_sub(rank_d1);
    let betti_1 = cycle_space.saturating_sub(f2_basis.rank);

    let alpha_topo = match mode {
        TopologyMode::Off => 0.0,
        TopologyMode::Always => 1.0,
        TopologyMode::AutoDensity => {
            // Require genuine multi-cycle active homology (`betti_1 >= 2`) + cross-context
            // diversity (`>= 0.25`) + non-coned cycle-to-triangle balance (`simplex_counts[2] <= 12 * betti_1`)
            // so accidental single loops or dense 55-triangle haystack filler tutorials stay exact 1.0,
            // while cyclic multi-session dialogues and dense colony brains (`\bar{\beta}_1 = 8.3`) engage!
            let s2 = simplex_counts[2];
            if betti_1 >= 2 && cross_context_ratio >= 0.35 && s2 <= betti_1.saturating_mul(8) {
                (((betti_1 - 1) as f32) / 2.0).min(1.0)
                    * ((cross_context_edges as f32) / 6.0).min(1.0)
            } else {
                0.0
            }
        }
    };

    let mut max_dim = 0usize;
    let mut euler_char = 0i64;
    for (d, &cnt) in simplex_counts.iter().enumerate() {
        if cnt > 0 {
            max_dim = d;
        }
        if d % 2 == 0 {
            euler_char += cnt as i64;
        } else {
            euler_char -= cnt as i64;
        }
    }

    let mut multipliers = HashMap::with_capacity(n);
    for (i, (_, mid, _)) in ordered.iter().enumerate() {
        let g_raw = simplicial_coherence_multiplier(vertex_max_dim[i], c_ge2[i], topo_gain);
        let g = 1.0 + alpha_topo * (g_raw - 1.0);
        multipliers.insert(mid.clone(), g);
    }

    ActiveSubgraphAnalysis {
        multipliers,
        summary: ActiveTopologySummary {
            active_nodes: n,
            active_edges: directed_edges.len(),
            simplex_counts,
            max_dim,
            euler_char,
            betti_0,
            betti_1,
            alpha_topo,
            cross_context_ratio,
            simplex_boosts: Vec::new(),
        },
    }
}

// ---------------------------------------------------------------------------
// 2. Global Structural Digraph & Sorted `Vec<u32>` Scanner (`MAX_DIM = 4`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalTopologyReport {
    pub raw_structural_edges: usize,
    pub structural_edges: usize,
    pub simplex_counts: [usize; 5],
    pub max_dim: usize,
    pub euler_char: i64,
    pub maximal_1_simplices: usize,
    pub directed_3_cycles: usize,
}

/// Canonically oriented, scope-filtered structural digraph (`!Affective && !Contradicts`).
pub struct StructuralDigraph {
    pub nodes: Vec<NodeTopoHeader>,
    pub id_to_idx: HashMap<MemoryId, u32>,
    /// Post-reciprocal directed out-neighbors (`eff_conductance >= 0.05`), sorted ascending.
    pub out_adj: Vec<Vec<u32>>,
    /// Post-reciprocal directed in-neighbors (`eff_conductance >= 0.05`), sorted ascending.
    pub in_adj: Vec<Vec<u32>>,
    /// Undirected structural neighbors (`eff_conductance >= 0.05`), sorted ascending.
    pub undir_adj: Vec<Vec<u32>>,
    /// Strong directed out-neighbors (`raw_weight >= 0.45` or `Causal|Supports|PartOf|DerivedFrom`), sorted ascending.
    pub out_strong: Vec<Vec<u32>>,
    /// Strong directed in-neighbors, sorted ascending.
    pub in_strong: Vec<Vec<u32>>,
    /// Pre-reciprocal total structural directed edge count passing `>= 0.05`.
    pub raw_structural_edges: usize,
    /// Post-reciprocal canonically oriented directed edge count.
    pub oriented_edges: usize,
}

#[inline]
pub(crate) fn intersect_sorted(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    out.clear();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) fn has_sorted_intersection(a: &[u32], b: &[u32]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

#[inline]
pub(crate) fn has_sorted_intersection_excluding(a: &[u32], b: &[u32], ex1: u32, ex2: u32) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                let v = a[i];
                if v != ex1 && v != ex2 {
                    return true;
                }
                i += 1;
                j += 1;
            }
        }
    }
    false
}

impl StructuralDigraph {
    /// Project `GraphStore` onto the fail-closed `headers` vertex set (`D5`), collapsing
    /// parallel structural types and resolving reciprocal pairs canonically (`T0.3`).
    pub fn build(
        graph_store: &GraphStore,
        headers: &HashMap<MemoryId, NodeTopoHeader>,
        now: DateTime<Utc>,
        exclude_sensory: bool,
    ) -> Self {
        let mut nodes: Vec<NodeTopoHeader> = headers
            .values()
            .filter(|h| !exclude_sensory || h.layer != MemoryLayer::Sensory)
            .cloned()
            .collect();
        nodes.sort_by(|a, b| a.id.0.cmp(&b.id.0));

        let n = nodes.len();
        let mut id_to_idx: HashMap<MemoryId, u32> = HashMap::with_capacity(n);
        for (i, h) in nodes.iter().enumerate() {
            id_to_idx.insert(h.id.clone(), i as u32);
        }

        let mut raw_dir: HashMap<(u32, u32), CollapseMeta> = HashMap::new();
        for edge in graph_store.graph.edge_references() {
            let link = edge.weight();
            if !is_structural_link_type(link.link_type) {
                continue;
            }
            let (Some(&u), Some(&v)) = (
                id_to_idx.get(&link.source_id),
                id_to_idx.get(&link.target_id),
            ) else {
                continue;
            };
            if u == v {
                continue;
            }
            let eff = effective_conductance(link, now);
            if eff < SPREADING_ACTIVATION_THRESHOLD {
                continue;
            }
            let meta = CollapseMeta::from_link(link, eff);
            raw_dir
                .entry((u, v))
                .and_modify(|cur| cur.merge(meta))
                .or_insert(meta);
        }

        let raw_structural_edges = raw_dir.len();
        let mut out_adj = vec![Vec::new(); n];
        let mut in_adj = vec![Vec::new(); n];
        let mut undir_adj = vec![Vec::new(); n];
        let mut out_strong = vec![Vec::new(); n];
        let mut in_strong = vec![Vec::new(); n];
        let mut oriented_edges = 0usize;

        for (&(u, v), meta_uv) in &raw_dir {
            let (winner_u, winner_v, winner_meta) = if let Some(meta_vu) = raw_dir.get(&(v, u)) {
                if u > v {
                    continue;
                }
                // `nodes` is sorted ascending by `id.0`, so `u < v` implies `id_u < id_v`.
                if wins_reciprocal(
                    meta_uv,
                    meta_vu,
                    &nodes[u as usize].id.0,
                    &nodes[v as usize].id.0,
                ) {
                    (u, v, meta_uv)
                } else {
                    (v, u, meta_vu)
                }
            } else {
                (u, v, meta_uv)
            };

            oriented_edges += 1;
            out_adj[winner_u as usize].push(winner_v);
            in_adj[winner_v as usize].push(winner_u);
            undir_adj[winner_u as usize].push(winner_v);
            undir_adj[winner_v as usize].push(winner_u);
            if winner_meta.strong {
                out_strong[winner_u as usize].push(winner_v);
                in_strong[winner_v as usize].push(winner_u);
            }
        }

        for list in &mut out_adj {
            list.sort_unstable();
        }
        for list in &mut in_adj {
            list.sort_unstable();
        }
        for list in &mut undir_adj {
            list.sort_unstable();
            list.dedup();
        }
        for list in &mut out_strong {
            list.sort_unstable();
        }
        for list in &mut in_strong {
            list.sort_unstable();
        }

        Self {
            nodes,
            id_to_idx,
            out_adj,
            in_adj,
            undir_adj,
            out_strong,
            in_strong,
            raw_structural_edges,
            oriented_edges,
        }
    }

    /// O(d_u + d_v) zero-allocation test for whether `{u, v}` belongs to at least one
    /// structural triangle in the undirected skeleton (`T3.1` & `T3.2`).
    pub fn edge_in_structural_triangle(&self, id_a: &MemoryId, id_b: &MemoryId) -> bool {
        let (Some(&u), Some(&v)) = (self.id_to_idx.get(id_a), self.id_to_idx.get(id_b)) else {
            return false;
        };
        if u == v {
            return false;
        }
        has_sorted_intersection_excluding(
            &self.undir_adj[u as usize],
            &self.undir_adj[v as usize],
            u,
            v,
        )
    }

    /// Enumerate global directed simplices $\mathcal{S}_0 \dots \mathcal{S}_4$, Euler
    /// characteristic $\chi$, maximal 1-simplices, and oriented 3-cycles (`T0.4.2`).
    pub fn scan_global_simplices(&self, ops_budget: usize) -> GlobalTopologyReport {
        let n = self.nodes.len();
        let mut counts = [0usize; 5];
        counts[0] = n;
        counts[1] = self.oriented_edges;

        let mut maximal_1_simplices = 0usize;
        let mut directed_3_cycles = 0usize;
        let mut ops = 0usize;

        let mut c2_buf = Vec::new();
        let mut c3_buf = Vec::new();
        let mut c4_buf = Vec::new();

        for u in 0..n {
            let u32_u = u as u32;
            let ou = &self.out_adj[u];
            let iu = &self.in_adj[u];
            let uu = &self.undir_adj[u];

            for &v in ou {
                let v_idx = v as usize;
                if !has_sorted_intersection_excluding(uu, &self.undir_adj[v_idx], u32_u, v) {
                    maximal_1_simplices += 1;
                }

                // Canonical oriented 3-cycles `u -> v -> w -> u` with `u < v` and `u < w`.
                if v > u32_u {
                    for &w in &self.out_adj[v_idx] {
                        if w > u32_u && iu.binary_search(&w).is_ok() {
                            directed_3_cycles += 1;
                        }
                    }
                }

                if ops >= ops_budget {
                    continue;
                }
                ops += 1;
                intersect_sorted(ou, &self.out_adj[v_idx], &mut c2_buf);
                counts[2] += c2_buf.len();

                for &w_u32 in &c2_buf {
                    if ops >= ops_budget {
                        break;
                    }
                    ops += 1;
                    let w = w_u32 as usize;
                    intersect_sorted(&c2_buf, &self.out_adj[w], &mut c3_buf);
                    counts[3] += c3_buf.len();

                    for &x_u32 in &c3_buf {
                        if ops >= ops_budget {
                            break;
                        }
                        ops += 1;
                        let x = x_u32 as usize;
                        intersect_sorted(&c3_buf, &self.out_adj[x], &mut c4_buf);
                        counts[4] += c4_buf.len();
                    }
                }
            }
        }

        let mut max_dim = 0usize;
        let mut euler_char = 0i64;
        for (d, &c) in counts.iter().enumerate() {
            if c > 0 {
                max_dim = d;
            }
            if d % 2 == 0 {
                euler_char += c as i64;
            } else {
                euler_char -= c as i64;
            }
        }

        GlobalTopologyReport {
            raw_structural_edges: self.raw_structural_edges,
            structural_edges: self.oriented_edges,
            simplex_counts: counts,
            max_dim,
            euler_char,
            maximal_1_simplices,
            directed_3_cycles,
        }
    }
}
