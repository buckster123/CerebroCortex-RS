//! Unified Unconed $\beta_1$ & $\beta_2$ Cavity Detector (`T0.5`, `MSG-009`..`MSG-011`).
//!
//! Detects genuine topological cavities (unconed 2D Octahedra, 1D Oriented 3-Cycles, and
//! 1D Bipartite Diamonds) using dual-threshold linear target-wedge inversion:
//! - **Candidate wedges (`strong` skeleton):** `raw_weight >= 0.45` or `Causal|Supports|PartOf|DerivedFrom`,
//!   non-`session_note` `Episodic|Semantic` source poles, and non-hub sink targets (`2 <= in_deg <= 32`).
//! - **Chord exclusion & cone check (`full >= 0.05` structural skeleton):** tests both
//!   sink-cones ($\exists t: b \to t$) and source-cones ($\exists s: s \to b$, e.g. `Schematic`
//!   `DerivedFrom` cones!) via `argmin |in_adj[b]|` binary search (`~25-100 ns`).
//! - **One Motif Per `(a1, a2)` Pole Pair (`MSG-011` Guard #2):** emits at most one
//!   highest-dimensional unconed motif per source-pole pair (preferring 2D Octahedra over
//!   1D Diamonds) before greedy vertex-disjoint selection.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::{
    topology::complex::{intersect_sorted, StructuralDigraph},
    types::{MemoryId, MemoryLayer, MemoryType},
};

pub const MAX_TARGET_WEDGE_IN_DEGREE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CavityKind {
    Octahedron2D,
    Cycle3_1D,
    Diamond1D,
}

impl CavityKind {
    #[inline]
    pub fn dim(self) -> u8 {
        match self {
            Self::Octahedron2D => 2,
            Self::Cycle3_1D | Self::Diamond1D => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DetectedCavity {
    pub kind: CavityKind,
    pub dim: u8,
    pub boundary_ids: Vec<MemoryId>,
    /// Opposite unlinked source poles `(newer_id, older_id)` for REM chord closure (`T1.2`).
    pub chord_poles: Option<(MemoryId, MemoryId)>,
    pub jaccard: f32,
    pub mean_salience: f32,
    pub score: f32,
}

/// Sorted `u32` out-neighborhood Jaccard similarity (`MSG-011` Guard #4: `0 / 0 => 0.0`).
pub fn jaccard_out(a_sorted: &[u32], b_sorted: &[u32]) -> f32 {
    if a_sorted.is_empty() && b_sorted.is_empty() {
        return 0.0;
    }
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a_sorted.len() && j < b_sorted.len() {
        match a_sorted[i].cmp(&b_sorted[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = a_sorted.len() + b_sorted.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

/// Fast cone-existence predicate over the **full** structural complex (`T0.5`):
/// - Sink-cone: $\exists t \notin B$ such that $b \to t$ for all $b \in B$.
/// - Source-cone: $\exists s \notin B$ such that $s \to b$ for all $b \in B$
///   (e.g. a `MemoryType::Schematic` node wired via `S --DerivedFrom--> b_i`!).
pub fn is_coned(digraph: &StructuralDigraph, boundary: &[u32]) -> bool {
    if boundary.is_empty() {
        return true;
    }

    // 1. Sink-cone check: intersect `out_adj[b]` (`len <= 47`).
    let mut cur: Vec<u32> = digraph.out_adj[boundary[0] as usize].clone();
    let mut nxt: Vec<u32> = Vec::new();
    for &b in &boundary[1..] {
        if cur.is_empty() {
            break;
        }
        intersect_sorted(&cur, &digraph.out_adj[b as usize], &mut nxt);
        std::mem::swap(&mut cur, &mut nxt);
    }
    if cur.iter().any(|t| !boundary.contains(t)) {
        return true;
    }

    // 2. Source-cone check: pick `b_star = argmin |in_adj[b]|` (`p50 = 2`!)
    //    and test `out_adj[s].binary_search(&b).is_ok()` across `b in B`.
    let Some(&b_star) = boundary
        .iter()
        .min_by_key(|&&b| digraph.in_adj[b as usize].len())
    else {
        return false;
    };
    for &s in &digraph.in_adj[b_star as usize] {
        if boundary.contains(&s) {
            continue;
        }
        let out_s = &digraph.out_adj[s as usize];
        if boundary.iter().all(|b| out_s.binary_search(b).is_ok()) {
            return true;
        }
    }
    false
}

fn has_common_4_neighbor(a: &[u32], b: &[u32], c: &[u32], d: &[u32], exclude: &[u32; 4]) -> bool {
    let mut ab = Vec::new();
    let mut cd = Vec::new();
    let mut abcd = Vec::new();
    intersect_sorted(a, b, &mut ab);
    if ab.is_empty() {
        return false;
    }
    intersect_sorted(c, d, &mut cd);
    if cd.is_empty() {
        return false;
    }
    intersect_sorted(&ab, &cd, &mut abcd);
    abcd.into_iter().any(|x| !exclude.contains(&x))
}

/// Detect unconed $\beta_2$ Octahedra, $\beta_1$ Oriented 3-Cycles, and $\beta_1$ Bipartite
/// Diamonds over non-`Sensory` structural vertices (`T0.5`, `MSG-011` Guards #1, #2, #4).
pub fn detect_unconed_cavities(digraph: &StructuralDigraph) -> Vec<DetectedCavity> {
    let n = digraph.nodes.len();
    if n < 3 {
        return Vec::new();
    }

    let is_non_sensory = |u: u32| digraph.nodes[u as usize].layer != MemoryLayer::Sensory;
    let is_valid_pole = |u: u32| {
        let h = &digraph.nodes[u as usize];
        h.layer != MemoryLayer::Sensory
            && !h.is_session_note
            && matches!(h.memory_type, MemoryType::Episodic | MemoryType::Semantic)
    };

    let mut out_cavities: Vec<DetectedCavity> = Vec::new();

    // Branch A: 1D Oriented 3-Cycles (`a -> b -> c -> a` over `out_strong`, unconed in `full`).
    for a in 0..n {
        let a_u32 = a as u32;
        if !is_non_sensory(a_u32) {
            continue;
        }
        let in_a = &digraph.in_strong[a];
        if in_a.is_empty() {
            continue;
        }
        for &b in &digraph.out_strong[a] {
            if b <= a_u32 || !is_non_sensory(b) {
                continue;
            }
            for &c in &digraph.out_strong[b as usize] {
                if c <= a_u32 || !is_non_sensory(c) {
                    continue;
                }
                if in_a.binary_search(&c).is_ok() {
                    let boundary = [a_u32, b, c];
                    if !is_coned(digraph, &boundary) {
                        let mean_sal = boundary
                            .iter()
                            .map(|&idx| digraph.nodes[idx as usize].salience)
                            .sum::<f32>()
                            / 3.0;
                        out_cavities.push(DetectedCavity {
                            kind: CavityKind::Cycle3_1D,
                            dim: 1,
                            boundary_ids: boundary
                                .iter()
                                .map(|&idx| digraph.nodes[idx as usize].id.clone())
                                .collect(),
                            chord_poles: None,
                            jaccard: 0.0,
                            mean_salience: mean_sal,
                            score: mean_sal,
                        });
                    }
                }
            }
        }
    }

    // Branch B: Linear Target-Wedge Inversion (`2 <= |srcs| <= 32`) for 2D Octahedra & 1D Diamonds.
    let mut pair_targets: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for b in 0..n {
        let b_u32 = b as u32;
        if !is_non_sensory(b_u32) {
            continue;
        }
        let srcs: Vec<u32> = digraph.in_strong[b]
            .iter()
            .copied()
            .filter(|&a| is_valid_pole(a))
            .collect();
        if !(2..=MAX_TARGET_WEDGE_IN_DEGREE).contains(&srcs.len()) {
            continue;
        }
        for (i, &a1) in srcs.iter().enumerate() {
            let ua1 = &digraph.undir_adj[a1 as usize];
            for &a2 in &srcs[(i + 1)..] {
                // `srcs` is already sorted ascending because `in_strong[b]` is sorted.
                if ua1.binary_search(&a2).is_err() {
                    pair_targets.entry((a1, a2)).or_default().push(b_u32);
                }
            }
        }
    }

    let mut full_shared_buf: Vec<u32> = Vec::new();
    for ((a1, a2), mut sh_list) in pair_targets {
        sh_list.sort_unstable();
        sh_list.dedup();
        if sh_list.len() < 2 {
            continue;
        }

        let jacc = jaccard_out(
            &digraph.out_strong[a1 as usize],
            &digraph.out_strong[a2 as usize],
        );
        let h1 = &digraph.nodes[a1 as usize];
        let h2 = &digraph.nodes[a2 as usize];
        let poles = if (h1.created_at, &h1.id.0) >= (h2.created_at, &h2.id.0) {
            (h1.id.clone(), h2.id.clone())
        } else {
            (h2.id.clone(), h1.id.clone())
        };

        intersect_sorted(
            &digraph.out_adj[a1 as usize],
            &digraph.out_adj[a2 as usize],
            &mut full_shared_buf,
        );

        // MSG-011 Guard #2: emit at most ONE highest-dimensional unconed motif per `(a1, a2)` pair!
        let mut best_for_pair: Option<DetectedCavity> = None;

        for (bi1, &b1) in sh_list.iter().enumerate() {
            let ub1 = &digraph.undir_adj[b1 as usize];
            for &b2 in &sh_list[(bi1 + 1)..] {
                if ub1.binary_search(&b2).is_ok() {
                    continue; // filled target chord in full structural graph
                }

                // Directed mediators `m in (N+(a1) ∩ N+(a2)) \ {b1, b2}` with `m -> b1` and `m -> b2` in `full`.
                let meds: Vec<u32> = full_shared_buf
                    .iter()
                    .copied()
                    .filter(|&m| {
                        m != b1
                            && m != b2
                            && is_non_sensory(m)
                            && digraph.out_adj[m as usize].binary_search(&b1).is_ok()
                            && digraph.out_adj[m as usize].binary_search(&b2).is_ok()
                    })
                    .collect();

                if meds.len() >= 2 {
                    // Search for a non-adjacent mediator pair `(m1, m2)` forming an unconed 2D Octahedron.
                    'octa: for (mi1, &m1) in meds.iter().enumerate() {
                        let um1 = &digraph.undir_adj[m1 as usize];
                        for &m2 in &meds[(mi1 + 1)..] {
                            if um1.binary_search(&m2).is_ok() {
                                continue;
                            }
                            let boundary = [a1, a2, m1, m2, b1, b2];
                            if !is_coned(digraph, &boundary) {
                                let mean_sal = boundary
                                    .iter()
                                    .map(|&idx| digraph.nodes[idx as usize].salience)
                                    .sum::<f32>()
                                    / 6.0;
                                let score = 0.60 * jacc + 0.40 * mean_sal;
                                let replace = match &best_for_pair {
                                    None => true,
                                    Some(cur) => (2u8, score) > (cur.dim, cur.score),
                                };
                                if replace {
                                    best_for_pair = Some(DetectedCavity {
                                        kind: CavityKind::Octahedron2D,
                                        dim: 2,
                                        boundary_ids: boundary
                                            .iter()
                                            .map(|&idx| digraph.nodes[idx as usize].id.clone())
                                            .collect(),
                                        chord_poles: Some(poles.clone()),
                                        jaccard: jacc,
                                        mean_salience: mean_sal,
                                        score,
                                    });
                                }
                                break 'octa;
                            }
                        }
                    }
                } else if meds.is_empty() {
                    // Only consider a 1D Diamond if we haven't already found a 2D Octahedron for `(a1, a2)`.
                    if best_for_pair.as_ref().is_some_and(|c| c.dim >= 2) {
                        continue;
                    }
                    let boundary = [a1, a2, b1, b2];
                    if has_common_4_neighbor(
                        &digraph.undir_adj[a1 as usize],
                        &digraph.undir_adj[a2 as usize],
                        ub1,
                        &digraph.undir_adj[b2 as usize],
                        &boundary,
                    ) {
                        continue;
                    }
                    if !is_coned(digraph, &boundary) {
                        let mean_sal = boundary
                            .iter()
                            .map(|&idx| digraph.nodes[idx as usize].salience)
                            .sum::<f32>()
                            / 4.0;
                        let score = 0.60 * jacc + 0.40 * mean_sal;
                        let replace = match &best_for_pair {
                            None => true,
                            Some(cur) => cur.dim == 1 && score > cur.score,
                        };
                        if replace {
                            best_for_pair = Some(DetectedCavity {
                                kind: CavityKind::Diamond1D,
                                dim: 1,
                                boundary_ids: boundary
                                    .iter()
                                    .map(|&idx| digraph.nodes[idx as usize].id.clone())
                                    .collect(),
                                chord_poles: Some(poles.clone()),
                                jaccard: jacc,
                                mean_salience: mean_sal,
                                score,
                            });
                        }
                    }
                }
            }
        }

        if let Some(best) = best_for_pair {
            out_cavities.push(best);
        }
    }

    out_cavities.sort_by(|a, b| {
        b.dim
            .cmp(&a.dim)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.boundary_ids[0].0.cmp(&b.boundary_ids[0].0))
    });
    out_cavities
}

/// Greedy vertex-disjoint top-`max_k` cavity selector for Dream Exec #3 (`T1.1`).
pub fn select_disjoint_cavities(cavities: &[DetectedCavity], max_k: usize) -> Vec<DetectedCavity> {
    if max_k == 0 || cavities.is_empty() {
        return Vec::new();
    }
    let mut used: HashSet<&str> = HashSet::new();
    let mut picked = Vec::with_capacity(max_k.min(cavities.len()));
    for cav in cavities {
        if cav
            .boundary_ids
            .iter()
            .all(|id| !used.contains(id.0.as_str()))
        {
            for id in &cav.boundary_ids {
                used.insert(id.0.as_str());
            }
            picked.push(cav.clone());
            if picked.len() >= max_k {
                break;
            }
        }
    }
    picked
}
