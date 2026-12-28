//! Cone-centered $\tilde{S}^{D-1}$ Riemannian `BAOAB` spin-glass spreading activation &
//! Dream bond-frustration contradiction sensor (`CHARTER.md` `D21`, `Slice SP1`).

use std::collections::{HashMap, HashSet, VecDeque};

use chrono::{DateTime, Utc};
use petgraph::{
    graph::{EdgeIndex, NodeIndex},
    visit::EdgeRef,
    Direction, Graph,
};

use crate::{
    activation::spreading::TraceEvent,
    config::{LINK_DECAY_HALFLIFE_DAYS, SPREADING_MAX_ACTIVATED, SPREADING_MAX_HOPS},
    models::AssociativeLink,
    types::{LinkType, MemoryId},
};

pub const DEFAULT_ETA_SELF: f32 = 1.0;
pub const DEFAULT_ETA_QUERY: f32 = 0.85;
pub const DEFAULT_ALPHA_INH: f32 = 0.75;
pub const DEFAULT_WK_KAPPA: f32 = 0.12;
const GEODESIC_EPS: f32 = 1e-7;

/// Parameters controlling Riemannian `BAOAB` relaxation on $\tilde{S}^{D-1}$.
#[derive(Debug, Clone, Copy)]
pub struct SpinGlassParams {
    pub ticks: usize,
    pub mu: f32,
    pub dt: f32,
    pub eta_self: f32,
    pub eta_query: f32,
    pub alpha_inh: f32,
    pub wk_kappa: f32,
}

impl Default for SpinGlassParams {
    fn default() -> Self {
        Self {
            ticks: 5,
            mu: 6.0,
            dt: 0.25,
            eta_self: DEFAULT_ETA_SELF,
            eta_query: DEFAULT_ETA_QUERY,
            alpha_inh: DEFAULT_ALPHA_INH,
            wk_kappa: DEFAULT_WK_KAPPA,
        }
    }
}

/// One node entering `relax_spin_glass_subgraph`.
#[derive(Debug, Clone)]
pub struct SpinNodeInput<'a> {
    pub embedding: &'a [f32],
    pub salience: f32,
}

/// Signed undirected coupling between `u` and `v` (`u != v`).
#[derive(Debug, Clone, Copy)]
pub struct SpinEdge {
    pub u: usize,
    pub v: usize,
    /// Positive = ferromagnetic alignment; negative = half-space orthogonal repulsion.
    pub coupling: f32,
}

/// Per-node readout after $K$ geodesic `BAOAB` ticks.
#[derive(Debug, Clone)]
pub struct SpinNodeReadout {
    pub spin: Vec<f32>,
    pub velocity: Vec<f32>,
    /// Recall activation bonus $a_i^{\text{spin}} \in [0, 1]$ (`0.0` when query-free).
    pub recall_bonus: f32,
    /// Raw local field magnitude $\mathcal{T}_i^{(K)} = \|\mathbf{h}_i^{\text{raw}}\|_2$.
    pub glial_tension: f32,
    /// Dynamical non-equilibrium residual $\mathcal{F}_i = \|\mathcal{P}_{\mathbf{s}_i}(\mathbf{h}_i^{\text{eff}})\|_2^2 + \mu^{-1}\|\mathbf{v}_i\|_2^2$.
    pub dalembert_residual: f32,
    /// Settled equilibrium geometric frustration $\sum_{j \in \mathcal{N}(i)} \mathcal{F}_{ij}$.
    pub frustration_energy: f32,
}

/// Per-edge rectified bond frustration at tick $K$.
#[derive(Debug, Clone, Copy)]
pub struct BondFrustration {
    pub edge_idx: usize,
    pub u: usize,
    pub v: usize,
    pub coupling: f32,
    pub alignment: f32,
    pub frustration: f32,
}

/// Full output of [`relax_spin_glass_subgraph`].
#[derive(Debug, Clone)]
pub struct SpinGlassReport {
    pub nodes: Vec<SpinNodeReadout>,
    pub bonds: Vec<BondFrustration>,
    pub mean_glial_tension: f32,
    pub total_dalembert_residual: f32,
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
fn norm_sq(a: &[f32]) -> f32 {
    dot(a, a)
}

fn normalize_into(src: &[f32], dst: &mut [f32]) -> bool {
    let n2 = norm_sq(src);
    if !n2.is_finite() || n2 < 1e-16 {
        dst.fill(0.0);
        return false;
    }
    let inv = 1.0 / n2.sqrt();
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s * inv;
    }
    true
}

/// Map `raw` onto the cone-centered unit sphere $\tilde{S}^{D-1}$ (`MSG-002` §B.1).
pub fn center_and_normalize(raw: &[f32], cone_mean: Option<&[f32]>) -> Option<Vec<f32>> {
    if raw.is_empty() {
        return None;
    }
    let mut out = vec![0.0f32; raw.len()];
    if let Some(mu) = cone_mean.filter(|m| m.len() == raw.len()) {
        for ((d, &r), &m) in out.iter_mut().zip(raw.iter()).zip(mu.iter()) {
            *d = r - m;
        }
        let n2 = norm_sq(&out);
        if n2.is_finite() && n2 >= 1e-12 {
            let inv = 1.0 / n2.sqrt();
            for d in &mut out {
                *d *= inv;
            }
            return Some(out);
        }
    }
    if normalize_into(raw, &mut out) {
        Some(out)
    } else {
        None
    }
}

/// Estimate an empirical cone center when mean pairwise cosine exceeds `+0.20` (anisotropic BGE cone).
pub fn estimate_empirical_cone_mean(vecs: &[&[f32]], dim: usize) -> Option<Vec<f32>> {
    if vecs.len() < 4 || dim == 0 {
        return None;
    }
    let mut mean = vec![0.0f32; dim];
    let mut count = 0usize;
    for v in vecs {
        if v.len() != dim {
            continue;
        }
        for (m, &x) in mean.iter_mut().zip(v.iter()) {
            *m += x;
        }
        count += 1;
    }
    if count < 4 {
        return None;
    }
    let inv = 1.0 / (count as f32);
    for m in &mut mean {
        *m *= inv;
    }
    // Average pairwise cosine >= ||mean||^2 in unit vectors; shrink by 0.85 to avoid zeroing small clusters.
    if norm_sq(&mean) > 0.20 {
        for m in &mut mean {
            *m *= 0.85;
        }
        Some(mean)
    } else {
        None
    }
}

/// Tangent orthogonal projector $\mathcal{P}_{\mathbf{s}}(\mathbf{u}) = \mathbf{u} - (\mathbf{s} \cdot \mathbf{u})\mathbf{s}$.
#[inline]
fn project_tangent_into(s: &[f32], u: &[f32], out: &mut [f32]) {
    let su = dot(s, u);
    for ((o, &uv), &sv) in out.iter_mut().zip(u.iter()).zip(s.iter()) {
        *o = uv - su * sv;
    }
}

/// Exact geodesic advance + Levi-Civita parallel transport on $S^{D-1}$ (`Spec 01` §3.3).
fn geodesic_step_in_place(s: &mut [f32], v: &mut [f32], tau: f32, scratch: &mut [f32]) {
    project_tangent_into(s, v, scratch);
    v.copy_from_slice(scratch);
    let omega = norm_sq(v).sqrt();
    if !omega.is_finite() || omega < GEODESIC_EPS {
        return;
    }
    let inv_omega = 1.0 / omega;
    let (sin_t, cos_t) = (omega * tau).sin_cos();

    // scratch = cos_t * s + sin_t * (v / omega), while updating v_new = omega * (-sin_t * s + cos_t * v / omega)
    for i in 0..s.len() {
        let si = s[i];
        let v_hat = v[i] * inv_omega;
        scratch[i] = cos_t * si + sin_t * v_hat;
        v[i] = omega * (-sin_t * si + cos_t * v_hat);
    }
    let _ = normalize_into(scratch, s);
    project_tangent_into(s, v, scratch);
    v.copy_from_slice(scratch);
}

struct FieldScratch<'a> {
    h_raw: &'a mut [f32],
    h_eff: &'a mut [f32],
    tensions: &'a mut [f32],
}

fn evaluate_fields(
    n: usize,
    dim: usize,
    spins: &[f32],
    h_ext: &[f32],
    edges: &[SpinEdge],
    wk_kappa: f32,
    out: &mut FieldScratch<'_>,
) {
    out.h_raw.copy_from_slice(h_ext);

    let g_wk = if edges.is_empty() {
        1.0
    } else {
        let mut e_def = 0.0f32;
        for e in edges {
            if e.u >= n || e.v >= n || e.u == e.v {
                continue;
            }
            let su = &spins[e.u * dim..(e.u + 1) * dim];
            let sv = &spins[e.v * dim..(e.v + 1) * dim];
            let d2 = if e.coupling >= 0.0 {
                let mut acc = 0.0f32;
                for (&a, &b) in su.iter().zip(sv.iter()) {
                    let diff = a - b;
                    acc += diff * diff;
                }
                acc
            } else {
                dot(su, sv).max(0.0).powi(2)
            };
            e_def += e.coupling.abs() * d2;
        }
        1.0 + wk_kappa * (e_def / (edges.len() as f32))
    };

    for e in edges {
        if e.u >= n || e.v >= n || e.u == e.v || e.coupling == 0.0 {
            continue;
        }
        let (u_start, v_start) = (e.u * dim, e.v * dim);
        if e.coupling > 0.0 {
            let scale = g_wk * e.coupling;
            for d in 0..dim {
                let su = spins[u_start + d];
                let sv = spins[v_start + d];
                out.h_raw[u_start + d] += scale * sv;
                out.h_raw[v_start + d] += scale * su;
            }
        } else {
            let overlap = dot(
                &spins[u_start..u_start + dim],
                &spins[v_start..v_start + dim],
            );
            if overlap > 0.0 {
                let scale = g_wk * e.coupling.abs() * overlap;
                for d in 0..dim {
                    let su = spins[u_start + d];
                    let sv = spins[v_start + d];
                    out.h_raw[u_start + d] -= scale * sv;
                    out.h_raw[v_start + d] -= scale * su;
                }
            }
        }
    }

    for i in 0..n {
        let slice_raw = &out.h_raw[i * dim..(i + 1) * dim];
        let slice_eff = &mut out.h_eff[i * dim..(i + 1) * dim];
        let norm2 = norm_sq(slice_raw);
        let t = norm2.sqrt();
        out.tensions[i] = t;
        let inv = 1.0 / (norm2 + 1.0).sqrt();
        for (dst, &src) in slice_eff.iter_mut().zip(slice_raw.iter()) {
            *dst = src * inv;
        }
    }
}

/// Relax a coupled memory spin subgraph on $\tilde{S}^{D-1}$ using critically-damped
/// Riemannian geodesic `BAOAB` (`Spec 01` §3, `MSG-002` §B.1).
pub fn relax_spin_glass_subgraph(
    nodes: &[SpinNodeInput<'_>],
    edges: &[SpinEdge],
    query: Option<&[f32]>,
    cone_mean: Option<&[f32]>,
    params: SpinGlassParams,
) -> Option<SpinGlassReport> {
    let n = nodes.len();
    if n == 0 {
        return Some(SpinGlassReport {
            nodes: Vec::new(),
            bonds: Vec::new(),
            mean_glial_tension: 0.0,
            total_dalembert_residual: 0.0,
        });
    }
    let dim = nodes[0].embedding.len();
    if dim == 0 || nodes.iter().any(|nd| nd.embedding.len() != dim) {
        return None;
    }

    let q_tilde = query
        .filter(|q| q.len() == dim)
        .and_then(|q| center_and_normalize(q, cone_mean));

    let mut spins = vec![0.0f32; n * dim];
    let mut vels = vec![0.0f32; n * dim];
    let mut h_ext = vec![0.0f32; n * dim];

    for (i, nd) in nodes.iter().enumerate() {
        let e_tilde = center_and_normalize(nd.embedding, cone_mean)?;
        let dst_s = &mut spins[i * dim..(i + 1) * dim];
        dst_s.copy_from_slice(&e_tilde);

        let pi = nd.salience.clamp(0.05, 1.0);
        let self_gain = params.eta_self * pi;
        let q_gain = match q_tilde {
            Some(ref qt) => params.eta_query * dot(qt, &e_tilde).max(0.0),
            None => 0.0,
        };
        let dst_h = &mut h_ext[i * dim..(i + 1) * dim];
        for d in 0..dim {
            dst_h[d] = self_gain * e_tilde[d] + q_tilde.as_ref().map_or(0.0, |qt| q_gain * qt[d]);
        }
    }

    let mut h_raw = vec![0.0f32; n * dim];
    let mut h_eff = vec![0.0f32; n * dim];
    let mut tensions = vec![0.0f32; n];
    let mut force_buf = vec![0.0f32; dim];
    let mut geo_scratch = vec![0.0f32; dim];

    let ticks = params.ticks.max(1);
    let mu = params.mu.max(1e-3);
    let dt = params.dt.max(1e-4);
    let half_dt = 0.5 * dt;
    let half_dt_mu = half_dt * mu;
    let gamma_damp = 2.0 * mu.sqrt();
    let ou_decay = (-gamma_damp * dt).exp();

    evaluate_fields(
        n,
        dim,
        &spins,
        &h_ext,
        edges,
        params.wk_kappa,
        &mut FieldScratch {
            h_raw: &mut h_raw,
            h_eff: &mut h_eff,
            tensions: &mut tensions,
        },
    );

    for _k in 0..ticks {
        for i in 0..n {
            let s_slice = &mut spins[i * dim..(i + 1) * dim];
            let v_slice = &mut vels[i * dim..(i + 1) * dim];
            let h_slice = &h_eff[i * dim..(i + 1) * dim];

            // B1
            project_tangent_into(s_slice, v_slice, &mut geo_scratch);
            project_tangent_into(s_slice, h_slice, &mut force_buf);
            for d in 0..dim {
                v_slice[d] = geo_scratch[d] + half_dt_mu * force_buf[d];
            }

            // A1
            geodesic_step_in_place(s_slice, v_slice, half_dt, &mut geo_scratch);

            // O (critically damped friction)
            for v in v_slice.iter_mut() {
                *v *= ou_decay;
            }

            // A2
            geodesic_step_in_place(s_slice, v_slice, half_dt, &mut geo_scratch);
        }

        // Velocity-Verlet symmetric field evaluation before B2
        evaluate_fields(
            n,
            dim,
            &spins,
            &h_ext,
            edges,
            params.wk_kappa,
            &mut FieldScratch {
                h_raw: &mut h_raw,
                h_eff: &mut h_eff,
                tensions: &mut tensions,
            },
        );

        for i in 0..n {
            let s_slice = &spins[i * dim..(i + 1) * dim];
            let v_slice = &mut vels[i * dim..(i + 1) * dim];
            let h_slice = &h_eff[i * dim..(i + 1) * dim];
            project_tangent_into(s_slice, h_slice, &mut force_buf);
            for d in 0..dim {
                geo_scratch[d] = v_slice[d] + half_dt_mu * force_buf[d];
            }
            project_tangent_into(s_slice, &geo_scratch, v_slice);
        }
    }

    let mut per_node_frust = vec![0.0f32; n];
    let mut bonds = Vec::with_capacity(edges.len());
    for (edge_idx, e) in edges.iter().enumerate() {
        if e.u >= n || e.v >= n || e.u == e.v || e.coupling == 0.0 {
            continue;
        }
        let su = &spins[e.u * dim..(e.u + 1) * dim];
        let sv = &spins[e.v * dim..(e.v + 1) * dim];
        let align = dot(su, sv).clamp(-1.0, 1.0);
        let frust = if e.coupling > 0.0 {
            e.coupling * (1.0 - align)
        } else {
            e.coupling.abs() * align.max(0.0).powi(2)
        };
        per_node_frust[e.u] += frust;
        per_node_frust[e.v] += frust;
        bonds.push(BondFrustration {
            edge_idx,
            u: e.u,
            v: e.v,
            coupling: e.coupling,
            alignment: align,
            frustration: frust,
        });
    }

    let inv_mu = 1.0 / mu;
    let mut readouts = Vec::with_capacity(n);
    let mut total_dalembert = 0.0f32;
    let mut sum_tension = 0.0f32;

    for i in 0..n {
        let s_slice = &spins[i * dim..(i + 1) * dim];
        let v_slice = &vels[i * dim..(i + 1) * dim];
        let h_slice = &h_eff[i * dim..(i + 1) * dim];

        project_tangent_into(s_slice, h_slice, &mut force_buf);
        let torque_norm_sq = norm_sq(&force_buf);
        let torque_norm = torque_norm_sq.sqrt();
        let vel_norm_sq = norm_sq(v_slice);
        let dalembert = torque_norm_sq + inv_mu * vel_norm_sq;
        total_dalembert += dalembert;
        sum_tension += tensions[i];

        let recall_bonus = match q_tilde {
            Some(ref qt) => {
                let q_align = dot(s_slice, qt).max(0.0);
                let penalty = (torque_norm / (1.0 + tensions[i])).clamp(0.0, 1.0);
                (q_align * (1.0 - penalty)).clamp(0.0, 1.0)
            }
            None => 0.0,
        };

        readouts.push(SpinNodeReadout {
            spin: s_slice.to_vec(),
            velocity: v_slice.to_vec(),
            recall_bonus,
            glial_tension: tensions[i],
            dalembert_residual: dalembert,
            frustration_energy: per_node_frust[i],
        });
    }

    Some(SpinGlassReport {
        nodes: readouts,
        bonds,
        mean_glial_tension: sum_tension / (n as f32),
        total_dalembert_residual: total_dalembert,
    })
}

fn decayed_weight(link: &AssociativeLink, now: DateTime<Utc>) -> f32 {
    match link.last_traversed {
        None => link.weight,
        Some(last) => {
            if LINK_DECAY_HALFLIFE_DAYS <= 0.0 {
                return link.weight;
            }
            let age_days = (now - last).num_seconds() as f32 / 86400.0;
            if age_days <= 0.0 {
                return link.weight;
            }
            link.weight * (1.0 + age_days / (9.0 * LINK_DECAY_HALFLIFE_DAYS)).powi(-1)
        }
    }
}

/// Map a stored [`AssociativeLink`] onto signed exchange coupling $J_{ij}$ (`Spec 01` §3.2).
pub fn signed_link_coupling(link: &AssociativeLink, now: DateTime<Utc>, alpha_inh: f32) -> f32 {
    let w = (decayed_weight(link, now) * link.link_type.activation_weight()).clamp(0.0, 1.0);
    if link.link_type == LinkType::Contradicts {
        // Restore full underlying decayed weight scaled by `alpha_inh` rather than 0.3 scalar Conductance
        let raw_w = decayed_weight(link, now).clamp(0.0, 1.0);
        -alpha_inh * raw_w
    } else {
        w
    }
}

/// Run `SP1` spin-glass spreading activation over the visible 2-hop frontier of `graph`,
/// emitting post-settlement net-flux [`TraceEvent`]s for Lucida (`PF-02`, `MSG-002` §A).
#[allow(clippy::too_many_arguments)]
pub fn spread_spin_glass_events(
    graph: &Graph<MemoryId, AssociativeLink>,
    seeds: &[(NodeIndex, f32)],
    visible_nodes: &HashMap<NodeIndex, bool>,
    embeddings: &HashMap<MemoryId, Vec<f32>>,
    saliences: &HashMap<MemoryId, f32>,
    query_vec: &[f32],
    cone_mean: Option<&[f32]>,
    params: SpinGlassParams,
    now: DateTime<Utc>,
) -> Option<(HashMap<NodeIndex, f32>, Vec<TraceEvent>)> {
    if seeds.is_empty() || query_vec.is_empty() {
        return None;
    }
    let is_vis = |n: NodeIndex| visible_nodes.get(&n).copied().unwrap_or(false);

    // Collect up to `SPREADING_MAX_ACTIVATED` visible nodes via shortest-hop BFS from seeds.
    let mut hop_depth: HashMap<NodeIndex, u8> = HashMap::new();
    let mut ordered_nodes: Vec<NodeIndex> = Vec::new();
    let mut queue: VecDeque<(NodeIndex, u8)> = VecDeque::new();

    for &(seed, weight) in seeds {
        if weight <= 0.0 || !is_vis(seed) || hop_depth.contains_key(&seed) {
            continue;
        }
        let Some(mid) = graph.node_weight(seed) else {
            continue;
        };
        if !embeddings.contains_key(mid) {
            continue;
        }
        hop_depth.insert(seed, 0);
        ordered_nodes.push(seed);
        queue.push_back((seed, 0));
        if ordered_nodes.len() >= SPREADING_MAX_ACTIVATED {
            break;
        }
    }

    while let Some((curr, depth)) = queue.pop_front() {
        if depth >= SPREADING_MAX_HOPS || ordered_nodes.len() >= SPREADING_MAX_ACTIVATED {
            continue;
        }
        for dir in [Direction::Outgoing, Direction::Incoming] {
            for edge in graph.edges_directed(curr, dir) {
                let nb = if edge.source() == curr {
                    edge.target()
                } else {
                    edge.source()
                };
                if nb == curr || !is_vis(nb) || hop_depth.contains_key(&nb) {
                    continue;
                }
                let Some(mid) = graph.node_weight(nb) else {
                    continue;
                };
                if !embeddings.contains_key(mid) {
                    continue;
                }
                hop_depth.insert(nb, depth + 1);
                ordered_nodes.push(nb);
                queue.push_back((nb, depth + 1));
                if ordered_nodes.len() >= SPREADING_MAX_ACTIVATED {
                    break;
                }
            }
            if ordered_nodes.len() >= SPREADING_MAX_ACTIVATED {
                break;
            }
        }
    }

    if ordered_nodes.len() < 2 {
        return None;
    }

    let mut local_idx: HashMap<NodeIndex, usize> = HashMap::with_capacity(ordered_nodes.len());
    let mut node_inputs: Vec<SpinNodeInput<'_>> = Vec::with_capacity(ordered_nodes.len());
    let mut sample_slices: Vec<&[f32]> = Vec::with_capacity(ordered_nodes.len());

    for (i, &nidx) in ordered_nodes.iter().enumerate() {
        let mid = graph.node_weight(nidx)?;
        let emb = embeddings.get(mid)?;
        let sal = saliences.get(mid).copied().unwrap_or(0.5);
        local_idx.insert(nidx, i);
        node_inputs.push(SpinNodeInput {
            embedding: emb.as_slice(),
            salience: sal,
        });
        sample_slices.push(emb.as_slice());
    }

    let owned_emp_cone = if cone_mean.is_none() {
        estimate_empirical_cone_mean(&sample_slices, query_vec.len())
    } else {
        None
    };
    let effective_cone = cone_mean.or(owned_emp_cone.as_deref());

    // Deduplicate undirected pairs while keeping representative `EdgeIndex` for Lucida `TraceEvent`.
    let mut pair_edges: HashMap<(usize, usize), (f32, EdgeIndex)> = HashMap::new();
    let mut seen_edge_ids: HashSet<EdgeIndex> = HashSet::new();
    for &nidx in &ordered_nodes {
        let u = local_idx[&nidx];
        for edge in graph.edges_directed(nidx, Direction::Outgoing) {
            if !seen_edge_ids.insert(edge.id()) {
                continue;
            }
            let Some(&v) = local_idx.get(&edge.target()) else {
                continue;
            };
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            let j = signed_link_coupling(edge.weight(), now, params.alpha_inh);
            let entry = pair_edges.entry(key).or_insert((0.0, edge.id()));
            // Antiferromagnetic contradiction dominates reciprocal accidental semantic links
            if j < 0.0 || (entry.0 >= 0.0 && j.abs() > entry.0.abs()) {
                *entry = (j, edge.id());
            }
        }
    }

    let mut spin_edges = Vec::with_capacity(pair_edges.len());
    let mut edge_meta: Vec<(usize, usize, EdgeIndex)> = Vec::with_capacity(pair_edges.len());
    let mut sorted_pairs: Vec<_> = pair_edges.into_iter().collect();
    sorted_pairs.sort_by_key(|&(k, _)| k);
    for ((u, v), (coupling, eidx)) in sorted_pairs {
        spin_edges.push(SpinEdge { u, v, coupling });
        edge_meta.push((u, v, eidx));
    }

    let report = relax_spin_glass_subgraph(
        &node_inputs,
        &spin_edges,
        Some(query_vec),
        effective_cone,
        params,
    )?;

    let max_bonus = report
        .nodes
        .iter()
        .map(|r| r.recall_bonus)
        .fold(0.0f32, f32::max);

    let mut activated: HashMap<NodeIndex, f32> = HashMap::with_capacity(ordered_nodes.len());
    for (i, &nidx) in ordered_nodes.iter().enumerate() {
        let norm_score = if max_bonus > 1e-6 {
            (report.nodes[i].recall_bonus / max_bonus).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if norm_score > 0.0 {
            activated.insert(nidx, norm_score);
        }
    }

    // Emit one post-settlement net-flux `TraceEvent` per active ferromagnetic bond (`PF-02`).
    let mut trace_events = Vec::new();
    for (bond, &(u, v, eidx)) in report.bonds.iter().zip(edge_meta.iter()) {
        if bond.coupling <= 0.0 {
            continue;
        }
        let nu = ordered_nodes[u];
        let nv = ordered_nodes[v];
        let hu = hop_depth.get(&nu).copied().unwrap_or(0);
        let hv = hop_depth.get(&nv).copied().unwrap_or(0);
        let (src, dst, src_local, dst_hop) = if hu <= hv {
            (nu, nv, u, hv.max(1))
        } else {
            (nv, nu, v, hu.max(1))
        };
        let flux = (bond.coupling * bond.alignment.max(0.0) * report.nodes[src_local].recall_bonus)
            .max(0.0);
        if flux > 1e-4 {
            trace_events.push(TraceEvent {
                hop: dst_hop,
                source: src,
                target: dst,
                edge: eidx,
                amount: flux,
            });
        }
    }
    trace_events.sort_by(|a, b| {
        a.hop
            .cmp(&b.hop)
            .then_with(|| b.amount.total_cmp(&a.amount))
    });

    Some((activated, trace_events))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((self.0 >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        }
        fn unit_vec(&mut self, dim: usize) -> Vec<f32> {
            let mut v: Vec<f32> = (0..dim).map(|_| self.next_f32()).collect();
            let n = norm_sq(&v).sqrt();
            for x in &mut v {
                *x /= n;
            }
            v
        }
    }

    #[test]
    fn spin_glass_unit_sphere_invariant() {
        let mut rng = Lcg(0x5150_D21A_0001);
        let dim = 64; // exercises full S^{D-1} geodesic parallel transport across 100 graphs x 50 nodes
        for g in 0..100 {
            let vecs: Vec<Vec<f32>> = (0..50).map(|_| rng.unit_vec(dim)).collect();
            let q = rng.unit_vec(dim);
            let inputs: Vec<SpinNodeInput<'_>> = vecs
                .iter()
                .enumerate()
                .map(|(i, v)| SpinNodeInput {
                    embedding: v.as_slice(),
                    salience: 0.3 + 0.7 * ((i % 7) as f32 / 6.0),
                })
                .collect();
            let mut edges = Vec::with_capacity(90);
            for e in 0..90 {
                let u = (e * 7 + g) % 50;
                let mut v = (e * 13 + g + 3) % 50;
                if u == v {
                    v = (v + 1) % 50;
                }
                let coupling = if e % 4 == 0 { -0.65 } else { 0.75 };
                edges.push(SpinEdge { u, v, coupling });
            }
            let rep = relax_spin_glass_subgraph(
                &inputs,
                &edges,
                Some(&q),
                None,
                SpinGlassParams {
                    ticks: 16,
                    ..SpinGlassParams::default()
                },
            )
            .expect("spin glass succeeds");

            for nd in &rep.nodes {
                let norm = norm_sq(&nd.spin).sqrt();
                let ortho = dot(&nd.spin, &nd.velocity);
                assert!(
                    (norm - 1.0).abs() < 1e-5,
                    "graph {g}: unit norm drifted to {norm}"
                );
                assert!(
                    ortho.abs() < 1e-5,
                    "graph {g}: tangent orthogonality drifted to {ortho}"
                );
            }
        }
    }

    #[test]
    fn spin_glass_depth_extrapolation() {
        let mut rng = Lcg(0x5150_D21A_0002);
        let dim = 384;
        let vecs: Vec<Vec<f32>> = (0..24).map(|_| rng.unit_vec(dim)).collect();
        let q = rng.unit_vec(dim);
        let inputs: Vec<SpinNodeInput<'_>> = vecs
            .iter()
            .map(|v| SpinNodeInput {
                embedding: v.as_slice(),
                salience: 0.6,
            })
            .collect();
        let edges: Vec<SpinEdge> = (0..23)
            .map(|i| SpinEdge {
                u: i,
                v: i + 1,
                coupling: if i % 5 == 0 { -0.6 } else { 0.8 },
            })
            .collect();

        let rep5 = relax_spin_glass_subgraph(
            &inputs,
            &edges,
            Some(&q),
            None,
            SpinGlassParams {
                ticks: 5,
                ..SpinGlassParams::default()
            },
        )
        .unwrap();
        let rep10 = relax_spin_glass_subgraph(
            &inputs,
            &edges,
            Some(&q),
            None,
            SpinGlassParams {
                ticks: 10,
                ..SpinGlassParams::default()
            },
        )
        .unwrap();

        assert!(
            rep10.total_dalembert_residual < rep5.total_dalembert_residual,
            "expected K=10 residual ({}) < K=5 residual ({})",
            rep10.total_dalembert_residual,
            rep5.total_dalembert_residual
        );
    }

    #[test]
    fn spin_glass_frustrated_triangle() {
        let dim = 384;
        // Three same-topic memories with ~0.60 pairwise cosine overlap
        let mut e0 = vec![0.0f32; dim];
        let mut e1 = vec![0.0f32; dim];
        let mut e2 = vec![0.0f32; dim];
        e0[0] = 0.8;
        e0[1] = 0.6;
        e1[0] = 0.8;
        e1[2] = 0.6;
        e2[0] = 0.8;
        e2[3] = 0.6;

        let inputs = [
            SpinNodeInput {
                embedding: &e0,
                salience: 0.7,
            },
            SpinNodeInput {
                embedding: &e1,
                salience: 0.7,
            },
            SpinNodeInput {
                embedding: &e2,
                salience: 0.7,
            },
        ];

        let ferro_edges = [
            SpinEdge {
                u: 0,
                v: 1,
                coupling: 0.8,
            },
            SpinEdge {
                u: 1,
                v: 2,
                coupling: 0.8,
            },
            SpinEdge {
                u: 0,
                v: 2,
                coupling: 0.8,
            },
        ];
        let frust_edges = [
            SpinEdge {
                u: 0,
                v: 1,
                coupling: 0.8,
            },
            SpinEdge {
                u: 1,
                v: 2,
                coupling: 0.8,
            },
            SpinEdge {
                u: 0,
                v: 2,
                coupling: -0.8,
            },
        ];

        let rep_ferro = relax_spin_glass_subgraph(
            &inputs,
            &ferro_edges,
            None,
            None,
            SpinGlassParams {
                ticks: 6,
                ..SpinGlassParams::default()
            },
        )
        .unwrap();
        let rep_frust = relax_spin_glass_subgraph(
            &inputs,
            &frust_edges,
            None,
            None,
            SpinGlassParams {
                ticks: 6,
                ..SpinGlassParams::default()
            },
        )
        .unwrap();

        let ferro_e: f32 = rep_ferro.nodes.iter().map(|n| n.frustration_energy).sum();
        let frust_e: f32 = rep_frust.nodes.iter().map(|n| n.frustration_energy).sum();
        assert!(
            frust_e > 2.5 * ferro_e.max(1e-4) && rep_frust.bonds[2].frustration > 0.15,
            "expected frustrated triangle energy ({frust_e}) >> ferromagnetic ({ferro_e}), bond2={}",
            rep_frust.bonds[2].frustration
        );
        // Also check dynamical D'Alembert residual ratio under tension
        assert!(
            rep_frust.total_dalembert_residual + frust_e > 5.0 * rep_ferro.total_dalembert_residual,
            "expected >5x residual+frustration ratio"
        );
    }

    #[test]
    fn half_space_repulsion_ignores_already_orthogonal_cone_centered_nodes() {
        let dim = 384;
        let mut cone = vec![0.0f32; dim];
        cone[0] = 0.68; // anisotropic BGE cone bias (~+0.46 raw cosine)

        let mut raw_a = cone.clone();
        raw_a[1] = 0.733;
        let mut raw_b = cone.clone();
        raw_b[2] = 0.733;
        // Normalize raw vectors onto S^{383}
        let na = norm_sq(&raw_a).sqrt();
        let nb = norm_sq(&raw_b).sqrt();
        for x in &mut raw_a {
            *x /= na;
        }
        for x in &mut raw_b {
            *x /= nb;
        }
        // Raw cosine is ~+0.46, but after cone centering they are orthogonal (dot == 0)!
        assert!(dot(&raw_a, &raw_b) > 0.40);

        let inputs = [
            SpinNodeInput {
                embedding: &raw_a,
                salience: 0.8,
            },
            SpinNodeInput {
                embedding: &raw_b,
                salience: 0.8,
            },
        ];
        let edges = [SpinEdge {
            u: 0,
            v: 1,
            coupling: -0.8,
        }];
        let rep = relax_spin_glass_subgraph(
            &inputs,
            &edges,
            None,
            Some(&cone),
            SpinGlassParams::default(),
        )
        .unwrap();
        assert!(
            rep.bonds[0].frustration < 1e-6,
            "orthogonal centered memories must experience zero phantom bond frustration, got {}",
            rep.bonds[0].frustration
        );
    }
}
