//! CUDA three-player CFR: level-synchronous sweeps over the public tree
//! with the arenas resident in VRAM.
//!
//! Suit isomorphism: when a suit swap leaves the board and all three ranges
//! as they are, only one card of every group of equivalent turn or river
//! cards is swept (as the CPU solver does). The branches left out are not in
//! the arenas, reaches or work lists; chance nodes read their values from the
//! twin card's branch with the hands' suits swapped (`mw_up_chance_iso`), and
//! `MwSolver::ensure_symmetric` fills them in after a download. Boards without
//! such a swap run exactly the full tree.
//!
//! One iteration is three traversals. Before traversal p only the player
//! updated last, (p + 2) % 3, needs its reach recomputed; the up sweep then
//! evaluates terminals, chance averages and action nodes level by level.
//! Each traversal is captured into a CUDA graph after the first iteration.
//!
//! Large trees: the arenas can be stored compressed on the device (i16
//! regrets, u16 strategy sums, per-node scales, as in `Storage::Compressed`),
//! and the subtrees below the first chance layer (turn cards for a flop
//! root, river cards for a turn root) can be swept in groups that share one
//! scratch region for reaches and values. Only the root part's reaches and
//! the group roots' values stay resident.

use std::{collections::HashMap, sync::Arc};

use cudarc::driver::{
    sys, CudaContext, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, DevicePtr,
    DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
};

use super::{
    game::MwSpot,
    solver::{Dealt, MwProgress, MwSolver},
    tree::{others, KIND_ACTION, KIND_CHANCE, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, NP},
};
use crate::{
    cfr::{Algorithm, Discounts},
    gpu::paging::{align_up, GpuEvent, PinnedBytes, RING_SLOTS},
    store::{Storage, Store},
    tree::SENTINEL,
};

const BLOCK: u32 = 128;
/// VRAM left free for the driver, graphs and fragmentation.
const HEADROOM: u64 = 512 << 20;
/// Most actions a node may have on compressed arenas (kernel register array).
const MAX_ACTIONS_Q: usize = 16;

fn e(err: impl std::fmt::Debug) -> String {
    format!("cuda: {err:?}")
}

/// Pushes every argument (bound to a local so it outlives the launch) and
/// launches `$f` on `$stream`.
macro_rules! launch {
    ($stream:expr, $f:expr, $cfg:expr, [$($a:expr),* $(,)?]) => {{
        let mut b = $stream.launch_builder($f);
        $( let v = $a; b.arg(&v); )*
        unsafe { b.launch($cfg) }.map(|_| ()).map_err(e)
    }};
}

#[derive(Clone, Copy, Default, Debug)]
struct Span {
    start: i32,
    count: i32,
}

#[derive(Clone, Copy, Default, Debug)]
struct LevelSpans {
    action: Span,
    chance: Span,
    edge: Span,
    fold: Span,
    show: Span,
}

/// One level-synchronous sweep: the root part, or one group of subtrees
/// below the first chance layer (entered through `entry` chance edges).
#[derive(Clone, Default, Debug)]
struct Sweep {
    levels: Vec<LevelSpans>,
    entry: Span,
}

/// Tree structure shared by every grouping choice.
struct Layout {
    order: Vec<u32>,
    /// 0 = root part, 1 + c = below first-layer card c.
    seg: Vec<u8>,
    /// Level within the node's segment (group roots are level 0).
    level: Vec<u32>,
    dealt: Vec<Dealt>,
    /// Reach slots per player and level widths of the root part.
    root_slots: [usize; NP],
    root_width: Vec<u32>,
    /// Per first-layer card: reach slots per player and level widths
    /// (level 0, the group roots, excluded: their values are resident).
    card_slots: Vec<[usize; NP]>,
    card_width: Vec<Vec<u32>>,
    num_roots: usize,
    /// Suit isomorphism (None when every branch is swept).
    twins: Option<Twins>,
    /// Arena offset of every swept action node, and entries per player: the
    /// tree's own offsets with the branches left out squeezed out.
    data_offset: Vec<u64>,
    data_size: [u64; NP],
    /// Split flop/turn (`street < 2`) and river (`street >= 2`) offsets/sizes
    /// for compact river arena modes (`I8RegretU16Strat` / `CompactSqrt`).
    ft_offset: Vec<u64>,
    ft_size: [u64; NP],
    rv_offset: Vec<u64>,
    rv_size: [u64; NP],
}

/// Chance children under suit isomorphism, parallel to `MwTree::children`.
struct Twins {
    /// The tree's children, with a card's twin branch in place of its own
    /// where that is not swept.
    children: Vec<u32>,
    /// Suit permutation taking the card onto its twin (0 = itself).
    perm: Vec<u8>,
}

/// A stretch of a player's arena that lies in one piece both on the device
/// and in the full tree.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    dev: usize,
    host: usize,
    len: usize,
}

impl Layout {
    fn build(spot: &MwSpot, use_iso: bool) -> Result<Layout, String> {
        let tree = &spot.tree;
        let nn = tree.nodes.len();
        let mut twins = (use_iso && spot.suit_perms.len() > 1).then(|| Twins {
            children: tree.children.clone(),
            perm: vec![0u8; tree.children.len()],
        });
        let mut seg = vec![0u8; nn];
        let mut level = vec![u32::MAX; nn];
        let mut dealt = vec![Dealt::default(); nn];
        let mut order: Vec<u32> = Vec::with_capacity(nn);
        level[0] = 0;
        order.push(0);
        let mut head = 0;
        let mut root_slots = [1usize; NP];
        let mut card_slots = vec![[0usize; NP]; 52];
        let mut num_roots = 0;
        let mut kids: Vec<(usize, Option<u8>)> = Vec::new();
        while head < order.len() {
            let n = order[head] as usize;
            head += 1;
            let node = &tree.nodes[n];
            kids.clear();
            match node.kind {
                KIND_ACTION => kids.extend(
                    (0..node.num_children as usize).map(|a| (tree.child(node, a) as usize, None)),
                ),
                KIND_CHANCE => {
                    let cs = node.children_start as usize;
                    let valid = match &twins {
                        Some(_) => spot.perms_fixing(dealt[n].as_slice()),
                        None => Vec::new(),
                    };
                    for c in 0..52u8 {
                        let ch = tree.children[cs + c as usize];
                        if ch == SENTINEL {
                            continue;
                        }
                        let (rep, k) = spot.card_rep(c, &valid);
                        if rep == c {
                            kids.push((ch as usize, Some(c)));
                        } else if let Some(t) = &mut twins {
                            t.children[cs + c as usize] = tree.children[cs + rep as usize];
                            t.perm[cs + c as usize] = k as u8;
                        }
                    }
                }
                _ => {}
            }
            for &(c, card) in &kids {
                if level[c] != u32::MAX {
                    return Err("tree node reached twice".into());
                }
                if let (Some(k), 0) = (card, seg[n]) {
                    seg[c] = 1 + k;
                    level[c] = 0;
                    num_roots += 1;
                } else {
                    seg[c] = seg[n];
                    level[c] = level[n] + 1;
                }
                dealt[c] = match card {
                    Some(k) => dealt[n].push(k),
                    None => dealt[n],
                };
                let slots = if seg[c] == 0 {
                    &mut root_slots
                } else {
                    &mut card_slots[seg[c] as usize - 1]
                };
                for (k, s) in slots.iter_mut().enumerate() {
                    if card.is_some() || (node.kind == KIND_ACTION && node.player as usize == k) {
                        *s += 1;
                    }
                }
                order.push(c as u32);
            }
        }
        if twins.is_none() && order.len() != nn {
            return Err("tree has unreachable nodes".into());
        }
        if order.len() == nn {
            twins = None; // nothing left out: no card is dealt below the root
        }
        // The tree hands out arena offsets in node order.
        let mut data_offset = vec![0u64; nn];
        let mut data_size = [0u64; NP];
        let mut ft_offset = vec![0u64; nn];
        let mut ft_size = [0u64; NP];
        let mut rv_offset = vec![0u64; nn];
        let mut rv_size = [0u64; NP];
        for (n, node) in tree.nodes.iter().enumerate() {
            if node.kind == KIND_ACTION && level[n] != u32::MAX {
                let p = node.player as usize;
                let len = node.num_children as u64 * spot.hands[p].len() as u64;
                data_offset[n] = data_size[p];
                data_size[p] += len;
                if node.street >= 2 {
                    rv_offset[n] = rv_size[p];
                    rv_size[p] += len;
                } else {
                    ft_offset[n] = ft_size[p];
                    ft_size[p] += len;
                }
            }
        }
        let mut root_width = Vec::new();
        let mut card_width: Vec<Vec<u32>> = vec![Vec::new(); 52];
        for &n in &order {
            let (l, s) = (level[n as usize] as usize, seg[n as usize]);
            let w = if s == 0 {
                &mut root_width
            } else {
                &mut card_width[s as usize - 1]
            };
            if w.len() <= l {
                w.resize(l + 1, 0);
            }
            if s == 0 || l > 0 {
                w[l] += 1;
            }
        }
        Ok(Layout {
            order,
            seg,
            level,
            dealt,
            root_slots,
            root_width,
            card_slots,
            card_width,
            num_roots,
            twins,
            data_offset,
            data_size,
            ft_offset,
            ft_size,
            rv_offset,
            rv_size,
        })
    }

    /// Whether the node is swept (false: its branch is another one's twin).
    fn swept(&self, n: usize) -> bool {
        self.level[n] != u32::MAX
    }

    /// Children table of the kernels.
    fn children<'a>(&'a self, spot: &'a MwSpot) -> &'a [u32] {
        match &self.twins {
            Some(t) => &t.children,
            None => &spot.tree.children,
        }
    }

    /// Where each player's device arena lies in the full tree's arena.
    fn runs(&self, spot: &MwSpot) -> [Vec<Run>; NP] {
        let mut runs: [Vec<Run>; NP] = Default::default();
        for (n, node) in spot.tree.nodes.iter().enumerate() {
            if node.kind != KIND_ACTION || !self.swept(n) {
                continue;
            }
            let p = node.player as usize;
            let len = node.num_children as usize * spot.hands[p].len();
            let (dev, host) = (self.data_offset[n] as usize, node.data_offset as usize);
            match runs[p].last_mut() {
                Some(r) if r.dev + r.len == dev && r.host + r.len == host => r.len += len,
                _ => runs[p].push(Run { dev, host, len }),
            }
        }
        runs
    }

    /// Reach bytes and widest level of one group of first-layer cards.
    fn group_bytes(&self, cards: &[u8], nh: &[usize; NP], reach_elem_bytes: usize) -> (u64, u32) {
        let mut reach = 0u64;
        let mut width: Vec<u32> = Vec::new();
        for &c in cards {
            let s = &self.card_slots[c as usize];
            reach += (0..NP)
                .map(|k| (s[k] * nh[k] * reach_elem_bytes) as u64)
                .sum::<u64>();
            let w = &self.card_width[c as usize];
            if width.len() < w.len() {
                width.resize(w.len(), 0);
            }
            for (l, &x) in w.iter().enumerate() {
                width[l] += x;
            }
        }
        (reach, width.into_iter().max().unwrap_or(0))
    }

    fn cards_present(&self) -> Vec<u8> {
        (0..52u8)
            .filter(|&c| self.card_slots[c as usize].iter().any(|&x| x > 0))
            .collect()
    }
}

/// Memory of a plan, by part.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuBytes {
    pub arenas: u64,
    pub reach: u64,
    pub values: u64,
    pub tables: u64,
}

impl GpuBytes {
    pub fn total(&self) -> u64 {
        self.arenas + self.reach + self.values + self.tables
    }
}

/// River action-node (`street >= 2`) arena encoding under `Storage::Compressed`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RiverMode {
    /// Exact 16-bit (`i16` regrets/preds + `u16` strategy sums) on all streets.
    #[default]
    Exact,
    /// Sqrt-companded `i8` regrets/preds + node-scaled `u16` strategy sums on river.
    I8RegretU16Strat,
    /// Sqrt-companded `i8` regrets/preds + sqrt-companded `u8` strategy sums on river.
    CompactSqrt,
}

impl RiverMode {
    pub fn is_compact(self) -> bool {
        self != Self::Exact
    }
    pub fn uses_u16_strat(self) -> bool {
        self == Self::I8RegretU16Strat
    }
    pub fn kernel_code(self) -> i32 {
        match self {
            Self::Exact => 0,
            Self::CompactSqrt => 1,
            Self::I8RegretU16Strat => 2,
        }
    }
}

/// Parse a 3-way river precision mode from CLI/API/env string:
/// `"exact"`, `"i8_u16"` / `"balanced"`, or `"compact"` / `"compact_sqrt"` / `"sqrt_u8"`.
pub fn parse_river_mode(s: &str) -> Result<RiverMode, String> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("exact") || t.eq_ignore_ascii_case("exact16") {
        Ok(RiverMode::Exact)
    } else if t.eq_ignore_ascii_case("i8_u16")
        || t.eq_ignore_ascii_case("balanced")
        || t.eq_ignore_ascii_case("i8_reg_u16_strat")
    {
        Ok(RiverMode::I8RegretU16Strat)
    } else if t.eq_ignore_ascii_case("compact")
        || t.eq_ignore_ascii_case("compact_sqrt")
        || t.eq_ignore_ascii_case("sqrt_u8")
    {
        Ok(RiverMode::CompactSqrt)
    } else {
        Err(format!(
            "unknown river_mode {s:?} (expected exact, i8_u16/balanced, or compact)"
        ))
    }
}

pub fn river_mode_from_env() -> RiverMode {
    std::env::var("SOLVER_RIVER_MODE")
        .ok()
        .and_then(|v| parse_river_mode(&v).ok())
        .unwrap_or(RiverMode::Exact)
}

pub fn compact_reach_from_env_opt() -> Option<bool> {
    std::env::var("SOLVER_COMPACT_REACH").ok().and_then(|v| {
        let t = v.trim();
        if t == "1" || t.eq_ignore_ascii_case("true") {
            Some(true)
        } else if t == "0" || t.eq_ignore_ascii_case("false") {
            Some(false)
        } else {
            None
        }
    })
}

pub fn compact_reach_from_env() -> bool {
    compact_reach_from_env_opt().unwrap_or(false)
}

pub fn paged_arenas_from_env() -> Option<bool> {
    std::env::var("SOLVER_PAGED_ARENAS").ok().and_then(|v| {
        let t = v.trim();
        if t == "1" || t.eq_ignore_ascii_case("true") {
            Some(true)
        } else if t == "0" || t.eq_ignore_ascii_case("false") {
            Some(false)
        } else {
            None
        }
    })
}

/// Per-segment (`0` = root, `1..=52` = card `c + 1`) swept action-node element
/// counts split by flop/turn vs river for sizing 2-slot ring buffers.
fn segment_elements(
    spot: &MwSpot,
    layout: &Layout,
    river_mode: RiverMode,
) -> ([u64; NP], [u64; NP], [[u64; NP]; 52], [[u64; NP]; 52]) {
    let mut root_ft = [0u64; NP];
    let mut root_rv = [0u64; NP];
    let mut card_ft = [[0u64; NP]; 52];
    let mut card_rv = [[0u64; NP]; 52];
    let rc = river_mode.is_compact();
    for &n_u32 in &layout.order {
        let n = n_u32 as usize;
        let node = &spot.tree.nodes[n];
        if node.kind != KIND_ACTION {
            continue;
        }
        let p = node.player as usize;
        let elems = node.num_children as u64 * spot.hands[p].len() as u64;
        let is_rv = rc && node.street >= 2;
        match layout.seg[n] {
            0 => {
                if is_rv {
                    root_rv[p] += elems;
                } else {
                    root_ft[p] += elems;
                }
            }
            s => {
                let c = s as usize - 1;
                if is_rv {
                    card_rv[c][p] += elems;
                } else {
                    card_ft[c][p] += elems;
                }
            }
        }
    }
    (root_ft, root_rv, card_ft, card_rv)
}

fn compressed_slice_bytes(
    ft: &[u64; NP],
    rv: &[u64; NP],
    algo: Algorithm,
    river_mode: RiverMode,
) -> u64 {
    let pcfr = algo == Algorithm::PcfrPlus;
    let ft_e: u64 = ft.iter().sum();
    let rv_e: u64 = rv.iter().sum();
    let ft_b = ft_e * if pcfr { 6 } else { 4 };
    let rv_b = if river_mode.is_compact() {
        let s_b = if river_mode.uses_u16_strat() {
            rv_e * 2
        } else {
            rv_e
        };
        rv_e * if pcfr { 2 } else { 1 } + s_b
    } else {
        rv_e * if pcfr { 6 } else { 4 }
    };
    ft_b + rv_b
}

#[allow(clippy::too_many_arguments)]
fn paged_plan_bytes(
    spot: &MwSpot,
    layout: &Layout,
    groups: &[Vec<u8>],
    algo: Algorithm,
    river_slots: usize,
    river_mode: RiverMode,
    compact_reach: bool,
) -> (GpuBytes, u64) {
    let mut b = plan_bytes(
        spot,
        layout,
        groups,
        Storage::Compressed,
        algo,
        river_slots,
        river_mode,
        compact_reach,
    );
    let (root_ft, root_rv, card_ft, card_rv) = segment_elements(spot, layout, river_mode);
    let root_b = compressed_slice_bytes(&root_ft, &root_rv, algo, river_mode);
    let mut max_ft = [0u64; NP];
    let mut max_rv = [0u64; NP];
    let mut host_total_ft = [0u64; NP];
    let mut host_total_rv = [0u64; NP];
    for g in groups {
        let mut g_ft = [0u64; NP];
        let mut g_rv = [0u64; NP];
        for &c in g {
            for p in 0..NP {
                g_ft[p] += card_ft[c as usize][p];
                g_rv[p] += card_rv[c as usize][p];
            }
        }
        for p in 0..NP {
            max_ft[p] = max_ft[p].max(g_ft[p]);
            max_rv[p] = max_rv[p].max(g_rv[p]);
            host_total_ft[p] += g_ft[p];
            host_total_rv[p] += g_rv[p];
        }
    }
    let slot_b = compressed_slice_bytes(&max_ft, &max_rv, algo, river_mode);
    let nn = spot.tree.nodes.len() as u64;
    let pcfr = algo == Algorithm::PcfrPlus;
    let scales_b = nn * 4 * NP as u64 * if pcfr { 3 } else { 2 };
    b.arenas = root_b + (RING_SLOTS as u64) * slot_b + scales_b;
    let host_pinned = compressed_slice_bytes(&host_total_ft, &host_total_rv, algo, river_mode);
    (b, host_pinned)
}

fn arena_bytes(
    spot: &MwSpot,
    layout: &Layout,
    storage: Storage,
    algo: Algorithm,
    river_mode: RiverMode,
) -> u64 {
    let e: u64 = layout.data_size.iter().sum();
    let nn = spot.tree.nodes.len() as u64;
    let pcfr = algo == Algorithm::PcfrPlus;
    match storage {
        Storage::F32 => e * if pcfr { 12 } else { 8 },
        Storage::Compressed => {
            let scales = nn * 4 * NP as u64 * if pcfr { 3 } else { 2 };
            if river_mode.is_compact() {
                let ft: u64 = layout.ft_size.iter().sum();
                let rv: u64 = layout.rv_size.iter().sum();
                let ft_b = ft * if pcfr { 6 } else { 4 };
                let rv_reg = rv * if pcfr { 2 } else { 1 };
                let rv_str = rv * if river_mode.uses_u16_strat() { 2 } else { 1 };
                ft_b + rv_reg + rv_str + scales
            } else {
                e * if pcfr { 6 } else { 4 } + scales
            }
        }
    }
}

fn table_bytes(spot: &MwSpot, layout: &Layout, river_slots: usize) -> u64 {
    let nn = spot.tree.nodes.len() as u64;
    // suit permutations: one per chance child, and the hands under each
    let twins = match &layout.twins {
        Some(t) => {
            t.perm.len() as u64
                + (spot.suit_perms.len() * spot.hands.iter().map(Vec::len).sum::<usize>() * 4)
                    as u64
        }
        None => 0,
    };
    // per node: player, na, street (1), offset (8), children start, cdiv, class, river,
    // cfv slot, 3 reach slots, lock offset (8); level lists; chance edges.
    nn * 73
        + spot.tree.children.len() as u64 * 4
        + river_slots as u64 * (2704 * 4 + 53 * 4 * NP as u64)
        + spot.hands.iter().map(|h| h.len() as u64 * 64).sum::<u64>()
        + twins
}

/// Groups first-layer cards so each group's scratch fits `scratch` bytes.
/// None when even single cards do not fit.
fn group_cards(
    layout: &Layout,
    nh: &[usize; NP],
    scratch: u64,
    reach_elem_bytes: usize,
) -> Option<Vec<Vec<u8>>> {
    let nh_max = *nh.iter().max().unwrap() as u64;
    let root_width = layout.root_width.iter().copied().max().unwrap_or(0) as u64;
    let cost = |cards: &[u8]| {
        let (reach, w) = layout.group_bytes(cards, nh, reach_elem_bytes);
        reach + 2 * (w as u64).max(root_width) * nh_max * 4
    };
    let mut groups: Vec<Vec<u8>> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    for c in layout.cards_present() {
        cur.push(c);
        if cost(&cur) > scratch {
            cur.pop();
            if cur.is_empty() {
                return None;
            }
            groups.push(std::mem::take(&mut cur));
            cur.push(c);
            if cost(&cur) > scratch {
                return None;
            }
        }
    }
    if !cur.is_empty() {
        groups.push(cur);
    }
    Some(groups)
}

#[allow(clippy::too_many_arguments)]
fn plan_bytes(
    spot: &MwSpot,
    layout: &Layout,
    groups: &[Vec<u8>],
    storage: Storage,
    algo: Algorithm,
    river_slots: usize,
    river_mode: RiverMode,
    compact_reach: bool,
) -> GpuBytes {
    let nh: [usize; NP] = std::array::from_fn(|k| spot.hands[k].len());
    let nh_max = *nh.iter().max().unwrap() as u64;
    let reach_elem = if compact_reach { 2usize } else { 4usize };
    let mut reach_slots = layout.root_slots;
    let mut width = layout.root_width.iter().copied().max().unwrap_or(0);
    let mut max_group = [0usize; NP];
    for g in groups {
        let mut s = [0usize; NP];
        for &c in g {
            for k in 0..NP {
                s[k] += layout.card_slots[c as usize][k];
            }
        }
        for k in 0..NP {
            max_group[k] = max_group[k].max(s[k]);
        }
        width = width.max(layout.group_bytes(g, &nh, reach_elem).1);
    }
    for k in 0..NP {
        reach_slots[k] += max_group[k];
    }
    GpuBytes {
        arenas: arena_bytes(spot, layout, storage, algo, river_mode),
        reach: (0..NP)
            .map(|k| (reach_slots[k] * nh[k] * reach_elem) as u64)
            .sum(),
        values: (2 * width as u64 + layout.num_roots as u64) * nh_max * 4,
        tables: table_bytes(spot, layout, river_slots),
    }
}

/// How a spot runs within `budget` device bytes: storage, first-layer card
/// groups, memory, and whether arenas are paged via a 2-slot pinned-RAM ring
/// buffer. Prefers resident arenas (f32 unless compact river precision is
/// requested), then falls back to pinned-RAM ring-buffer paging when arenas
/// alone exceed VRAM (or when explicitly requested).
#[allow(clippy::too_many_arguments)]
fn choose(
    spot: &MwSpot,
    layout: &Layout,
    algo: Algorithm,
    budget: u64,
    opts: &MwGpuOptions,
    river_slots: usize,
    river_mode: RiverMode,
    compact_reach: bool,
) -> Result<(Storage, Vec<Vec<u8>>, GpuBytes, bool), String> {
    let nh: [usize; NP] = std::array::from_fn(|k| spot.hands[k].len());
    let nh_max = *nh.iter().max().unwrap() as u64;
    let reach_elem = if compact_reach { 2usize } else { 4usize };
    let all = layout.cards_present();
    let max_na = max_actions(spot);
    let want_paged = opts.paged_arenas.or_else(paged_arenas_from_env);
    let storages: Vec<Storage> = match opts.storage {
        Some(Storage::Compressed) if max_na > MAX_ACTIONS_Q => {
            return Err(format!(
                "compressed GPU arenas support at most {MAX_ACTIONS_Q} actions per node"
            ))
        }
        Some(s) => vec![s],
        None if max_na > MAX_ACTIONS_Q => vec![Storage::F32],
        None if river_mode.is_compact() => vec![Storage::Compressed, Storage::F32],
        None => vec![Storage::F32, Storage::Compressed],
    };
    let mut smallest: Option<GpuBytes> = None;
    if want_paged != Some(true) {
        for &storage in &storages {
            let rm = if storage == Storage::Compressed {
                river_mode
            } else {
                RiverMode::Exact
            };
            let groups: Vec<Vec<u8>> = match opts.max_cards_per_group {
                Some(k) => all.chunks(k.max(1)).map(|c| c.to_vec()).collect(),
                None => {
                    let single: Vec<Vec<u8>> = if all.is_empty() {
                        vec![]
                    } else {
                        vec![all.clone()]
                    };
                    let b = plan_bytes(
                        spot,
                        layout,
                        &single,
                        storage,
                        algo,
                        river_slots,
                        rm,
                        compact_reach,
                    );
                    if b.total() <= budget {
                        single
                    } else {
                        let resident = b.arenas
                            + b.tables
                            + layout
                                .root_slots
                                .iter()
                                .zip(&nh)
                                .map(|(&s, &h)| (s * h * reach_elem) as u64)
                                .sum::<u64>()
                            + layout.num_roots as u64 * nh_max * 4;
                        match budget
                            .checked_sub(resident)
                            .and_then(|scratch| group_cards(layout, &nh, scratch, reach_elem))
                        {
                            Some(g) => g,
                            None => {
                                let singles: Vec<Vec<u8>> = all.iter().map(|&c| vec![c]).collect();
                                let b = plan_bytes(
                                    spot,
                                    layout,
                                    &singles,
                                    storage,
                                    algo,
                                    river_slots,
                                    rm,
                                    compact_reach,
                                );
                                if smallest.map_or(true, |x| b.total() < x.total()) {
                                    smallest = Some(b);
                                }
                                continue;
                            }
                        }
                    }
                }
            };
            let b = plan_bytes(
                spot,
                layout,
                &groups,
                storage,
                algo,
                river_slots,
                rm,
                compact_reach,
            );
            if b.total() <= budget {
                return Ok((storage, groups, b, false));
            }
            if smallest.map_or(true, |x| b.total() < x.total()) {
                smallest = Some(b);
            }
        }
    }

    // Pinned-RAM double-buffered ring-buffer paging: only 2 group slots of
    // compressed arenas live in VRAM at a time, while all G groups live
    // contiguously in page-locked host RAM.
    if want_paged != Some(false) && all.len() >= 2 && max_na <= MAX_ACTIONS_Q {
        let candidates: Vec<usize> = match opts.max_cards_per_group {
            Some(k) => vec![k.max(1).min(all.len() / 2).max(1)],
            None => vec![12, 8, 6, 4, 3, 2, 1],
        };
        let mut best_paged: Option<(Vec<Vec<u8>>, GpuBytes, u64)> = None;
        for k in candidates {
            let groups: Vec<Vec<u8>> = all.chunks(k).map(|c| c.to_vec()).collect();
            if groups.len() < 2 {
                continue;
            }
            let (b, host_pinned) = paged_plan_bytes(
                spot,
                layout,
                &groups,
                algo,
                river_slots,
                river_mode,
                compact_reach,
            );
            if b.total() <= budget {
                best_paged = Some((groups, b, host_pinned));
                break;
            }
            if smallest.map_or(true, |x| b.total() < x.total()) {
                smallest = Some(b);
            }
        }
        if let Some((groups, b, host_pinned)) = best_paged {
            if let Some(avail_mb) = crate::sysmem::avail_mem_mb() {
                let need_mb = host_pinned as f64 / 1e6;
                if need_mb > avail_mb * 0.9 {
                    return Err(format!(
                        "paged GPU arenas need {:.2} GB of pinned host RAM, over 90% of {:.2} GB available RAM",
                        host_pinned as f64 / 1e9,
                        avail_mb / 1e3
                    ));
                }
            }
            return Ok((Storage::Compressed, groups, b, true));
        }
    } else if want_paged == Some(true) {
        return Err(
            "paged GPU arenas require a flop/turn spot with >= 2 first-layer cards and <= 16 actions/node"
                .into(),
        );
    }

    let b = smallest.unwrap_or_default();
    Err(format!(
        "spot needs at least {:.2} GB of GPU memory ({:.2} GB arenas, {:.2} GB reach, {:.2} GB values, {:.2} GB tables); {:.2} GB available",
        b.total() as f64 / 1e9,
        b.arenas as f64 / 1e9,
        b.reach as f64 / 1e9,
        b.values as f64 / 1e9,
        b.tables as f64 / 1e9,
        budget as f64 / 1e9
    ))
}

fn max_actions(spot: &MwSpot) -> usize {
    spot.tree
        .nodes
        .iter()
        .filter(|n| n.kind == KIND_ACTION)
        .map(|n| n.num_children as usize)
        .max()
        .unwrap_or(0)
}

/// Terminal payoff classes and river boards (independent of grouping).
struct Terminals {
    node_class: Vec<i32>,
    node_river: Vec<i32>,
    coef: Vec<f32>,
    /// ICM order coefficients, 6 per player per class (mw_icm_order).
    ocoef: Vec<f32>,
    river_keys: Vec<usize>,
}

fn terminals(spot: &MwSpot, layout: &Layout) -> Terminals {
    let tree = &spot.tree;
    let nn = tree.nodes.len();
    let mut node_class = vec![-1i32; nn];
    let mut node_river = vec![-1i32; nn];
    let mut classes: HashMap<Vec<u32>, i32> = HashMap::new();
    let mut coef: Vec<f32> = Vec::new();
    let mut ocoef: Vec<f32> = Vec::new();
    let mut river_slots: HashMap<usize, i32> = HashMap::new();
    let mut river_keys: Vec<usize> = Vec::new();
    for (n, node) in tree.nodes.iter().enumerate() {
        if (node.kind != KIND_TERM_FOLD && node.kind != KIND_TERM_SHOWDOWN) || !layout.swept(n) {
            continue;
        }
        let mut c27 = [0f32; 27];
        for p in 0..NP {
            let cf = super::eval::basis_coeffs(&spot.payoff_table(node, p));
            for x in 0..3 {
                for y in 0..3 {
                    c27[p * 9 + x * 3 + y] = cf[x][y] as f32;
                }
            }
        }
        // Opponents' order under ICM: above / below p when p is live,
        // over all hands when p has folded (see multiway::icm).
        let mut o18 = [0f32; 18];
        if let (Some(icm), KIND_TERM_SHOWDOWN) = (&spot.icm, node.kind) {
            for p in 0..NP {
                let o = icm.order(node, p);
                let at = if node.live & (1 << p) == 0 {
                    [4, 5, 99, 99]
                } else {
                    [0, 1, 2, 3]
                };
                for k in 0..4 {
                    if at[k] < 6 {
                        o18[p * 6 + at[k]] = o[k] as f32;
                    }
                }
            }
        }
        let key: Vec<u32> = c27.iter().chain(&o18).map(|v| v.to_bits()).collect();
        let next = classes.len() as i32;
        node_class[n] = *classes.entry(key).or_insert_with(|| {
            coef.extend_from_slice(&c27);
            ocoef.extend_from_slice(&o18);
            next
        });
        if node.kind == KIND_TERM_SHOWDOWN {
            let k = spot.river.key(layout.dealt[n].as_slice());
            let next = river_keys.len() as i32;
            node_river[n] = *river_slots.entry(k).or_insert_with(|| {
                river_keys.push(k);
                next
            });
        }
    }
    if coef.is_empty() {
        coef.push(0.0);
        ocoef.push(0.0);
    }
    Terminals {
        node_class,
        node_river,
        coef,
        ocoef,
        river_keys,
    }
}

/// Host-side layout of the tree for the kernels.
struct Plan {
    sweeps: Vec<Sweep>,
    action: Vec<u32>,
    chance: Vec<u32>,
    edge_par: Vec<u32>,
    edge_chi: Vec<u32>,
    edge_card: Vec<u32>,
    fold: Vec<u32>,
    show: Vec<u32>,
    node_player: Vec<i32>,
    node_na: Vec<i32>,
    node_street: Vec<u8>,
    node_off: Vec<u64>,
    node_sweep: Vec<u16>,
    sweep_ft_len: Vec<[usize; NP]>,
    sweep_rv_len: Vec<[usize; NP]>,
    node_cs: Vec<u32>,
    node_cdiv: Vec<f32>,
    node_class: Vec<i32>,
    node_river: Vec<i32>,
    cfv_slot: Vec<u32>,
    cfv_slots: usize,
    reach_slot: [Vec<u32>; NP],
    reach_slots: [usize; NP],
    coef: Vec<f32>,
    ocoef: Vec<f32>,
    srt_off: [Vec<u32>; NP],
    srt_str: [Vec<u32>; NP],
    srt_idx: [Vec<u32>; NP],
    cpos_off: [Vec<u32>; NP],
    cpos: [Vec<u32>; NP],
    rank_pair: Vec<u32>,
    max_sorted: [usize; NP],
}

impl Plan {
    fn build(
        spot: &MwSpot,
        layout: &Layout,
        term: Terminals,
        groups: &[Vec<u8>],
        storage: Storage,
        river_mode: RiverMode,
        paged: bool,
    ) -> Result<Plan, String> {
        let tree = &spot.tree;
        let nn = tree.nodes.len();
        let mut group_of = [usize::MAX; 52];
        for (g, cards) in groups.iter().enumerate() {
            for &c in cards {
                group_of[c as usize] = g;
            }
        }
        // Sweep of each node: 0 = root part, 1 + group.
        let sweep_of = |n: usize| -> usize {
            match layout.seg[n] {
                0 => 0,
                s => 1 + group_of[s as usize - 1],
            }
        };
        let num_sweeps = 1 + groups.len();
        let mut num_levels = vec![0usize; num_sweeps];
        for &n in &layout.order {
            let s = sweep_of(n as usize);
            num_levels[s] = num_levels[s].max(layout.level[n as usize] as usize + 1);
        }

        // cfv slots: index within (sweep, level); halves alternate by level
        // parity; group roots get resident slots after both halves.
        let mut width: Vec<Vec<u32>> = num_levels.iter().map(|&l| vec![0u32; l]).collect();
        let mut cfv_slot = vec![0u32; nn];
        let mut root_idx = vec![u32::MAX; nn];
        let mut roots = 0u32;
        for &n in &layout.order {
            let n = n as usize;
            let s = sweep_of(n);
            let l = layout.level[n] as usize;
            if s > 0 && l == 0 {
                root_idx[n] = roots;
                roots += 1;
            } else {
                cfv_slot[n] = width[s][l];
                width[s][l] += 1;
            }
        }
        let w = width
            .iter()
            .flat_map(|v| v.iter().copied())
            .max()
            .unwrap_or(0);
        for n in 0..nn {
            if root_idx[n] != u32::MAX {
                cfv_slot[n] = 2 * w + root_idx[n];
            } else if layout.level[n] % 2 == 1 {
                cfv_slot[n] += w;
            }
        }

        // Reach slots (BFS order: parents first). The root part counts from
        // 0 with the owner trick; every group counts from the root part's
        // total, sharing one scratch region.
        let mut reach_slot: [Vec<u32>; NP] = std::array::from_fn(|_| vec![0u32; nn]);
        let mut next_slot: Vec<[usize; NP]> = vec![layout.root_slots; num_sweeps];
        next_slot[0] = [1; NP];
        let mut kids: Vec<(usize, bool)> = Vec::new();
        for &n in &layout.order {
            let n = n as usize;
            let node = &tree.nodes[n];
            kids.clear();
            match node.kind {
                KIND_ACTION => kids.extend(
                    (0..node.num_children as usize).map(|a| (tree.child(node, a) as usize, false)),
                ),
                KIND_CHANCE => kids.extend(
                    (0..52usize)
                        .map(|c| tree.children[node.children_start as usize + c])
                        .filter(|&ch| ch != SENTINEL && layout.swept(ch as usize))
                        .map(|ch| (ch as usize, true)),
                ),
                _ => {}
            }
            for &(c, chance) in &kids {
                let s = sweep_of(c);
                for k in 0..NP {
                    if chance || (node.kind == KIND_ACTION && node.player as usize == k) {
                        reach_slot[k][c] = next_slot[s][k] as u32;
                        next_slot[s][k] += 1;
                    } else {
                        reach_slot[k][c] = reach_slot[k][n];
                    }
                }
            }
        }
        let reach_slots: [usize; NP] =
            std::array::from_fn(|k| next_slot.iter().map(|x| x[k]).max().unwrap());

        // Work lists, sweep by sweep, level by level.
        let mut by: Vec<Vec<[Vec<u32>; 4]>> = num_levels
            .iter()
            .map(|&l| (0..l).map(|_| Default::default()).collect())
            .collect();
        let mut edges: Vec<Vec<Vec<(u32, u32, u32)>>> =
            num_levels.iter().map(|&l| vec![Vec::new(); l]).collect();
        let mut entry: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new(); num_sweeps];
        for &n in &layout.order {
            let nu = n as usize;
            let node = &tree.nodes[nu];
            let s = sweep_of(nu);
            let l = layout.level[nu] as usize;
            let k = match node.kind {
                KIND_ACTION => 0,
                KIND_CHANCE => 1,
                KIND_TERM_FOLD => 2,
                KIND_TERM_SHOWDOWN => 3,
                _ => return Err("unknown node kind".into()),
            };
            by[s][l][k].push(n);
            if node.kind == KIND_CHANCE {
                for c in 0..52u32 {
                    let ch = tree.children[node.children_start as usize + c as usize];
                    if ch == SENTINEL || !layout.swept(ch as usize) {
                        continue;
                    }
                    let cs = sweep_of(ch as usize);
                    if cs == s {
                        edges[s][l].push((n, ch, c));
                    } else {
                        entry[cs].push((n, ch, c));
                    }
                }
            }
        }
        let mut lists: [Vec<u32>; 4] = Default::default();
        let (mut edge_par, mut edge_chi, mut edge_card) = (Vec::new(), Vec::new(), Vec::new());
        let mut push_edges = |list: &[(u32, u32, u32)]| {
            let span = Span {
                start: edge_par.len() as i32,
                count: list.len() as i32,
            };
            for &(a, b, c) in list {
                edge_par.push(a);
                edge_chi.push(b);
                edge_card.push(c);
            }
            span
        };
        let mut sweeps = Vec::with_capacity(num_sweeps);
        for s in 0..num_sweeps {
            let mut sw = Sweep {
                entry: push_edges(&entry[s]),
                levels: Vec::new(),
            };
            for l in 0..num_levels[s] {
                let mut spans = [Span::default(); 4];
                for (k, out) in lists.iter_mut().enumerate() {
                    spans[k] = Span {
                        start: out.len() as i32,
                        count: by[s][l][k].len() as i32,
                    };
                    out.extend_from_slice(&by[s][l][k]);
                }
                sw.levels.push(LevelSpans {
                    action: spans[0],
                    chance: spans[1],
                    fold: spans[2],
                    show: spans[3],
                    edge: push_edges(&edges[s][l]),
                });
            }
            sweeps.push(sw);
        }
        let [action, chance, fold, show] = lists;

        let split_rv = storage == Storage::Compressed && river_mode.is_compact();
        let mut node_player = vec![-1i32; nn];
        let mut node_na = vec![0i32; nn];
        let mut node_street = vec![0u8; nn];
        let mut node_off = vec![0u64; nn];
        let mut node_sweep = vec![0u16; nn];
        let mut sweep_ft_len = vec![[0usize; NP]; num_sweeps];
        let mut sweep_rv_len = vec![[0usize; NP]; num_sweeps];
        let mut node_cs = vec![0u32; nn];
        let mut node_cdiv = vec![0f32; nn];
        for (n, node) in tree.nodes.iter().enumerate() {
            node_cs[n] = node.children_start;
            node_street[n] = node.street;
            match node.kind {
                KIND_ACTION => {
                    node_player[n] = node.player as i32;
                    node_na[n] = node.num_children as i32;
                    if paged {
                        if layout.swept(n) {
                            let p = node.player as usize;
                            let sw = sweep_of(n);
                            node_sweep[n] = sw as u16;
                            let len = node.num_children as usize * spot.hands[p].len();
                            if split_rv && node.street >= 2 {
                                node_off[n] = sweep_rv_len[sw][p] as u64;
                                sweep_rv_len[sw][p] += len;
                            } else {
                                node_off[n] = sweep_ft_len[sw][p] as u64;
                                sweep_ft_len[sw][p] += len;
                            }
                        }
                    } else {
                        node_off[n] = if split_rv {
                            if node.street >= 2 {
                                layout.rv_offset[n]
                            } else {
                                layout.ft_offset[n]
                            }
                        } else {
                            layout.data_offset[n]
                        };
                    }
                }
                KIND_CHANCE => node_cdiv[n] = 1.0 / (44 - node.street as i32) as f32,
                _ => {}
            }
        }

        // River boards.
        let mut srt_off: [Vec<u32>; NP] = Default::default();
        let mut srt_str: [Vec<u32>; NP] = Default::default();
        let mut srt_idx: [Vec<u32>; NP] = Default::default();
        let mut cpos_off: [Vec<u32>; NP] = Default::default();
        let mut cpos: [Vec<u32>; NP] = Default::default();
        let mut rank_pair = Vec::with_capacity(term.river_keys.len() * 2704);
        let mut max_sorted = [0usize; NP];
        for &key in &term.river_keys {
            let ev = spot.river.entries[key]
                .as_deref()
                .ok_or("river eval missing")?;
            rank_pair.extend_from_slice(&ev.rank_pair);
            for k in 0..NP {
                srt_off[k].push(srt_str[k].len() as u32);
                let list = &ev.sorted[k];
                max_sorted[k] = max_sorted[k].max(list.len());
                let mut by_card: Vec<Vec<u32>> = vec![Vec::new(); 52];
                for (pos, &(s, i)) in list.iter().enumerate() {
                    srt_str[k].push(s);
                    srt_idx[k].push(i as u32);
                    let h = &spot.hands[k][i as usize];
                    by_card[h.c1 as usize].push(pos as u32);
                    by_card[h.c2 as usize].push(pos as u32);
                }
                for v in by_card {
                    cpos_off[k].push(cpos[k].len() as u32);
                    cpos[k].extend(v);
                }
                cpos_off[k].push(cpos[k].len() as u32);
            }
        }
        for k in 0..NP {
            srt_off[k].push(srt_str[k].len() as u32);
        }

        Ok(Plan {
            sweeps,
            action,
            chance,
            edge_par,
            edge_chi,
            edge_card,
            fold,
            show,
            node_player,
            node_na,
            node_street,
            node_off,
            node_sweep,
            sweep_ft_len,
            sweep_rv_len,
            node_cs,
            node_cdiv,
            node_class: term.node_class,
            node_river: term.node_river,
            cfv_slot,
            cfv_slots: 2 * w as usize + roots as usize,
            reach_slot,
            reach_slots,
            coef: term.coef,
            ocoef: term.ocoef,
            srt_off,
            srt_str,
            srt_idx,
            cpos_off,
            cpos,
            rank_pair,
            max_sorted,
        })
    }
}

/// Device memory a spot needs: (fully resident with f32 arenas, smallest
/// workable plan). The second decides whether the GPU can take it at all.
pub fn estimate_device_bytes(spot: &MwSpot, algo: Algorithm) -> (u64, u64) {
    let Ok(layout) = Layout::build(spot, true) else {
        return (0, 0);
    };
    let rivers = terminals(spot, &layout).river_keys.len();
    let all = layout.cards_present();
    let single: Vec<Vec<u8>> = if all.is_empty() {
        vec![]
    } else {
        vec![all.clone()]
    };
    let full = plan_bytes(
        spot,
        &layout,
        &single,
        Storage::F32,
        algo,
        rivers,
        RiverMode::Exact,
        false,
    )
    .total()
        + HEADROOM;
    let singles: Vec<Vec<u8>> = all.iter().map(|&c| vec![c]).collect();
    let max_na = max_actions(spot);
    let storage = if max_na > MAX_ACTIONS_Q {
        Storage::F32
    } else {
        Storage::Compressed
    };
    let rm = river_mode_from_env();
    let cr = compact_reach_from_env();
    let mut min = plan_bytes(spot, &layout, &singles, storage, algo, rivers, rm, cr).total()
        + HEADROOM;
    if paged_arenas_from_env() != Some(false) && all.len() >= 2 && max_na <= MAX_ACTIONS_Q {
        let (pb, _) = paged_plan_bytes(spot, &layout, &singles, algo, rivers, rm, cr);
        min = min.min(pb.total() + HEADROOM);
    }
    (full, min.min(full))
}

/// Device bytes a solve may plan for. `SOLVER_GPU_MEM_GB` overrides it.
/// On Windows (WDDM) the driver's free-memory figure ignores what the
/// desktop holds and allocations past physical VRAM succeed but page to
/// system RAM, so the budget also keeps 12% of the card free there.
fn device_budget(free: u64, total: u64) -> u64 {
    if let Some(gb) = std::env::var("SOLVER_GPU_MEM_GB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        return (gb * 1e9) as u64;
    }
    let cap = if cfg!(windows) {
        total - total / 8
    } else {
        total
    };
    free.min(cap).saturating_sub(HEADROOM)
}

/// Overrides for tests and tuning.
#[derive(Clone, Debug, Default)]
pub struct MwGpuOptions {
    /// Arena storage on the device (default: f32 when it fits).
    pub storage: Option<Storage>,
    /// Device bytes to plan for (default: free memory minus headroom).
    pub budget_bytes: Option<u64>,
    /// Sweep the subtrees below the first chance layer in groups of at most
    /// this many cards (default: as few groups as fit).
    pub max_cards_per_group: Option<usize>,
    /// Sweep every branch, equivalent suits included.
    pub no_isomorphism: bool,
    /// River action-node (`street >= 2`) precision under `Storage::Compressed`.
    /// `None` uses `SOLVER_RIVER_MODE` (default `Exact`).
    pub river_mode: Option<RiverMode>,
    /// Store `reach` buffers as sqrt-companded `u16` (`reach = (q / 65535)^2`),
    /// halving reach VRAM. `None` uses `SOLVER_COMPACT_REACH` (default `false`).
    pub compact_reach: Option<bool>,
    /// Stream compressed turn/river group arenas through a 2-slot VRAM ring
    /// buffer backed by pinned host RAM so multi-GB trees fit on small GPUs.
    /// `None` uses `SOLVER_PAGED_ARENAS` (default: auto-fallback when resident
    /// arenas exceed the VRAM budget).
    pub paged_arenas: Option<bool>,
}

enum DevRiverStrat {
    U8(CudaSlice<u8>),
    U16(CudaSlice<u16>),
}

impl DevRiverStrat {
    fn ptr(&self, stream: &CudaStream) -> u64 {
        match self {
            Self::U8(s) => ptr(s, stream),
            Self::U16(s) => ptr(s, stream),
        }
    }
}

enum DevReach {
    F32(CudaSlice<f32>),
    U16(CudaSlice<u16>),
}

impl DevReach {
    fn ptr(&self, stream: &CudaStream) -> u64 {
        match self {
            Self::F32(s) => ptr(s, stream),
            Self::U16(s) => ptr(s, stream),
        }
    }
}

struct MwArenaSlice {
    reg: [CudaSlice<i16>; NP],
    str: [CudaSlice<u16>; NP],
    prd: Option<[CudaSlice<i16>; NP]>,
    reg_rv: [CudaSlice<i8>; NP],
    str_rv: [DevRiverStrat; NP],
    prd_rv: Option<[CudaSlice<i8>; NP]>,
}

struct MwPagedHostBufs {
    reg_ft: [PinnedBytes; NP],
    str_ft: [PinnedBytes; NP],
    prd_ft: Option<[PinnedBytes; NP]>,
    reg_rv: [PinnedBytes; NP],
    str_rv: [PinnedBytes; NP],
    prd_rv: Option<[PinnedBytes; NP]>,
    /// Byte offset of group `g` (`0..G`) inside each `*_ft` pinned buffer (`i16`/`u16`, 2 bytes/elem).
    ft_off: [Vec<usize>; NP],
    /// Element count of group `g` (`0..G`) in flop/turn buffers.
    ft_elems: [Vec<usize>; NP],
    /// Byte offset of group `g` (`0..G`) inside `reg_rv`/`prd_rv` (`i8`, 1 byte/elem).
    rv_i8_off: [Vec<usize>; NP],
    /// Byte offset of group `g` (`0..G`) inside `str_rv` (`u8` 1B/elem or `u16` 2B/elem).
    rv_str_off: [Vec<usize>; NP],
    /// Element count of group `g` (`0..G`) in river buffers.
    rv_elems: [Vec<usize>; NP],
}

impl MwPagedHostBufs {
    fn total_bytes(&self) -> u64 {
        let mut b = 0u64;
        for p in 0..NP {
            b += self.reg_ft[p].byte_len() as u64
                + self.str_ft[p].byte_len() as u64
                + self.reg_rv[p].byte_len() as u64
                + self.str_rv[p].byte_len() as u64;
        }
        if let Some(pr) = &self.prd_ft {
            for p in 0..NP {
                b += pr[p].byte_len() as u64;
            }
        }
        if let Some(pr) = &self.prd_rv {
            for p in 0..NP {
                b += pr[p].byte_len() as u64;
            }
        }
        b
    }
}

struct MwPagedArenas {
    root: MwArenaSlice,
    ring: [MwArenaSlice; RING_SLOTS],
    rsc: [CudaSlice<f32>; NP],
    ssc: [CudaSlice<f32>; NP],
    psc: Option<[CudaSlice<f32>; NP]>,
    river_mode: RiverMode,
    host: MwPagedHostBufs,
    dma_stream: Arc<CudaStream>,
    ready_for_compute: [GpuEvent; RING_SLOTS],
    done_compute: [GpuEvent; RING_SLOTS],
    node_off: Vec<u64>,
    node_sweep: Vec<u16>,
}

impl MwPagedArenas {
    fn rv_str_elem_bytes(&self) -> usize {
        if self.river_mode.uses_u16_strat() {
            2
        } else {
            1
        }
    }

    /// Async H2D prefetch for training traversal `p`: uploads all 3 players'
    /// regrets (+ PCFR+ predictions) for `down`, plus traverser `p`'s strategy
    /// sums for `up`.
    fn upload_group_train(&self, g: usize, slot: usize, p: usize) -> Result<(), String> {
        let dst = &self.ring[slot];
        let st = &self.dma_stream;
        let rc = self.river_mode.is_compact();
        for q in 0..NP {
            let ft_b = self.host.ft_elems[q][g] * 2;
            self.host.reg_ft[q].copy_htod_async(
                ptr(&dst.reg[q], st),
                self.host.ft_off[q][g],
                ft_b,
                st,
            )?;
            if rc {
                let rv_b = self.host.rv_elems[q][g];
                self.host.reg_rv[q].copy_htod_async(
                    ptr(&dst.reg_rv[q], st),
                    self.host.rv_i8_off[q][g],
                    rv_b,
                    st,
                )?;
            }
            if let (Some(hp), Some(dp)) = (&self.host.prd_ft, &dst.prd) {
                hp[q].copy_htod_async(ptr(&dp[q], st), self.host.ft_off[q][g], ft_b, st)?;
            }
            if rc {
                if let (Some(hp), Some(dp)) = (&self.host.prd_rv, &dst.prd_rv) {
                    let rv_b = self.host.rv_elems[q][g];
                    hp[q].copy_htod_async(ptr(&dp[q], st), self.host.rv_i8_off[q][g], rv_b, st)?;
                }
            }
        }
        let ft_b = self.host.ft_elems[p][g] * 2;
        self.host.str_ft[p].copy_htod_async(
            ptr(&dst.str[p], st),
            self.host.ft_off[p][g],
            ft_b,
            st,
        )?;
        if rc {
            let rv_sb = self.host.rv_elems[p][g] * self.rv_str_elem_bytes();
            self.host.str_rv[p].copy_htod_async(
                dst.str_rv[p].ptr(st),
                self.host.rv_str_off[p][g],
                rv_sb,
                st,
            )?;
        }
        Ok(())
    }

    /// Async D2H writeback after training traversal `p`: only traverser `p`'s
    /// regrets, strategy sums (and PCFR+ predictions) were mutated.
    fn writeback_group_train(&self, g: usize, slot: usize, p: usize) -> Result<(), String> {
        let src = &self.ring[slot];
        let st = &self.dma_stream;
        let rc = self.river_mode.is_compact();
        let ft_b = self.host.ft_elems[p][g] * 2;
        self.host.reg_ft[p].copy_dtoh_async(
            ptr(&src.reg[p], st),
            self.host.ft_off[p][g],
            ft_b,
            st,
        )?;
        self.host.str_ft[p].copy_dtoh_async(
            ptr(&src.str[p], st),
            self.host.ft_off[p][g],
            ft_b,
            st,
        )?;
        if let (Some(hp), Some(sp)) = (&self.host.prd_ft, &src.prd) {
            hp[p].copy_dtoh_async(ptr(&sp[p], st), self.host.ft_off[p][g], ft_b, st)?;
        }
        if rc {
            let rv_b = self.host.rv_elems[p][g];
            self.host.reg_rv[p].copy_dtoh_async(
                ptr(&src.reg_rv[p], st),
                self.host.rv_i8_off[p][g],
                rv_b,
                st,
            )?;
            let rv_sb = rv_b * self.rv_str_elem_bytes();
            self.host.str_rv[p].copy_dtoh_async(
                src.str_rv[p].ptr(st),
                self.host.rv_str_off[p][g],
                rv_sb,
                st,
            )?;
            if let (Some(hp), Some(sp)) = (&self.host.prd_rv, &src.prd_rv) {
                hp[p].copy_dtoh_async(ptr(&sp[p], st), self.host.rv_i8_off[p][g], rv_b, st)?;
            }
        }
        Ok(())
    }

    /// Async H2D prefetch for evaluation (`exploitability`): only strategy sums
    /// are read by `down(mode=1)` and `up(mode=2)` (zero writeback).
    fn upload_group_eval(&self, g: usize, slot: usize) -> Result<(), String> {
        let dst = &self.ring[slot];
        let st = &self.dma_stream;
        let rc = self.river_mode.is_compact();
        let sb = self.rv_str_elem_bytes();
        for q in 0..NP {
            let ft_b = self.host.ft_elems[q][g] * 2;
            self.host.str_ft[q].copy_htod_async(
                ptr(&dst.str[q], st),
                self.host.ft_off[q][g],
                ft_b,
                st,
            )?;
            if rc {
                let rv_sb = self.host.rv_elems[q][g] * sb;
                self.host.str_rv[q].copy_htod_async(
                    dst.str_rv[q].ptr(st),
                    self.host.rv_str_off[q][g],
                    rv_sb,
                    st,
                )?;
            }
        }
        Ok(())
    }
}

enum DevArenas {
    F32 {
        reg: [CudaSlice<f32>; NP],
        str: [CudaSlice<f32>; NP],
        prd: Option<[CudaSlice<f32>; NP]>,
    },
    Q {
        reg: [CudaSlice<i16>; NP],
        str: [CudaSlice<u16>; NP],
        prd: Option<[CudaSlice<i16>; NP]>,
        reg_rv: [CudaSlice<i8>; NP],
        str_rv: [DevRiverStrat; NP],
        prd_rv: Option<[CudaSlice<i8>; NP]>,
        rsc: [CudaSlice<f32>; NP],
        ssc: [CudaSlice<f32>; NP],
        psc: Option<[CudaSlice<f32>; NP]>,
    },
    PagedQ(Box<MwPagedArenas>),
}

struct Bufs {
    action: CudaSlice<u32>,
    chance: CudaSlice<u32>,
    edge_par: CudaSlice<u32>,
    edge_chi: CudaSlice<u32>,
    edge_card: CudaSlice<u32>,
    fold: CudaSlice<u32>,
    show: CudaSlice<u32>,
    node_player: CudaSlice<i32>,
    node_na: CudaSlice<i32>,
    node_street: CudaSlice<u8>,
    node_off: CudaSlice<u64>,
    node_cs: CudaSlice<u32>,
    node_cdiv: CudaSlice<f32>,
    node_class: CudaSlice<i32>,
    node_river: CudaSlice<i32>,
    children: CudaSlice<u32>,
    cfv_slot: CudaSlice<u32>,
    cfv: CudaSlice<f32>,
    reach_slot: [CudaSlice<u32>; NP],
    reach: [DevReach; NP],
    weights: [CudaSlice<f32>; NP],
    c1: [CudaSlice<u32>; NP],
    c2: [CudaSlice<u32>; NP],
    mask: [CudaSlice<u64>; NP],
    same: [CudaSlice<u32>; NP],
    coef: CudaSlice<f32>,
    ocoef: CudaSlice<f32>,
    srt_off: [CudaSlice<u32>; NP],
    srt_str: [CudaSlice<u32>; NP],
    srt_idx: [CudaSlice<u32>; NP],
    cpos_off: [CudaSlice<u32>; NP],
    cpos: [CudaSlice<u32>; NP],
    rank_pair: CudaSlice<u32>,
    lock_off: CudaSlice<i64>,
    lock_sigma: CudaSlice<f32>,
    /// {pos, neg, strat, iteration bits}
    disc: CudaSlice<f32>,
    arenas: DevArenas,
}

/// Raw device pointer of a buffer. Event tracking is disabled (everything
/// runs on one stream), so the guard carries no synchronization.
fn ptr<T>(s: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    s.device_ptr(stream).0
}

/// Uploads `v`, or `len` zeros when it is empty (kernels never read the
/// arena of a player without decisions, but allocations must be non-empty).
fn upload<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    v: &[T],
    len: usize,
) -> Result<CudaSlice<T>, String> {
    if v.is_empty() {
        stream.alloc_zeros::<T>(len.max(1)).map_err(e)
    } else {
        stream.clone_htod(v).map_err(e)
    }
}

/// Suit isomorphism on the device.
struct DevTwins {
    f_up_chance: CudaFunction,
    /// Suit permutation per chance child (parallel to the children table).
    perm: CudaSlice<u8>,
    /// Each player's hands under every permutation, one after the other.
    hand_perm: [CudaSlice<u32>; NP],
}

pub struct MwGpuSolver {
    pub spot: Arc<MwSpot>,
    pub iteration: u32,
    pub algo: Algorithm,
    pub storage: Storage,
    pub river_mode: RiverMode,
    pub compact_reach: bool,
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    f_copy_root: CudaFunction,
    f_down_action: CudaFunction,
    f_down_action_q: CudaFunction,
    f_down_chance: CudaFunction,
    f_up_fold: CudaFunction,
    f_up_show: CudaFunction,
    /// ICM spots only: corrections for the opponents' order.
    f_icm_order: Option<CudaFunction>,
    f_up_chance: CudaFunction,
    f_up_action: CudaFunction,
    f_up_action_q: CudaFunction,
    sweeps: Vec<Sweep>,
    nh: [i32; NP],
    nh_max: i32,
    max_sorted: [usize; NP],
    show_threads: Option<u32>,
    /// The showdown kernel runs in its lean shared-memory layout.
    show_lean: bool,
    bufs: Bufs,
    use_iso: bool,
    /// None when every branch of the tree is swept.
    twins: Option<DevTwins>,
    /// Where each player's arena lies in the full tree's.
    runs: [Vec<Run>; NP],
    /// Layout node offsets for downloading compact river arenas under suit iso.
    swept: Vec<bool>,
    ft_offset: Vec<u64>,
    rv_offset: Vec<u64>,
    bytes: GpuBytes,
    /// Reach buffers hold current-strategy reaches for every player.
    reach_current: bool,
    graphs: Option<Vec<CudaGraph>>,
    /// Per-kernel wall time and launch count while profiling (no graphs).
    prof: Option<std::cell::RefCell<HashMap<&'static str, (f64, u64)>>>,
}

impl MwGpuSolver {
    /// Fresh solver (zero regrets) for `spot`.
    pub fn new(spot: Arc<MwSpot>, algo: Algorithm) -> Result<MwGpuSolver, String> {
        Self::build(spot, algo, None, &MwGpuOptions::default())
    }

    pub fn with_options(
        spot: Arc<MwSpot>,
        algo: Algorithm,
        opts: &MwGpuOptions,
    ) -> Result<MwGpuSolver, String> {
        Self::build(spot, algo, None, opts)
    }

    /// Continue from a CPU solver's state (any storage; locks unsupported).
    pub fn from_solver(s: &MwSolver) -> Result<MwGpuSolver, String> {
        Self::from_solver_with(s, &MwGpuOptions::default())
    }

    pub fn from_solver_with(s: &MwSolver, opts: &MwGpuOptions) -> Result<MwGpuSolver, String> {
        if !s.locks.is_empty() {
            return Err("the GPU solver does not support node locks yet".into());
        }
        let mut g = Self::build(s.spot.clone(), s.algo, Some(s), opts)?;
        g.iteration = s.iteration;
        Ok(g)
    }

    fn build(
        spot: Arc<MwSpot>,
        algo: Algorithm,
        init: Option<&MwSolver>,
        opts: &MwGpuOptions,
    ) -> Result<MwGpuSolver, String> {
        let use_iso = !opts.no_isomorphism && init.is_none_or(|s| s.use_isomorphism);
        let layout = Layout::build(&spot, use_iso)?;
        let term = terminals(&spot, &layout);
        let ctx = CudaContext::new(0).map_err(e)?;
        let stream = ctx.new_stream().map_err(e)?;
        // One stream: cross-stream event tracking is unnecessary and its
        // events would break graph capture.
        unsafe { ctx.disable_event_tracking() };
        let budget = match opts.budget_bytes {
            Some(b) => b,
            None => {
                let (free, total) = ctx.mem_get_info().map_err(e)?;
                device_budget(free as u64, total as u64)
            }
        };
        let req_river_mode = opts.river_mode.unwrap_or_else(river_mode_from_env);
        let compact_reach = opts.compact_reach.unwrap_or_else(compact_reach_from_env);
        let (storage, groups, bytes, paged) = choose(
            &spot,
            &layout,
            algo,
            budget,
            opts,
            term.river_keys.len(),
            req_river_mode,
            compact_reach,
        )?;
        let river_mode = if storage == Storage::Compressed {
            req_river_mode
        } else {
            RiverMode::Exact
        };
        let plan = Plan::build(&spot, &layout, term, &groups, storage, river_mode, paged)?;
        let runs = layout.runs(&spot);
        let swept: Vec<bool> = (0..spot.tree.nodes.len()).map(|n| layout.swept(n)).collect();
        let ft_offset = layout.ft_offset.clone();
        let rv_offset = layout.rv_offset.clone();

        let (cc_maj, cc_min) = ctx.compute_capability().map_err(e)?;
        let arch: &'static str = Box::leak(format!("compute_{cc_maj}{cc_min}").into_boxed_str());
        static PTX: std::sync::OnceLock<Result<cudarc::nvrtc::Ptx, String>> =
            std::sync::OnceLock::new();
        let ptx = PTX
            .get_or_init(|| {
                cudarc::nvrtc::compile_ptx_with_opts(
                    include_str!("kernels.cu"),
                    cudarc::nvrtc::CompileOptions {
                        arch: Some(arch),
                        ..Default::default()
                    },
                )
                .map_err(e)
            })
            .clone()?;
        let module = ctx.load_module(ptx).map_err(e)?;
        let func = |name: &str| module.load_function(name).map_err(e);
        let f_up_show = func("mw_up_show")?;
        // Always opt in: the kernel's static shared memory counts toward the
        // 48 KB default too. A card may give less than the kernel's fast
        // layout asks for on wide ranges (64 KB a block on 20-series cards,
        // where up to 80 KB is asked): the lean layout then reads the rank
        // table and the card lists where they lie instead of from copies in
        // shared memory. Same numbers, slower reads.
        let show_attr = |lean: bool| {
            let need = (0..NP)
                .map(|p| Self::show_shared_bytes(&plan.max_sorted, p, lean))
                .max()
                .unwrap();
            f_up_show
                .set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    need as i32,
                )
                .map_err(|err| {
                    format!("showdown kernel needs {need} bytes of shared memory: {err:?}")
                })
        };
        let show_lean = if std::env::var("SOLVER_SHOW_LEAN")
            .map(|v| v == "1")
            .unwrap_or(false)
        {
            show_attr(true)?;
            true
        } else if show_attr(false).is_ok() {
            false
        } else {
            show_attr(true)?;
            true
        };
        let f_icm_order = match spot.icm {
            Some(_) => {
                let f = func("mw_icm_order")?;
                let need = (0..NP)
                    .map(|p| Self::icm_order_shared_bytes(&plan.max_sorted, p))
                    .max()
                    .unwrap();
                f.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    need as i32,
                )
                .map_err(|err| {
                    format!("ICM order kernel needs {need} bytes of shared memory: {err:?}")
                })?;
                Some(f)
            }
            None => None,
        };

        let up8 = |v: &[u8]| upload(&stream, v, 1);
        let up32 = |v: &[u32]| upload(&stream, v, 1);
        let upi = |v: &[i32]| upload(&stream, v, 1);
        let up64 = |v: &[u64]| upload(&stream, v, 1);
        let upf = |v: &[f32]| upload(&stream, v, 1);

        let nh: [usize; NP] = std::array::from_fn(|p| spot.hands[p].len());
        let nh_max = *nh.iter().max().unwrap();
        let hands = &spot.hands;
        let c1: [Vec<u32>; NP] =
            std::array::from_fn(|k| hands[k].iter().map(|h| h.c1 as u32).collect());
        let c2: [Vec<u32>; NP] =
            std::array::from_fn(|k| hands[k].iter().map(|h| h.c2 as u32).collect());
        let mask: [Vec<u64>; NP] =
            std::array::from_fn(|k| hands[k].iter().map(|h| h.mask).collect());
        // same[p][j]: hand j of q (first opponent) as a hand of r, if held.
        let same: [Vec<u32>; NP] = std::array::from_fn(|p| {
            let (q, r) = others(p);
            spot.hand_combo[q]
                .iter()
                .map(|&k| {
                    let j = spot.combo_hand[r][k as usize];
                    if j == super::game::NO_HAND {
                        u32::MAX
                    } else {
                        j as u32
                    }
                })
                .collect()
        });

        let arenas = if paged {
            upload_paged_arenas(
                &ctx,
                &stream,
                &spot,
                &layout,
                river_mode,
                algo,
                init,
                &plan.node_off,
                &plan.node_sweep,
                &plan.sweep_ft_len,
                &plan.sweep_rv_len,
            )?
        } else {
            upload_arenas(
                &stream,
                &spot,
                &layout,
                &runs,
                storage,
                river_mode,
                algo,
                init,
            )?
        };
        let alloc_reach = |len: usize| -> Result<DevReach, String> {
            if compact_reach {
                Ok(DevReach::U16(
                    stream.alloc_zeros::<u16>(len.max(1)).map_err(e)?,
                ))
            } else {
                Ok(DevReach::F32(
                    stream.alloc_zeros::<f32>(len.max(1)).map_err(e)?,
                ))
            }
        };
        let twins = match &layout.twins {
            Some(t) => {
                let flat = |k: usize| -> Vec<u32> {
                    let perms = spot.hand_perm[k].iter();
                    perms.flatten().map(|&j| j as u32).collect()
                };
                Some(DevTwins {
                    f_up_chance: func("mw_up_chance_iso")?,
                    perm: stream.clone_htod(&t.perm).map_err(e)?,
                    hand_perm: [up32(&flat(0))?, up32(&flat(1))?, up32(&flat(2))?],
                })
            }
            None => None,
        };
        let nn = spot.tree.nodes.len();
        let bufs = Bufs {
            action: up32(&plan.action)?,
            chance: up32(&plan.chance)?,
            edge_par: up32(&plan.edge_par)?,
            edge_chi: up32(&plan.edge_chi)?,
            edge_card: up32(&plan.edge_card)?,
            fold: up32(&plan.fold)?,
            show: up32(&plan.show)?,
            node_player: upi(&plan.node_player)?,
            node_na: upi(&plan.node_na)?,
            node_street: up8(&plan.node_street)?,
            node_off: up64(&plan.node_off)?,
            node_cs: up32(&plan.node_cs)?,
            node_cdiv: upf(&plan.node_cdiv)?,
            node_class: upi(&plan.node_class)?,
            node_river: upi(&plan.node_river)?,
            children: up32(layout.children(&spot))?,
            cfv_slot: up32(&plan.cfv_slot)?,
            cfv: stream
                .alloc_zeros::<f32>(plan.cfv_slots.max(1) * nh_max)
                .map_err(e)?,
            reach_slot: [
                up32(&plan.reach_slot[0])?,
                up32(&plan.reach_slot[1])?,
                up32(&plan.reach_slot[2])?,
            ],
            reach: [
                alloc_reach(plan.reach_slots[0] * nh[0])?,
                alloc_reach(plan.reach_slots[1] * nh[1])?,
                alloc_reach(plan.reach_slots[2] * nh[2])?,
            ],
            weights: [
                upf(&spot.weights[0])?,
                upf(&spot.weights[1])?,
                upf(&spot.weights[2])?,
            ],
            c1: [up32(&c1[0])?, up32(&c1[1])?, up32(&c1[2])?],
            c2: [up32(&c2[0])?, up32(&c2[1])?, up32(&c2[2])?],
            mask: [up64(&mask[0])?, up64(&mask[1])?, up64(&mask[2])?],
            same: [up32(&same[0])?, up32(&same[1])?, up32(&same[2])?],
            coef: upf(&plan.coef)?,
            ocoef: upf(&plan.ocoef)?,
            srt_off: [
                up32(&plan.srt_off[0])?,
                up32(&plan.srt_off[1])?,
                up32(&plan.srt_off[2])?,
            ],
            srt_str: [
                up32(&plan.srt_str[0])?,
                up32(&plan.srt_str[1])?,
                up32(&plan.srt_str[2])?,
            ],
            srt_idx: [
                up32(&plan.srt_idx[0])?,
                up32(&plan.srt_idx[1])?,
                up32(&plan.srt_idx[2])?,
            ],
            cpos_off: [
                up32(&plan.cpos_off[0])?,
                up32(&plan.cpos_off[1])?,
                up32(&plan.cpos_off[2])?,
            ],
            cpos: [
                up32(&plan.cpos[0])?,
                up32(&plan.cpos[1])?,
                up32(&plan.cpos[2])?,
            ],
            rank_pair: up32(&plan.rank_pair)?,
            lock_off: stream.clone_htod(&vec![-1i64; nn]).map_err(e)?,
            lock_sigma: stream.alloc_zeros::<f32>(1).map_err(e)?,
            disc: stream.alloc_zeros::<f32>(4).map_err(e)?,
            arenas,
        };

        Ok(MwGpuSolver {
            iteration: 0,
            algo,
            storage,
            river_mode,
            compact_reach,
            f_copy_root: func("mw_copy_root")?,
            f_down_action: func("mw_down_action")?,
            f_down_action_q: func("mw_down_action_q")?,
            f_down_chance: func("mw_down_chance")?,
            f_up_fold: func("mw_up_fold")?,
            f_up_show,
            f_icm_order,
            f_up_chance: func("mw_up_chance")?,
            f_up_action: func("mw_up_action")?,
            f_up_action_q: func("mw_up_action_q")?,
            sweeps: plan.sweeps,
            nh: nh.map(|x| x as i32),
            nh_max: nh_max as i32,
            max_sorted: plan.max_sorted,
            show_lean,
            show_threads: std::env::var("SOLVER_SHOW_THREADS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|t| (t + 31) / 32 * 32)
                .filter(|&t| (32..=256).contains(&t)),
            bufs,
            use_iso,
            twins,
            runs,
            swept,
            ft_offset,
            rv_offset,
            bytes,
            reach_current: false,
            graphs: None,
            prof: None,
            spot,
            _ctx: ctx,
            stream,
            _module: module,
        })
    }

    /// Dynamic shared memory of the showdown kernel for traverser p: the
    /// fast layout, or the lean one without the copies of the rank table
    /// and the card lists (see `mw_up_show`).
    fn show_shared_bytes(max_sorted: &[usize; NP], p: usize, lean: bool) -> usize {
        let (q, r) = others(p);
        if lean {
            (2 * 2704 + 4 * max_sorted[q] + 3 * max_sorted[r]) * 4
        } else {
            (3 * 2704 + 6 * max_sorted[q] + 5 * max_sorted[r]) * 4
        }
    }

    /// Dynamic shared memory of the ICM order kernel for traverser p.
    fn icm_order_shared_bytes(max_sorted: &[usize; NP], p: usize) -> usize {
        let (q, r) = others(p);
        (2 * 2704 + 3 * max_sorted[q] + 9 * max_sorted[r]) * 4
    }

    pub fn device_bytes(&self) -> u64 {
        self.bytes.total()
    }

    /// Groups the subtrees below the first chance layer are swept in.
    pub fn num_groups(&self) -> usize {
        self.sweeps.len() - 1
    }

    pub fn is_paged(&self) -> bool {
        matches!(self.bufs.arenas, DevArenas::PagedQ(_))
    }

    pub fn pinned_host_bytes(&self) -> u64 {
        match &self.bufs.arenas {
            DevArenas::PagedQ(pg) => pg.host.total_bytes(),
            _ => 0,
        }
    }

    pub fn describe(&self) -> String {
        let s = match (self.storage, self.river_mode) {
            (Storage::F32, _) => "f32",
            (Storage::Compressed, RiverMode::Exact) => "16-bit",
            (Storage::Compressed, RiverMode::I8RegretU16Strat) => "16-bit (i8/u16 river)",
            (Storage::Compressed, RiverMode::CompactSqrt) => "16-bit (i8/u8 sqrt river)",
        };
        let reach = if self.compact_reach { ", u16 reach" } else { "" };
        let pg = if self.is_paged() {
            format!(
                ", paged ({:.2} GB pinned RAM)",
                self.pinned_host_bytes() as f64 / 1e9
            )
        } else {
            String::new()
        };
        let groups = match self.num_groups() {
            0 | 1 => String::new(),
            g => format!(", {g} card groups"),
        };
        format!(
            "CUDA, {s} arenas{reach}{pg}, {:.2} GB on the GPU{groups}",
            self.device_bytes() as f64 / 1e9
        )
    }

    /// Time every kernel (synchronizing around each launch; CUDA graphs
    /// are dropped while on). For tuning only.
    pub fn set_profiling(&mut self, on: bool) {
        self.prof = on.then(Default::default);
        self.graphs = None;
    }

    /// Kernel name, seconds and launches since profiling started, slowest
    /// first.
    pub fn profile(&self) -> Vec<(&'static str, f64, u64)> {
        let mut v: Vec<_> = match &self.prof {
            Some(p) => p.borrow().iter().map(|(&k, &(t, n))| (k, t, n)).collect(),
            None => Vec::new(),
        };
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    fn timed(
        &self,
        name: &'static str,
        f: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(prof) = &self.prof else { return f() };
        self.stream.synchronize().map_err(e)?;
        let t = std::time::Instant::now();
        f()?;
        self.stream.synchronize().map_err(e)?;
        let mut p = prof.borrow_mut();
        let x = p.entry(name).or_insert((0.0, 0));
        x.0 += t.elapsed().as_secs_f64();
        x.1 += 1;
        Ok(())
    }

    fn cfg(blocks: i32, shared: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: shared as u32,
        }
    }

    fn p<T>(&self, s: &CudaSlice<T>) -> u64 {
        ptr(s, &self.stream)
    }

    fn copy_root(&self) -> Result<(), String> {
        let b = &self.bufs;
        let [nh0, nh1, nh2] = self.nh;
        let ru16 = self.compact_reach as i32;
        self.timed("copy_root", || {
            launch!(
                self.stream,
                &self.f_copy_root,
                Self::cfg(8, 0),
                [
                    self.p(&b.weights[0]),
                    self.p(&b.weights[1]),
                    self.p(&b.weights[2]),
                    b.reach[0].ptr(&self.stream),
                    b.reach[1].ptr(&self.stream),
                    b.reach[2].ptr(&self.stream),
                    ru16,
                    nh0,
                    nh1,
                    nh2,
                ]
            )
        })
    }

    fn down_edges(&self, sp: Span, only: i32) -> Result<(), String> {
        if sp.count == 0 {
            return Ok(());
        }
        let b = &self.bufs;
        let [nh0, nh1, nh2] = self.nh;
        let ru16 = self.compact_reach as i32;
        self.timed("down_chance", || {
            launch!(
                self.stream,
                &self.f_down_chance,
                Self::cfg(sp.count, 0),
                [
                    self.p(&b.edge_par),
                    self.p(&b.edge_chi),
                    self.p(&b.edge_card),
                    sp.start,
                    sp.count,
                    only,
                    self.p(&b.reach_slot[0]),
                    self.p(&b.reach_slot[1]),
                    self.p(&b.reach_slot[2]),
                    self.p(&b.mask[0]),
                    self.p(&b.mask[1]),
                    self.p(&b.mask[2]),
                    b.reach[0].ptr(&self.stream),
                    b.reach[1].ptr(&self.stream),
                    b.reach[2].ptr(&self.stream),
                    ru16,
                    nh0,
                    nh1,
                    nh2,
                ]
            )
        })
    }

    /// Down sweep of one sweep. mode 0 uses current strategies, 1 average
    /// strategies. only >= 0 recomputes just that player's reach.
    fn down(&self, s: usize, mode: i32, only: i32) -> Result<(), String> {
        self.down_with_slot(s, mode, only, 0)
    }

    fn down_with_slot(&self, s: usize, mode: i32, only: i32, slot: usize) -> Result<(), String> {
        let b = &self.bufs;
        let [nh0, nh1, nh2] = self.nh;
        let ru16 = self.compact_reach as i32;
        let rm = self.river_mode.kernel_code();
        let reach = [
            b.reach[0].ptr(&self.stream),
            b.reach[1].ptr(&self.stream),
            b.reach[2].ptr(&self.stream),
        ];
        let null = 0u64;
        let sw = &self.sweeps[s];
        self.down_edges(sw.entry, only)?;
        for ls in &sw.levels {
            let sp = ls.action;
            if sp.count > 0 {
                match &b.arenas {
                    DevArenas::F32 { reg, str, prd } => {
                        let pr = |k: usize| prd.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        self.timed("down_action", || {
                            launch!(
                                self.stream,
                                &self.f_down_action,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    mode,
                                    only,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.children),
                                    self.p(&b.reach_slot[0]),
                                    self.p(&b.reach_slot[1]),
                                    self.p(&b.reach_slot[2]),
                                    self.p(&reg[0]),
                                    self.p(&reg[1]),
                                    self.p(&reg[2]),
                                    pr(0),
                                    pr(1),
                                    pr(2),
                                    self.p(&str[0]),
                                    self.p(&str[1]),
                                    self.p(&str[2]),
                                    self.p(&b.lock_sigma),
                                    self.p(&b.lock_off),
                                    reach[0],
                                    reach[1],
                                    reach[2],
                                    ru16,
                                    nh0,
                                    nh1,
                                    nh2,
                                ]
                            )
                        })?;
                    }
                    DevArenas::Q {
                        reg,
                        str,
                        prd,
                        reg_rv,
                        str_rv,
                        prd_rv,
                        rsc,
                        psc,
                        ..
                    } => {
                        let pr = |k: usize| prd.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        let prr = |k: usize| prd_rv.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        let ps = |k: usize| psc.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        self.timed("down_action_q", || {
                            launch!(
                                self.stream,
                                &self.f_down_action_q,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    mode,
                                    only,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.node_street),
                                    rm,
                                    self.p(&b.children),
                                    self.p(&b.reach_slot[0]),
                                    self.p(&b.reach_slot[1]),
                                    self.p(&b.reach_slot[2]),
                                    self.p(&reg[0]),
                                    self.p(&reg[1]),
                                    self.p(&reg[2]),
                                    pr(0),
                                    pr(1),
                                    pr(2),
                                    self.p(&str[0]),
                                    self.p(&str[1]),
                                    self.p(&str[2]),
                                    self.p(&reg_rv[0]),
                                    self.p(&reg_rv[1]),
                                    self.p(&reg_rv[2]),
                                    prr(0),
                                    prr(1),
                                    prr(2),
                                    str_rv[0].ptr(&self.stream),
                                    str_rv[1].ptr(&self.stream),
                                    str_rv[2].ptr(&self.stream),
                                    self.p(&rsc[0]),
                                    self.p(&rsc[1]),
                                    self.p(&rsc[2]),
                                    ps(0),
                                    ps(1),
                                    ps(2),
                                    reach[0],
                                    reach[1],
                                    reach[2],
                                    ru16,
                                    nh0,
                                    nh1,
                                    nh2,
                                ]
                            )
                        })?;
                    }
                    DevArenas::PagedQ(pg) => {
                        let sl = if s == 0 { &pg.root } else { &pg.ring[slot] };
                        let pr = |k: usize| sl.prd.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        let prr =
                            |k: usize| sl.prd_rv.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        let ps = |k: usize| pg.psc.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        self.timed("down_action_q", || {
                            launch!(
                                self.stream,
                                &self.f_down_action_q,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    mode,
                                    only,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.node_street),
                                    rm,
                                    self.p(&b.children),
                                    self.p(&b.reach_slot[0]),
                                    self.p(&b.reach_slot[1]),
                                    self.p(&b.reach_slot[2]),
                                    self.p(&sl.reg[0]),
                                    self.p(&sl.reg[1]),
                                    self.p(&sl.reg[2]),
                                    pr(0),
                                    pr(1),
                                    pr(2),
                                    self.p(&sl.str[0]),
                                    self.p(&sl.str[1]),
                                    self.p(&sl.str[2]),
                                    self.p(&sl.reg_rv[0]),
                                    self.p(&sl.reg_rv[1]),
                                    self.p(&sl.reg_rv[2]),
                                    prr(0),
                                    prr(1),
                                    prr(2),
                                    sl.str_rv[0].ptr(&self.stream),
                                    sl.str_rv[1].ptr(&self.stream),
                                    sl.str_rv[2].ptr(&self.stream),
                                    self.p(&pg.rsc[0]),
                                    self.p(&pg.rsc[1]),
                                    self.p(&pg.rsc[2]),
                                    ps(0),
                                    ps(1),
                                    ps(2),
                                    reach[0],
                                    reach[1],
                                    reach[2],
                                    ru16,
                                    nh0,
                                    nh1,
                                    nh2,
                                ]
                            )
                        })?;
                    }
                }
            }
            self.down_edges(ls.edge, only)?;
        }
        Ok(())
    }

    /// Up sweep of one sweep for traverser p. mode 0: CFR update, 1: best
    /// response, 2: average strategy. The root's values end in cfv slot 0.
    fn up(&self, s: usize, p: usize, mode: i32) -> Result<(), String> {
        self.up_with_slot(s, p, mode, 0)
    }

    fn up_with_slot(&self, s: usize, p: usize, mode: i32, slot: usize) -> Result<(), String> {
        let b = &self.bufs;
        let (q, r) = others(p);
        let (pi, qi, ri) = (p as i32, q as i32, r as i32);
        let (nh_p, nh_q, nh_r, nh_max) = (self.nh[p], self.nh[q], self.nh[r], self.nh_max);
        let fold_shared = 2 * 2704 * 4;
        let show_shared = Self::show_shared_bytes(&self.max_sorted, p, self.show_lean);
        // One thread per hand of p in whole warps, at most 256 (the kernel's
        // launch bound; SOLVER_SHOW_THREADS overrides, for tuning).
        let show_threads = self
            .show_threads
            .unwrap_or(((nh_p as u32 + 31) / 32 * 32).clamp(64, 256));
        let null = 0u64;
        let ru16 = self.compact_reach as i32;
        let rm = self.river_mode.kernel_code();
        for ls in self.sweeps[s].levels.iter().rev() {
            let sp = ls.fold;
            if sp.count > 0 {
                self.timed("up_fold", || {
                    launch!(
                        self.stream,
                        &self.f_up_fold,
                        Self::cfg(sp.count, fold_shared),
                        [
                            self.p(&b.fold),
                            sp.start,
                            sp.count,
                            pi,
                            qi,
                            ri,
                            self.p(&b.node_class),
                            self.p(&b.coef),
                            self.p(&b.reach_slot[q]),
                            self.p(&b.reach_slot[r]),
                            b.reach[q].ptr(&self.stream),
                            b.reach[r].ptr(&self.stream),
                            self.p(&b.c1[p]),
                            self.p(&b.c2[p]),
                            self.p(&b.c1[q]),
                            self.p(&b.c2[q]),
                            self.p(&b.c1[r]),
                            self.p(&b.c2[r]),
                            self.p(&b.same[p]),
                            self.p(&b.cfv_slot),
                            self.p(&b.cfv),
                            nh_p,
                            nh_q,
                            nh_r,
                            nh_max,
                            ru16,
                        ]
                    )
                })?;
            }
            let sp = ls.show;
            if sp.count > 0 {
                let cfg = LaunchConfig {
                    grid_dim: (sp.count as u32, 1, 1),
                    block_dim: (show_threads, 1, 1),
                    shared_mem_bytes: show_shared as u32,
                };
                self.timed("up_show", || {
                    launch!(
                        self.stream,
                        &self.f_up_show,
                        cfg,
                        [
                            self.p(&b.show),
                            sp.start,
                            sp.count,
                            pi,
                            qi,
                            ri,
                            self.p(&b.node_class),
                            self.p(&b.coef),
                            self.p(&b.node_river),
                            self.p(&b.reach_slot[q]),
                            self.p(&b.reach_slot[r]),
                            b.reach[q].ptr(&self.stream),
                            b.reach[r].ptr(&self.stream),
                            self.p(&b.srt_off[p]),
                            self.p(&b.srt_str[p]),
                            self.p(&b.srt_idx[p]),
                            self.p(&b.srt_off[q]),
                            self.p(&b.srt_str[q]),
                            self.p(&b.srt_idx[q]),
                            self.p(&b.srt_off[r]),
                            self.p(&b.srt_str[r]),
                            self.p(&b.srt_idx[r]),
                            self.p(&b.cpos_off[q]),
                            self.p(&b.cpos[q]),
                            self.p(&b.cpos_off[r]),
                            self.p(&b.cpos[r]),
                            self.p(&b.rank_pair),
                            self.p(&b.c1[p]),
                            self.p(&b.c2[p]),
                            self.p(&b.c1[q]),
                            self.p(&b.c2[q]),
                            self.p(&b.c1[r]),
                            self.p(&b.c2[r]),
                            self.p(&b.same[p]),
                            self.p(&b.cfv_slot),
                            self.p(&b.cfv),
                            nh_p,
                            nh_q,
                            nh_r,
                            nh_max,
                            self.show_lean as i32,
                            ru16,
                        ]
                    )
                })?;
                if let Some(f) = &self.f_icm_order {
                    let cfg = LaunchConfig {
                        grid_dim: (sp.count as u32, 1, 1),
                        block_dim: (show_threads, 1, 1),
                        shared_mem_bytes: Self::icm_order_shared_bytes(&self.max_sorted, p) as u32,
                    };
                    self.timed("icm_order", || {
                        launch!(
                            self.stream,
                            f,
                            cfg,
                            [
                                self.p(&b.show),
                                sp.start,
                                sp.count,
                                pi,
                                self.p(&b.node_class),
                                self.p(&b.ocoef),
                                self.p(&b.node_river),
                                self.p(&b.reach_slot[q]),
                                self.p(&b.reach_slot[r]),
                                b.reach[q].ptr(&self.stream),
                                b.reach[r].ptr(&self.stream),
                                self.p(&b.srt_off[p]),
                                self.p(&b.srt_str[p]),
                                self.p(&b.srt_idx[p]),
                                self.p(&b.srt_off[q]),
                                self.p(&b.srt_str[q]),
                                self.p(&b.srt_idx[q]),
                                self.p(&b.srt_off[r]),
                                self.p(&b.srt_str[r]),
                                self.p(&b.srt_idx[r]),
                                self.p(&b.cpos_off[q]),
                                self.p(&b.cpos[q]),
                                self.p(&b.cpos_off[r]),
                                self.p(&b.cpos[r]),
                                self.p(&b.rank_pair),
                                self.p(&b.c1[p]),
                                self.p(&b.c2[p]),
                                self.p(&b.c1[q]),
                                self.p(&b.c2[q]),
                                self.p(&b.c1[r]),
                                self.p(&b.c2[r]),
                                self.p(&b.cfv_slot),
                                self.p(&b.cfv),
                                nh_q,
                                nh_r,
                                nh_max,
                                ru16,
                            ]
                        )
                    })?;
                }
            }
            let sp = ls.chance;
            if sp.count > 0 {
                self.timed("up_chance", || match &self.twins {
                    None => launch!(
                        self.stream,
                        &self.f_up_chance,
                        Self::cfg(sp.count, 0),
                        [
                            self.p(&b.chance),
                            sp.start,
                            sp.count,
                            self.p(&b.node_cs),
                            self.p(&b.children),
                            self.p(&b.node_cdiv),
                            self.p(&b.mask[p]),
                            self.p(&b.cfv_slot),
                            self.p(&b.cfv),
                            nh_p,
                            nh_max,
                        ]
                    ),
                    Some(t) => launch!(
                        self.stream,
                        &t.f_up_chance,
                        Self::cfg(sp.count, 0),
                        [
                            self.p(&b.chance),
                            sp.start,
                            sp.count,
                            self.p(&b.node_cs),
                            self.p(&b.children),
                            self.p(&t.perm),
                            self.p(&t.hand_perm[p]),
                            self.p(&b.node_cdiv),
                            self.p(&b.mask[p]),
                            self.p(&b.cfv_slot),
                            self.p(&b.cfv),
                            nh_p,
                            nh_max,
                        ]
                    ),
                })?;
            }
            let sp = ls.action;
            if sp.count > 0 {
                match &b.arenas {
                    DevArenas::F32 { reg, str, prd } => {
                        let prd = prd.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        self.timed("up_action", || {
                            launch!(
                                self.stream,
                                &self.f_up_action,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    pi,
                                    mode,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.children),
                                    self.p(&reg[p]),
                                    prd,
                                    self.p(&str[p]),
                                    self.p(&b.lock_sigma),
                                    self.p(&b.lock_off),
                                    self.p(&b.reach_slot[p]),
                                    b.reach[p].ptr(&self.stream),
                                    self.p(&b.disc),
                                    self.p(&b.cfv_slot),
                                    self.p(&b.cfv),
                                    nh_p,
                                    nh_max,
                                    ru16,
                                ]
                            )
                        })?;
                    }
                    DevArenas::Q {
                        reg,
                        str,
                        prd,
                        reg_rv,
                        str_rv,
                        prd_rv,
                        rsc,
                        ssc,
                        psc,
                    } => {
                        let prd = prd.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        let prd_rv = prd_rv.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        let psc = psc.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        self.timed("up_action_q", || {
                            launch!(
                                self.stream,
                                &self.f_up_action_q,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    pi,
                                    mode,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.node_street),
                                    rm,
                                    self.p(&b.children),
                                    self.p(&reg[p]),
                                    prd,
                                    self.p(&str[p]),
                                    self.p(&rsc[p]),
                                    psc,
                                    self.p(&ssc[p]),
                                    self.p(&reg_rv[p]),
                                    prd_rv,
                                    str_rv[p].ptr(&self.stream),
                                    self.p(&b.reach_slot[p]),
                                    b.reach[p].ptr(&self.stream),
                                    self.p(&b.disc),
                                    self.p(&b.cfv_slot),
                                    self.p(&b.cfv),
                                    nh_p,
                                    nh_max,
                                    ru16,
                                ]
                            )
                        })?;
                    }
                    DevArenas::PagedQ(pg) => {
                        let sl = if s == 0 { &pg.root } else { &pg.ring[slot] };
                        let prd = sl.prd.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        let prd_rv = sl.prd_rv.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        let psc = pg.psc.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        self.timed("up_action_q", || {
                            launch!(
                                self.stream,
                                &self.f_up_action_q,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    pi,
                                    mode,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.node_street),
                                    rm,
                                    self.p(&b.children),
                                    self.p(&sl.reg[p]),
                                    prd,
                                    self.p(&sl.str[p]),
                                    self.p(&pg.rsc[p]),
                                    psc,
                                    self.p(&pg.ssc[p]),
                                    self.p(&sl.reg_rv[p]),
                                    prd_rv,
                                    sl.str_rv[p].ptr(&self.stream),
                                    self.p(&b.reach_slot[p]),
                                    b.reach[p].ptr(&self.stream),
                                    self.p(&b.disc),
                                    self.p(&b.cfv_slot),
                                    self.p(&b.cfv),
                                    nh_p,
                                    nh_max,
                                    ru16,
                                ]
                            )
                        })?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Group reaches persist between traversals only with a single resident group.
    fn groups_resident(&self) -> bool {
        self.sweeps.len() <= 2 && !self.is_paged()
    }

    /// Whole-tree down sweep for every player (only root when paged; group
    /// reaches are recomputed per group during `traversal` / `eval_values`).
    fn down_all(&self, mode: i32) -> Result<(), String> {
        self.copy_root()?;
        if self.is_paged() {
            return self.down_with_slot(0, mode, -1, 0);
        }
        for s in 0..self.sweeps.len() {
            self.down(s, mode, -1)?;
        }
        Ok(())
    }

    /// Traversal p of one iteration: refresh the reach of the player updated
    /// last, then the CFR up sweep (groups first, then the root part).
    fn traversal(&self, p: usize) -> Result<(), String> {
        let refresh = ((p + 2) % NP) as i32;
        if let DevArenas::PagedQ(pg) = &self.bufs.arenas {
            self.down_with_slot(0, 0, refresh, 0)?;
            let ng = self.sweeps.len().saturating_sub(1);
            if ng > 0 {
                pg.upload_group_train(0, 0, p)?;
                pg.ready_for_compute[0].record(&pg.dma_stream)?;
                for g in 0..ng {
                    let slot = g & 1;
                    let next = g + 1;
                    if next < ng {
                        let nslot = next & 1;
                        pg.upload_group_train(next, nslot, p)?;
                        pg.ready_for_compute[nslot].record(&pg.dma_stream)?;
                    }
                    pg.ready_for_compute[slot].wait(&self.stream)?;
                    self.down_with_slot(g + 1, 0, -1, slot)?;
                    self.up_with_slot(g + 1, p, 0, slot)?;
                    pg.done_compute[slot].record(&self.stream)?;
                    pg.done_compute[slot].wait(&pg.dma_stream)?;
                    pg.writeback_group_train(g, slot, p)?;
                }
            }
            return self.up_with_slot(0, p, 0, 0);
        }
        self.down(0, 0, refresh)?;
        let group_only = if self.groups_resident() { refresh } else { -1 };
        for s in 1..self.sweeps.len() {
            self.down(s, 0, group_only)?;
            self.up(s, p, 0)?;
        }
        self.up(0, p, 0)
    }

    pub fn iterate(&mut self) -> Result<(), String> {
        self.iteration += 1;
        let d = Discounts::for_iteration(self.algo, self.iteration);
        self.stream
            .memcpy_htod(
                &[d.pos, d.neg, d.strat, f32::from_bits(self.iteration)],
                &mut self.bufs.disc,
            )
            .map_err(e)?;
        if !self.reach_current {
            self.down_all(0)?;
            self.reach_current = true;
        }
        if self.graphs.is_none() && self.iteration > 1 && self.prof.is_none() && !self.is_paged() {
            // The first iteration ran eagerly (module JIT, lazy loading);
            // capture the three traversals. Kernels read the discounts and
            // the iteration from device memory, so the graphs stay valid.
            let mut graphs = Vec::with_capacity(NP);
            for p in 0..NP {
                self.stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                    .map_err(e)?;
                let res = self.traversal(p);
                let g = self
                    .stream
                    .end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
                    .map_err(e)?;
                res?;
                graphs.push(g.ok_or("graph capture failed")?);
            }
            self.graphs = Some(graphs);
        }
        match &self.graphs {
            Some(gs) => {
                for g in gs {
                    g.launch().map_err(e)?;
                }
            }
            None => {
                for p in 0..NP {
                    self.traversal(p)?;
                }
            }
        }
        Ok(())
    }

    /// Waits for queued work (both compute and DMA streams when paged).
    pub fn synchronize(&self) -> Result<(), String> {
        self.stream.synchronize().map_err(e)?;
        if let DevArenas::PagedQ(pg) = &self.bufs.arenas {
            pg.dma_stream.synchronize().map_err(e)?;
        }
        Ok(())
    }

    fn root_values(&self, p: usize) -> Result<Vec<f32>, String> {
        let nh = self.nh[p] as usize;
        // The root is level 0, slot 0.
        let view = self.bufs.cfv.slice(0..nh);
        let mut out = vec![0f32; nh];
        self.stream.memcpy_dtoh(&view, &mut out).map_err(e)?;
        Ok(out)
    }

    /// Root values for traverser p under the average strategies (mode 1: p
    /// best responds, 2: p plays its average).
    fn eval_values(&self, p: usize, mode: i32) -> Result<Vec<f32>, String> {
        if let DevArenas::PagedQ(pg) = &self.bufs.arenas {
            let ng = self.sweeps.len().saturating_sub(1);
            if ng > 0 {
                pg.upload_group_eval(0, 0)?;
                pg.ready_for_compute[0].record(&pg.dma_stream)?;
                for g in 0..ng {
                    let slot = g & 1;
                    let next = g + 1;
                    if next < ng {
                        let nslot = next & 1;
                        pg.upload_group_eval(next, nslot)?;
                        pg.ready_for_compute[nslot].record(&pg.dma_stream)?;
                    }
                    pg.ready_for_compute[slot].wait(&self.stream)?;
                    self.down_with_slot(g + 1, 1, -1, slot)?;
                    self.up_with_slot(g + 1, p, mode, slot)?;
                    pg.done_compute[slot].record(&self.stream)?;
                    pg.done_compute[slot].wait(&pg.dma_stream)?;
                }
            }
            self.up_with_slot(0, p, mode, 0)?;
            return self.root_values(p);
        }
        for s in 1..self.sweeps.len() {
            if !self.groups_resident() {
                self.down(s, 1, -1)?;
            }
            self.up(s, p, mode)?;
        }
        self.up(0, p, mode)?;
        self.root_values(p)
    }

    /// Root EVs and best-response gaps (chips) under the average strategy,
    /// computed on the device. Matches `MwSolver::exploitability`.
    pub fn exploitability(&mut self) -> Result<([f64; NP], [f64; NP]), String> {
        let (best, avg) = self.root_values_all()?;
        let denom = self.spot.root_triple_mass();
        let mut evs = [0f64; NP];
        let mut gaps = [0f64; NP];
        for p in 0..NP {
            let w = &self.spot.weights[p];
            let dot = |v: &[f32]| {
                w.iter()
                    .zip(v)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>()
                    / denom
            };
            let br = dot(&best[p]);
            let ev = dot(&avg[p]);
            evs[p] = ev;
            gaps[p] = (br - ev).max(0.0);
        }
        Ok((evs, gaps))
    }

    /// Every player's counterfactual value per hand at the root under the
    /// average strategies: (when that player best responds, when it plays
    /// its own average). The same numbers as `MwSolver::node_values(0, ..)`
    /// with the range weights as reaches, without downloading the arenas.
    pub fn root_values_all(&mut self) -> Result<([Vec<f32>; NP], [Vec<f32>; NP]), String> {
        self.reach_current = false;
        self.copy_root()?;
        self.down(0, 1, -1)?;
        if self.groups_resident() {
            for s in 1..self.sweeps.len() {
                self.down(s, 1, -1)?;
            }
        }
        let mut best: [Vec<f32>; NP] = Default::default();
        let mut avg: [Vec<f32>; NP] = Default::default();
        for p in 0..NP {
            best[p] = self.eval_values(p, 1)?;
            avg[p] = self.eval_values(p, 2)?;
        }
        Ok((best, avg))
    }

    pub fn progress(&mut self, elapsed: f64) -> Result<MwProgress, String> {
        let (evs, gaps) = self.exploitability()?;
        let mean = gaps.iter().sum::<f64>() / NP as f64;
        Ok(MwProgress {
            iteration: self.iteration,
            gaps,
            evs,
            exploit_chips: mean,
            exploit_pct_pot: mean / self.spot.tree.config.starting_pot * 100.0,
            elapsed_secs: elapsed,
        })
    }

    /// Downloads the arenas into a CPU solver (same storage as the device)
    /// for queries, saves or further CPU iterations. Under suit isomorphism
    /// the branches not swept stay empty until `ensure_symmetric`.
    pub fn to_cpu(&self) -> Result<MwSolver, String> {
        let mut s = MwSolver::new(self.spot.clone(), self.storage);
        s.algo = self.algo;
        s.iteration = self.iteration;
        s.use_isomorphism = self.use_iso;
        if self.twins.is_some() {
            s.mark_sym_dirty();
        }
        let ds = self.spot.tree.data_size;
        let nn = self.spot.tree.nodes.len();
        let st = &self.stream;
        let mut preds: Option<[Store; NP]> = None;
        match &self.bufs.arenas {
            DevArenas::F32 { reg, str, prd } => {
                let get = |dev: &CudaSlice<f32>, store: &mut Store, p: usize| {
                    let Store::F32(buf) = store else {
                        unreachable!()
                    };
                    download(st, dev, &self.runs[p], buf.as_mut_slice())
                };
                for p in 0..NP {
                    get(&reg[p], &mut s.regrets[p], p)?;
                    get(&str[p], &mut s.strat[p], p)?;
                }
                if let Some(pr) = prd {
                    let mut host: [Store; NP] = std::array::from_fn(|p| Store::f32(ds[p]));
                    for p in 0..NP {
                        get(&pr[p], &mut host[p], p)?;
                    }
                    preds = Some(host);
                }
            }
            DevArenas::Q {
                reg,
                str,
                prd,
                reg_rv,
                str_rv,
                prd_rv,
                rsc,
                ssc,
                psc,
            } => {
                if !self.river_mode.is_compact() {
                    let signed =
                        |dev: &CudaSlice<i16>, sc: &CudaSlice<f32>, store: &mut Store, p: usize| {
                            let Store::I16 { q, scale } = store else {
                                unreachable!()
                            };
                            download(st, dev, &self.runs[p], q.as_mut_slice())?;
                            st.memcpy_dtoh(&sc.slice(0..nn), scale.as_mut_slice())
                                .map_err(e)
                        };
                    for p in 0..NP {
                        signed(&reg[p], &rsc[p], &mut s.regrets[p], p)?;
                        let Store::U16 { q, scale } = &mut s.strat[p] else {
                            unreachable!()
                        };
                        download(st, &str[p], &self.runs[p], q.as_mut_slice())?;
                        st.memcpy_dtoh(&ssc[p].slice(0..nn), scale.as_mut_slice())
                            .map_err(e)?;
                    }
                    if let (Some(pr), Some(ps)) = (prd, psc) {
                        let mut host: [Store; NP] = std::array::from_fn(|p| Store::i16(ds[p], nn));
                        for p in 0..NP {
                            signed(&pr[p], &ps[p], &mut host[p], p)?;
                        }
                        preds = Some(host);
                    }
                } else {
                    let download_signed = |ft_dev: &CudaSlice<i16>,
                                           rv_dev: &CudaSlice<i8>,
                                           sc_dev: &CudaSlice<f32>,
                                           store: &mut Store,
                                           p: usize|
                     -> Result<(), String> {
                        let ft_h = st.clone_dtoh(ft_dev).map_err(e)?;
                        let rv_h = st.clone_dtoh(rv_dev).map_err(e)?;
                        let sc_h = st.clone_dtoh(&sc_dev.slice(0..nn)).map_err(e)?;
                        let nh = self.spot.hands[p].len();
                        let mut fbuf = Vec::new();
                        for (ni, node) in self.spot.tree.nodes.iter().enumerate() {
                            if node.kind != KIND_ACTION
                                || node.player as usize != p
                                || !self.swept[ni]
                            {
                                continue;
                            }
                            let len = node.num_children as usize * nh;
                            if node.street >= 2 {
                                let d_off = self.rv_offset[ni] as usize;
                                let max_v = sc_h[ni];
                                fbuf.resize(len, 0.0);
                                if max_v > 0.0 && max_v.is_finite() {
                                    for (dst, &q8) in
                                        fbuf.iter_mut().zip(rv_h[d_off..d_off + len].iter())
                                    {
                                        let t = q8 as f32 * (1.0 / 127.0);
                                        *dst = t * t.abs() * max_v;
                                    }
                                } else {
                                    fbuf.fill(0.0);
                                }
                                unsafe {
                                    store.write_f32(ni as u32, node.data_offset, len, &fbuf);
                                }
                            } else {
                                let Store::I16 { q, scale } = store else {
                                    unreachable!()
                                };
                                let d_off = self.ft_offset[ni] as usize;
                                unsafe {
                                    q.slice(node.data_offset, len)
                                        .copy_from_slice(&ft_h[d_off..d_off + len]);
                                    scale.write_at(ni, sc_h[ni]);
                                }
                            }
                        }
                        Ok(())
                    };
                    for p in 0..NP {
                        download_signed(&reg[p], &reg_rv[p], &rsc[p], &mut s.regrets[p], p)?;
                        let ft_h = st.clone_dtoh(&str[p]).map_err(e)?;
                        let (rv_u8, rv_u16) = match &str_rv[p] {
                            DevRiverStrat::U8(b) => (st.clone_dtoh(b).map_err(e)?, Vec::new()),
                            DevRiverStrat::U16(b) => (Vec::new(), st.clone_dtoh(b).map_err(e)?),
                        };
                        let sc_h = st.clone_dtoh(&ssc[p].slice(0..nn)).map_err(e)?;
                        let nh = self.spot.hands[p].len();
                        let mut fbuf = Vec::new();
                        for (ni, node) in self.spot.tree.nodes.iter().enumerate() {
                            if node.kind != KIND_ACTION
                                || node.player as usize != p
                                || !self.swept[ni]
                            {
                                continue;
                            }
                            let len = node.num_children as usize * nh;
                            if node.street >= 2 {
                                let d_off = self.rv_offset[ni] as usize;
                                if self.river_mode.uses_u16_strat() {
                                    let Store::U16 { q, scale } = &mut s.strat[p] else {
                                        unreachable!()
                                    };
                                    unsafe {
                                        q.slice(node.data_offset, len)
                                            .copy_from_slice(&rv_u16[d_off..d_off + len]);
                                        scale.write_at(ni, sc_h[ni]);
                                    }
                                } else {
                                    let max_v = sc_h[ni];
                                    fbuf.resize(len, 0.0);
                                    if max_v > 0.0 && max_v.is_finite() {
                                        for (dst, &q8) in
                                            fbuf.iter_mut().zip(rv_u8[d_off..d_off + len].iter())
                                        {
                                            let t = q8 as f32 * (1.0 / 255.0);
                                            *dst = t * t * max_v;
                                        }
                                    } else {
                                        fbuf.fill(0.0);
                                    }
                                    unsafe {
                                        s.strat[p].write_f32(
                                            ni as u32,
                                            node.data_offset,
                                            len,
                                            &fbuf,
                                        );
                                    }
                                }
                            } else {
                                let Store::U16 { q, scale } = &mut s.strat[p] else {
                                    unreachable!()
                                };
                                let d_off = self.ft_offset[ni] as usize;
                                unsafe {
                                    q.slice(node.data_offset, len)
                                        .copy_from_slice(&ft_h[d_off..d_off + len]);
                                    scale.write_at(ni, sc_h[ni]);
                                }
                            }
                        }
                    }
                    if let (Some(pr), Some(pr_rv), Some(ps)) = (prd, prd_rv, psc) {
                        let mut host: [Store; NP] = std::array::from_fn(|p| Store::i16(ds[p], nn));
                        for p in 0..NP {
                            download_signed(&pr[p], &pr_rv[p], &ps[p], &mut host[p], p)?;
                        }
                        preds = Some(host);
                    }
                }
            }
            DevArenas::PagedQ(pg) => {
                // Wait for all async writebacks into pinned host RAM.
                self.stream.synchronize().map_err(e)?;
                pg.dma_stream.synchronize().map_err(e)?;
                let rc = pg.river_mode.is_compact();
                let u16_s = pg.river_mode.uses_u16_strat();

                let unpack_signed = |p: usize,
                                     root_ft: &CudaSlice<i16>,
                                     root_rv: &CudaSlice<i8>,
                                     host_ft: &PinnedBytes,
                                     host_rv: &PinnedBytes,
                                     sc_dev: &CudaSlice<f32>,
                                     dst: &mut Store|
                 -> Result<(), String> {
                    if ds[p] == 0 {
                        return Ok(());
                    }
                    let sc_h = st.clone_dtoh(&sc_dev.slice(0..nn)).map_err(e)?;
                    let r_ft = st.clone_dtoh(root_ft).map_err(e)?;
                    let r_rv = if rc {
                        st.clone_dtoh(root_rv).map_err(e)?
                    } else {
                        Vec::new()
                    };
                    let Store::I16 { q, scale } = dst else {
                        unreachable!()
                    };
                    let qdst = q.as_mut_slice();
                    let sdst = scale.as_mut_slice();
                    let nh = self.spot.hands[p].len();
                    for (ni, node) in self.spot.tree.nodes.iter().enumerate() {
                        if node.kind != KIND_ACTION || node.player as usize != p || !self.swept[ni]
                        {
                            continue;
                        }
                        sdst[ni] = sc_h[ni];
                        let k = node.num_children as usize * nh;
                        let h_off = node.data_offset as usize;
                        let d_off = pg.node_off[ni] as usize;
                        let sw = pg.node_sweep[ni] as usize;
                        if rc && node.street >= 2 {
                            let src_rv: &[i8] = if sw == 0 {
                                &r_rv[d_off..d_off + k]
                            } else {
                                let g = sw - 1;
                                let gslice = unsafe {
                                    host_rv.slice_at::<i8>(
                                        pg.host.rv_i8_off[p][g],
                                        pg.host.rv_elems[p][g],
                                    )
                                };
                                &gslice[d_off..d_off + k]
                            };
                            for (dst_e, &q8) in
                                qdst[h_off..h_off + k].iter_mut().zip(src_rv.iter())
                            {
                                let t = q8 as f32 * (1.0 / 127.0);
                                *dst_e = (t * t.abs() * 32767.0).round() as i16;
                            }
                        } else {
                            let src_ft: &[i16] = if sw == 0 {
                                &r_ft[d_off..d_off + k]
                            } else {
                                let g = sw - 1;
                                let gslice = unsafe {
                                    host_ft.slice_at::<i16>(
                                        pg.host.ft_off[p][g],
                                        pg.host.ft_elems[p][g],
                                    )
                                };
                                &gslice[d_off..d_off + k]
                            };
                            qdst[h_off..h_off + k].copy_from_slice(src_ft);
                        }
                    }
                    Ok(())
                };

                for p in 0..NP {
                    unpack_signed(
                        p,
                        &pg.root.reg[p],
                        &pg.root.reg_rv[p],
                        &pg.host.reg_ft[p],
                        &pg.host.reg_rv[p],
                        &pg.rsc[p],
                        &mut s.regrets[p],
                    )?;
                    if ds[p] == 0 {
                        continue;
                    }
                    let sc_h = st.clone_dtoh(&pg.ssc[p].slice(0..nn)).map_err(e)?;
                    let r_ft = st.clone_dtoh(&pg.root.str[p]).map_err(e)?;
                    let (r_rv_u8, r_rv_u16) = if rc {
                        match &pg.root.str_rv[p] {
                            DevRiverStrat::U8(buf) => (st.clone_dtoh(buf).map_err(e)?, Vec::new()),
                            DevRiverStrat::U16(buf) => (Vec::new(), st.clone_dtoh(buf).map_err(e)?),
                        }
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    let Store::U16 { q, scale } = &mut s.strat[p] else {
                        unreachable!()
                    };
                    let qdst = q.as_mut_slice();
                    let sdst = scale.as_mut_slice();
                    let nh = self.spot.hands[p].len();
                    for (ni, node) in self.spot.tree.nodes.iter().enumerate() {
                        if node.kind != KIND_ACTION || node.player as usize != p || !self.swept[ni]
                        {
                            continue;
                        }
                        sdst[ni] = sc_h[ni];
                        let k = node.num_children as usize * nh;
                        let h_off = node.data_offset as usize;
                        let d_off = pg.node_off[ni] as usize;
                        let sw = pg.node_sweep[ni] as usize;
                        if rc && node.street >= 2 {
                            if u16_s {
                                let src: &[u16] = if sw == 0 {
                                    &r_rv_u16[d_off..d_off + k]
                                } else {
                                    let g = sw - 1;
                                    let gslice = unsafe {
                                        pg.host.str_rv[p].slice_at::<u16>(
                                            pg.host.rv_str_off[p][g],
                                            pg.host.rv_elems[p][g],
                                        )
                                    };
                                    &gslice[d_off..d_off + k]
                                };
                                qdst[h_off..h_off + k].copy_from_slice(src);
                            } else {
                                let src: &[u8] = if sw == 0 {
                                    &r_rv_u8[d_off..d_off + k]
                                } else {
                                    let g = sw - 1;
                                    let gslice = unsafe {
                                        pg.host.str_rv[p].slice_at::<u8>(
                                            pg.host.rv_str_off[p][g],
                                            pg.host.rv_elems[p][g],
                                        )
                                    };
                                    &gslice[d_off..d_off + k]
                                };
                                for (dst_e, &q8) in
                                    qdst[h_off..h_off + k].iter_mut().zip(src.iter())
                                {
                                    let t = q8 as f32 * (1.0 / 255.0);
                                    *dst_e = (t * t * 65535.0).round() as u16;
                                }
                            }
                        } else {
                            let src_ft: &[u16] = if sw == 0 {
                                &r_ft[d_off..d_off + k]
                            } else {
                                let g = sw - 1;
                                let gslice = unsafe {
                                    pg.host.str_ft[p].slice_at::<u16>(
                                        pg.host.ft_off[p][g],
                                        pg.host.ft_elems[p][g],
                                    )
                                };
                                &gslice[d_off..d_off + k]
                            };
                            qdst[h_off..h_off + k].copy_from_slice(src_ft);
                        }
                    }
                }
                if let (Some(r_prd), Some(r_prd_rv), Some(h_prd), Some(h_prd_rv), Some(psc_dev)) = (
                    &pg.root.prd,
                    &pg.root.prd_rv,
                    &pg.host.prd_ft,
                    &pg.host.prd_rv,
                    &pg.psc,
                ) {
                    let mut host: [Store; NP] = std::array::from_fn(|p| Store::i16(ds[p], nn));
                    for p in 0..NP {
                        unpack_signed(
                            p,
                            &r_prd[p],
                            &r_prd_rv[p],
                            &h_prd[p],
                            &h_prd_rv[p],
                            &psc_dev[p],
                            &mut host[p],
                        )?;
                    }
                    preds = Some(host);
                }
            }
        }
        s.preds = preds.map(Box::new);
        Ok(s)
    }
}

/// Entries moved at once between a device arena and the scattered parts of
/// the host's.
const STAGE: usize = 16 << 20;

/// Copies one player's device arena to its places in the full tree's arena.
fn download<T: DeviceRepr + Copy + Default>(
    stream: &Arc<CudaStream>,
    dev: &CudaSlice<T>,
    runs: &[Run],
    host: &mut [T],
) -> Result<(), String> {
    if let [r] = runs {
        // One piece (always so without suit isomorphism): straight across.
        return stream
            .memcpy_dtoh(
                &dev.slice(r.dev..r.dev + r.len),
                &mut host[r.host..r.host + r.len],
            )
            .map_err(e);
    }
    let total = runs.last().map_or(0, |r| r.dev + r.len);
    let mut stage = vec![T::default(); STAGE.min(total)];
    let mut at = 0;
    for from in (0..total).step_by(STAGE) {
        let to = (from + STAGE).min(total);
        stream
            .memcpy_dtoh(&dev.slice(from..to), &mut stage[..to - from])
            .map_err(e)?;
        while let Some(r) = runs.get(at).filter(|r| r.dev < to) {
            let (a, b) = (r.dev.max(from), (r.dev + r.len).min(to));
            host[r.host + a - r.dev..r.host + b - r.dev]
                .copy_from_slice(&stage[a - from..b - from]);
            if r.dev + r.len > to {
                break; // the rest of this run comes with the next piece
            }
            at += 1;
        }
    }
    Ok(())
}

/// The parts of a full arena that the device holds, in device order.
fn gather<T: Copy>(runs: &[Run], host: &[T]) -> Vec<T> {
    let mut v = Vec::with_capacity(runs.iter().map(|r| r.len).sum());
    for r in runs {
        v.extend_from_slice(&host[r.host..r.host + r.len]);
    }
    v
}

/// Uploads one player's arena, held in the full tree's layout.
fn upload_runs<T: DeviceRepr + ValidAsZeroBits + Copy>(
    stream: &Arc<CudaStream>,
    runs: &[Run],
    host: &[T],
) -> Result<CudaSlice<T>, String> {
    match runs {
        [r] => upload(stream, &host[r.host..r.host + r.len], 1),
        _ => upload(stream, &gather(runs, host), 1),
    }
}

/// Allocate pinned-RAM group arenas + 2-slot double-buffered VRAM ring buffers
/// + permanently-resident root (`s = 0`) arenas and per-node scale arrays.
#[allow(clippy::too_many_arguments)]
fn upload_paged_arenas(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    spot: &MwSpot,
    layout: &Layout,
    river_mode: RiverMode,
    algo: Algorithm,
    init: Option<&MwSolver>,
    node_off: &[u64],
    node_sweep: &[u16],
    sweep_ft_len: &[[usize; NP]],
    sweep_rv_len: &[[usize; NP]],
) -> Result<DevArenas, String> {
    let nn = spot.tree.nodes.len();
    let pcfr = algo == Algorithm::PcfrPlus;
    let rc = river_mode.is_compact();
    let u16_s = river_mode.uses_u16_strat();
    let rv_str_b = if u16_s { 2usize } else { 1usize };
    let ng = sweep_ft_len.len().saturating_sub(1);
    let source = |p: usize, which: usize| -> Option<&Store> {
        let s = init?;
        let store = match which {
            0 => &s.regrets[p],
            1 => &s.strat[p],
            _ => &s.preds.as_ref()?[p],
        };
        if store.is_blank() {
            None
        } else {
            Some(store)
        }
    };

    // Layout pinned host buffers across groups g = 0..ng (256-byte aligned slices).
    let mut ft_off: [Vec<usize>; NP] = std::array::from_fn(|_| Vec::with_capacity(ng));
    let mut ft_elems: [Vec<usize>; NP] = std::array::from_fn(|_| Vec::with_capacity(ng));
    let mut rv_i8_off: [Vec<usize>; NP] = std::array::from_fn(|_| Vec::with_capacity(ng));
    let mut rv_str_off: [Vec<usize>; NP] = std::array::from_fn(|_| Vec::with_capacity(ng));
    let mut rv_elems: [Vec<usize>; NP] = std::array::from_fn(|_| Vec::with_capacity(ng));
    let mut ft_total_b = [0usize; NP];
    let mut rv_i8_total_b = [0usize; NP];
    let mut rv_str_total_b = [0usize; NP];
    let mut max_ft = [0usize; NP];
    let mut max_rv = [0usize; NP];
    for g in 0..ng {
        for p in 0..NP {
            let fe = sweep_ft_len[g + 1][p];
            let re = sweep_rv_len[g + 1][p];
            ft_off[p].push(ft_total_b[p]);
            ft_elems[p].push(fe);
            ft_total_b[p] += align_up(fe * 2, 256);
            rv_i8_off[p].push(rv_i8_total_b[p]);
            rv_str_off[p].push(rv_str_total_b[p]);
            rv_elems[p].push(re);
            rv_i8_total_b[p] += align_up(re, 256);
            rv_str_total_b[p] += align_up(re * rv_str_b, 256);
            max_ft[p] = max_ft[p].max(fe);
            max_rv[p] = max_rv[p].max(re);
        }
    }

    let mut reg_ft: [PinnedBytes; NP] = [
        PinnedBytes::new_zeroed(ctx, ft_total_b[0])?,
        PinnedBytes::new_zeroed(ctx, ft_total_b[1])?,
        PinnedBytes::new_zeroed(ctx, ft_total_b[2])?,
    ];
    let mut str_ft: [PinnedBytes; NP] = [
        PinnedBytes::new_zeroed(ctx, ft_total_b[0])?,
        PinnedBytes::new_zeroed(ctx, ft_total_b[1])?,
        PinnedBytes::new_zeroed(ctx, ft_total_b[2])?,
    ];
    let mut prd_ft: Option<[PinnedBytes; NP]> = if pcfr {
        Some([
            PinnedBytes::new_zeroed(ctx, ft_total_b[0])?,
            PinnedBytes::new_zeroed(ctx, ft_total_b[1])?,
            PinnedBytes::new_zeroed(ctx, ft_total_b[2])?,
        ])
    } else {
        None
    };
    let mut reg_rv: [PinnedBytes; NP] = [
        PinnedBytes::new_zeroed(ctx, if rc { rv_i8_total_b[0] } else { 1 })?,
        PinnedBytes::new_zeroed(ctx, if rc { rv_i8_total_b[1] } else { 1 })?,
        PinnedBytes::new_zeroed(ctx, if rc { rv_i8_total_b[2] } else { 1 })?,
    ];
    let mut str_rv: [PinnedBytes; NP] = [
        PinnedBytes::new_zeroed(ctx, if rc { rv_str_total_b[0] } else { 1 })?,
        PinnedBytes::new_zeroed(ctx, if rc { rv_str_total_b[1] } else { 1 })?,
        PinnedBytes::new_zeroed(ctx, if rc { rv_str_total_b[2] } else { 1 })?,
    ];
    let mut prd_rv: Option<[PinnedBytes; NP]> = if pcfr {
        Some([
            PinnedBytes::new_zeroed(ctx, if rc { rv_i8_total_b[0] } else { 1 })?,
            PinnedBytes::new_zeroed(ctx, if rc { rv_i8_total_b[1] } else { 1 })?,
            PinnedBytes::new_zeroed(ctx, if rc { rv_i8_total_b[2] } else { 1 })?,
        ])
    } else {
        None
    };

    let mut rsc: [Vec<f32>; NP] = std::array::from_fn(|_| vec![0f32; nn]);
    let mut ssc: [Vec<f32>; NP] = std::array::from_fn(|_| vec![0f32; nn]);
    let mut psc: Option<[Vec<f32>; NP]> = if pcfr {
        Some(std::array::from_fn(|_| vec![0f32; nn]))
    } else {
        None
    };

    let quant_i8_sqrt = |v: f32, max_v: f32| -> i8 {
        if v == 0.0 || v.is_nan() || !(max_v > 0.0) {
            return 0;
        }
        let av = v.abs();
        if av >= max_v {
            return if v > 0.0 { 127 } else { -127 };
        }
        let q = ((av / max_v).sqrt() * 127.0).round() as i32;
        let q = q.min(127) as i8;
        if v > 0.0 {
            q
        } else {
            -q
        }
    };

    let mut root_reg_ft: [Vec<i16>; NP] =
        std::array::from_fn(|p| vec![0i16; sweep_ft_len[0][p]]);
    let mut root_reg_rv: [Vec<i8>; NP] =
        std::array::from_fn(|p| vec![0i8; if rc { sweep_rv_len[0][p] } else { 0 }]);
    let mut root_str_ft: [Vec<u16>; NP] =
        std::array::from_fn(|p| vec![0u16; sweep_ft_len[0][p]]);
    let mut root_str_rv_u8: [Vec<u8>; NP] =
        std::array::from_fn(|p| vec![0u8; if rc && !u16_s { sweep_rv_len[0][p] } else { 0 }]);
    let mut root_str_rv_u16: [Vec<u16>; NP] =
        std::array::from_fn(|p| vec![0u16; if rc && u16_s { sweep_rv_len[0][p] } else { 0 }]);
    let mut root_prd_ft: [Vec<i16>; NP] =
        std::array::from_fn(|p| vec![0i16; if pcfr { sweep_ft_len[0][p] } else { 0 }]);
    let mut root_prd_rv: [Vec<i8>; NP] =
        std::array::from_fn(|p| vec![0i8; if pcfr && rc { sweep_rv_len[0][p] } else { 0 }]);

    let fill_signed = |p: usize,
                       which: usize,
                       dst_sc: &mut [f32],
                       r_ft: &mut [i16],
                       r_rv: &mut [i8],
                       h_ft: &mut PinnedBytes,
                       h_rv: &mut PinnedBytes| {
        let Some(store) = source(p, which) else {
            return;
        };
        let nh = spot.hands[p].len();
        let mut buf = Vec::new();
        for (ni, node) in spot.tree.nodes.iter().enumerate() {
            if node.kind != KIND_ACTION || node.player as usize != p || !layout.swept(ni) {
                continue;
            }
            let k = node.num_children as usize * nh;
            let d_off = node_off[ni] as usize;
            let sw = node_sweep[ni] as usize;
            buf.resize(k, 0.0);
            unsafe { store.read_f32(ni as u32, node.data_offset, k, &mut buf) };
            if rc && node.street >= 2 {
                let max_v = buf
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite())
                    .fold(0f32, |m, x| m.max(x.abs()));
                dst_sc[ni] = max_v;
                let dst_slice: &mut [i8] = if sw == 0 {
                    &mut r_rv[d_off..d_off + k]
                } else {
                    let g = sw - 1;
                    let gslice =
                        unsafe { h_rv.slice_at_mut::<i8>(rv_i8_off[p][g], rv_elems[p][g]) };
                    &mut gslice[d_off..d_off + k]
                };
                for (dst_e, &v) in dst_slice.iter_mut().zip(buf.iter()) {
                    *dst_e = quant_i8_sqrt(v, max_v);
                }
            } else {
                let dst_slice: &mut [i16] = if sw == 0 {
                    &mut r_ft[d_off..d_off + k]
                } else {
                    let g = sw - 1;
                    let gslice =
                        unsafe { h_ft.slice_at_mut::<i16>(ft_off[p][g], ft_elems[p][g]) };
                    &mut gslice[d_off..d_off + k]
                };
                dst_sc[ni] = crate::store::encode_i16(&buf, dst_slice);
            }
        }
    };

    for p in 0..NP {
        fill_signed(
            p,
            0,
            &mut rsc[p],
            &mut root_reg_ft[p],
            &mut root_reg_rv[p],
            &mut reg_ft[p],
            &mut reg_rv[p],
        );
        if pcfr {
            fill_signed(
                p,
                2,
                &mut psc.as_mut().unwrap()[p],
                &mut root_prd_ft[p],
                &mut root_prd_rv[p],
                &mut prd_ft.as_mut().unwrap()[p],
                &mut prd_rv.as_mut().unwrap()[p],
            );
        }
        if let Some(store) = source(p, 1) {
            let nh = spot.hands[p].len();
            let mut buf = Vec::new();
            for (ni, node) in spot.tree.nodes.iter().enumerate() {
                if node.kind != KIND_ACTION || node.player as usize != p || !layout.swept(ni) {
                    continue;
                }
                let k = node.num_children as usize * nh;
                let d_off = node_off[ni] as usize;
                let sw = node_sweep[ni] as usize;
                buf.resize(k, 0.0);
                unsafe { store.read_f32(ni as u32, node.data_offset, k, &mut buf) };
                if rc && node.street >= 2 {
                    if u16_s {
                        let dst_slice: &mut [u16] = if sw == 0 {
                            &mut root_str_rv_u16[p][d_off..d_off + k]
                        } else {
                            let g = sw - 1;
                            let gslice = unsafe {
                                str_rv[p].slice_at_mut::<u16>(rv_str_off[p][g], rv_elems[p][g])
                            };
                            &mut gslice[d_off..d_off + k]
                        };
                        ssc[p][ni] = crate::store::encode_u16(&buf, dst_slice);
                    } else {
                        let max_v = buf
                            .iter()
                            .copied()
                            .filter(|x| x.is_finite() && *x > 0.0)
                            .fold(0f32, f32::max);
                        ssc[p][ni] = max_v;
                        let dst_slice: &mut [u8] = if sw == 0 {
                            &mut root_str_rv_u8[p][d_off..d_off + k]
                        } else {
                            let g = sw - 1;
                            let gslice = unsafe {
                                str_rv[p].slice_at_mut::<u8>(rv_str_off[p][g], rv_elems[p][g])
                            };
                            &mut gslice[d_off..d_off + k]
                        };
                        for (dst_e, &v) in dst_slice.iter_mut().zip(buf.iter()) {
                            *dst_e = if !(max_v > 0.0) || v <= 0.0 || v.is_nan() {
                                0u8
                            } else if v >= max_v {
                                255u8
                            } else {
                                ((v / max_v).sqrt() * 255.0).round().clamp(0.0, 255.0) as u8
                            };
                        }
                    }
                } else {
                    let dst_slice: &mut [u16] = if sw == 0 {
                        &mut root_str_ft[p][d_off..d_off + k]
                    } else {
                        let g = sw - 1;
                        let gslice =
                            unsafe { str_ft[p].slice_at_mut::<u16>(ft_off[p][g], ft_elems[p][g]) };
                        &mut gslice[d_off..d_off + k]
                    };
                    ssc[p][ni] = crate::store::encode_u16(&buf, dst_slice);
                }
            }
        }
    }

    let up_rv_str = |p: usize| -> Result<DevRiverStrat, String> {
        if u16_s {
            Ok(DevRiverStrat::U16(upload(
                stream,
                &root_str_rv_u16[p],
                root_str_rv_u16[p].len(),
            )?))
        } else {
            Ok(DevRiverStrat::U8(upload(
                stream,
                &root_str_rv_u8[p],
                root_str_rv_u8[p].len(),
            )?))
        }
    };
    let root = MwArenaSlice {
        reg: [
            upload(stream, &root_reg_ft[0], root_reg_ft[0].len())?,
            upload(stream, &root_reg_ft[1], root_reg_ft[1].len())?,
            upload(stream, &root_reg_ft[2], root_reg_ft[2].len())?,
        ],
        str: [
            upload(stream, &root_str_ft[0], root_str_ft[0].len())?,
            upload(stream, &root_str_ft[1], root_str_ft[1].len())?,
            upload(stream, &root_str_ft[2], root_str_ft[2].len())?,
        ],
        prd: if pcfr {
            Some([
                upload(stream, &root_prd_ft[0], root_prd_ft[0].len())?,
                upload(stream, &root_prd_ft[1], root_prd_ft[1].len())?,
                upload(stream, &root_prd_ft[2], root_prd_ft[2].len())?,
            ])
        } else {
            None
        },
        reg_rv: [
            upload(stream, &root_reg_rv[0], root_reg_rv[0].len())?,
            upload(stream, &root_reg_rv[1], root_reg_rv[1].len())?,
            upload(stream, &root_reg_rv[2], root_reg_rv[2].len())?,
        ],
        str_rv: [up_rv_str(0)?, up_rv_str(1)?, up_rv_str(2)?],
        prd_rv: if pcfr {
            Some([
                upload(stream, &root_prd_rv[0], root_prd_rv[0].len())?,
                upload(stream, &root_prd_rv[1], root_prd_rv[1].len())?,
                upload(stream, &root_prd_rv[2], root_prd_rv[2].len())?,
            ])
        } else {
            None
        },
    };

    let alloc_ring_slot = || -> Result<MwArenaSlice, String> {
        let mk_rv_str = |p: usize| -> Result<DevRiverStrat, String> {
            let n = if rc { max_rv[p] } else { 0 };
            if u16_s {
                Ok(DevRiverStrat::U16(upload::<u16>(stream, &[], n)?))
            } else {
                Ok(DevRiverStrat::U8(upload::<u8>(stream, &[], n)?))
            }
        };
        Ok(MwArenaSlice {
            reg: [
                upload::<i16>(stream, &[], max_ft[0])?,
                upload::<i16>(stream, &[], max_ft[1])?,
                upload::<i16>(stream, &[], max_ft[2])?,
            ],
            str: [
                upload::<u16>(stream, &[], max_ft[0])?,
                upload::<u16>(stream, &[], max_ft[1])?,
                upload::<u16>(stream, &[], max_ft[2])?,
            ],
            prd: if pcfr {
                Some([
                    upload::<i16>(stream, &[], max_ft[0])?,
                    upload::<i16>(stream, &[], max_ft[1])?,
                    upload::<i16>(stream, &[], max_ft[2])?,
                ])
            } else {
                None
            },
            reg_rv: [
                upload::<i8>(stream, &[], if rc { max_rv[0] } else { 0 })?,
                upload::<i8>(stream, &[], if rc { max_rv[1] } else { 0 })?,
                upload::<i8>(stream, &[], if rc { max_rv[2] } else { 0 })?,
            ],
            str_rv: [mk_rv_str(0)?, mk_rv_str(1)?, mk_rv_str(2)?],
            prd_rv: if pcfr {
                Some([
                    upload::<i8>(stream, &[], if rc { max_rv[0] } else { 0 })?,
                    upload::<i8>(stream, &[], if rc { max_rv[1] } else { 0 })?,
                    upload::<i8>(stream, &[], if rc { max_rv[2] } else { 0 })?,
                ])
            } else {
                None
            },
        })
    };
    let ring = [alloc_ring_slot()?, alloc_ring_slot()?];
    let dma_stream = ctx.new_stream().map_err(e)?;
    let ready_for_compute = [GpuEvent::new(ctx)?, GpuEvent::new(ctx)?];
    let done_compute = [GpuEvent::new(ctx)?, GpuEvent::new(ctx)?];

    let psc_dev = match &psc {
        Some(v) => Some([
            upload(stream, &v[0], nn)?,
            upload(stream, &v[1], nn)?,
            upload(stream, &v[2], nn)?,
        ]),
        None => None,
    };

    Ok(DevArenas::PagedQ(Box::new(MwPagedArenas {
        root,
        ring,
        rsc: [
            upload(stream, &rsc[0], nn)?,
            upload(stream, &rsc[1], nn)?,
            upload(stream, &rsc[2], nn)?,
        ],
        ssc: [
            upload(stream, &ssc[0], nn)?,
            upload(stream, &ssc[1], nn)?,
            upload(stream, &ssc[2], nn)?,
        ],
        psc: psc_dev,
        river_mode,
        host: MwPagedHostBufs {
            reg_ft,
            str_ft,
            prd_ft,
            reg_rv,
            str_rv,
            prd_rv,
            ft_off,
            ft_elems,
            rv_i8_off,
            rv_str_off,
            rv_elems,
        },
        dma_stream,
        ready_for_compute,
        done_compute,
        node_off: node_off.to_vec(),
        node_sweep: node_sweep.to_vec(),
    })))
}

/// Device arenas: zeros, or uploaded from a CPU solver (converted to the
/// device storage when the modes differ).
#[allow(clippy::too_many_arguments)]
fn upload_arenas(
    stream: &Arc<CudaStream>,
    spot: &MwSpot,
    layout: &Layout,
    runs: &[Vec<Run>; NP],
    storage: Storage,
    river_mode: RiverMode,
    algo: Algorithm,
    init: Option<&MwSolver>,
) -> Result<DevArenas, String> {
    let ds = layout.data_size;
    let nn = spot.tree.nodes.len();
    let pcfr = algo == Algorithm::PcfrPlus;
    // which: 0 regrets, 1 strategy sums, 2 predictions
    let source = |p: usize, which: usize| -> Option<&Store> {
        let s = init?;
        match which {
            0 => Some(&s.regrets[p]),
            1 => Some(&s.strat[p]),
            _ => s.preds.as_ref().map(|pr| &pr[p]),
        }
    };
    match storage {
        Storage::F32 => {
            let arena = |p: usize, which: usize| -> Result<CudaSlice<f32>, String> {
                match source(p, which) {
                    None => upload::<f32>(stream, &[], ds[p] as usize),
                    Some(Store::F32(b)) => upload_runs(stream, &runs[p], b.as_slice()),
                    Some(store) => upload(stream, &decode(spot, layout, p, store), 1),
                }
            };
            let three = |which: usize| -> Result<[CudaSlice<f32>; NP], String> {
                Ok([arena(0, which)?, arena(1, which)?, arena(2, which)?])
            };
            Ok(DevArenas::F32 {
                reg: three(0)?,
                str: three(1)?,
                prd: if pcfr { Some(three(2)?) } else { None },
            })
        }
        Storage::Compressed if !river_mode.is_compact() => {
            let signed =
                |p: usize, which: usize| -> Result<(CudaSlice<i16>, CudaSlice<f32>), String> {
                    match source(p, which) {
                        None => Ok((
                            upload::<i16>(stream, &[], ds[p] as usize)?,
                            upload::<f32>(stream, &[], nn)?,
                        )),
                        Some(Store::I16 { q, scale }) => Ok((
                            upload_runs(stream, &runs[p], q.as_slice())?,
                            upload(stream, scale.as_slice(), nn)?,
                        )),
                        Some(store) => {
                            let (q, sc) =
                                encode(spot, layout, p, store, 0i16, crate::store::encode_i16);
                            Ok((upload(stream, &q, 1)?, upload(stream, &sc, nn)?))
                        }
                    }
                };
            let unsigned = |p: usize| -> Result<(CudaSlice<u16>, CudaSlice<f32>), String> {
                match source(p, 1) {
                    None => Ok((
                        upload::<u16>(stream, &[], ds[p] as usize)?,
                        upload::<f32>(stream, &[], nn)?,
                    )),
                    Some(Store::U16 { q, scale }) => Ok((
                        upload_runs(stream, &runs[p], q.as_slice())?,
                        upload(stream, scale.as_slice(), nn)?,
                    )),
                    Some(store) => {
                        let (q, sc) =
                            encode(spot, layout, p, store, 0u16, crate::store::encode_u16);
                        Ok((upload(stream, &q, 1)?, upload(stream, &sc, nn)?))
                    }
                }
            };
            let [r0, r1, r2] = [signed(0, 0)?, signed(1, 0)?, signed(2, 0)?];
            let [s0, s1, s2] = [unsigned(0)?, unsigned(1)?, unsigned(2)?];
            let (prd, psc) = if pcfr {
                let [p0, p1, p2] = [signed(0, 2)?, signed(1, 2)?, signed(2, 2)?];
                (Some([p0.0, p1.0, p2.0]), Some([p0.1, p1.1, p2.1]))
            } else {
                (None, None)
            };
            let zero_i8 = || stream.alloc_zeros::<i8>(1).map_err(e);
            let zero_u8 = || -> Result<DevRiverStrat, String> {
                Ok(DevRiverStrat::U8(stream.alloc_zeros::<u8>(1).map_err(e)?))
            };
            Ok(DevArenas::Q {
                reg: [r0.0, r1.0, r2.0],
                rsc: [r0.1, r1.1, r2.1],
                str: [s0.0, s1.0, s2.0],
                ssc: [s0.1, s1.1, s2.1],
                reg_rv: [zero_i8()?, zero_i8()?, zero_i8()?],
                str_rv: [zero_u8()?, zero_u8()?, zero_u8()?],
                prd,
                prd_rv: if pcfr {
                    Some([zero_i8()?, zero_i8()?, zero_i8()?])
                } else {
                    None
                },
                psc,
            })
        }
        Storage::Compressed => {
            let signed_split = |p: usize,
                                which: usize|
             -> Result<(CudaSlice<i16>, CudaSlice<i8>, CudaSlice<f32>), String> {
                let ft_len = layout.ft_size[p] as usize;
                let rv_len = layout.rv_size[p] as usize;
                let Some(store) = source(p, which) else {
                    return Ok((
                        upload::<i16>(stream, &[], ft_len)?,
                        upload::<i8>(stream, &[], rv_len)?,
                        upload::<f32>(stream, &[], nn)?,
                    ));
                };
                let nh = spot.hands[p].len();
                let mut ft_q = vec![0i16; ft_len.max(1)];
                let mut rv_q = vec![0i8; rv_len.max(1)];
                let mut sc = vec![0f32; nn];
                let mut fbuf = Vec::new();
                for (ni, node) in spot.tree.nodes.iter().enumerate() {
                    if node.kind != KIND_ACTION || node.player as usize != p || !layout.swept(ni) {
                        continue;
                    }
                    let len = node.num_children as usize * nh;
                    fbuf.resize(len, 0.0);
                    unsafe {
                        store.read_f32(ni as u32, node.data_offset, len, &mut fbuf);
                    }
                    if node.street >= 2 {
                        let d_off = layout.rv_offset[ni] as usize;
                        let max_v = fbuf
                            .iter()
                            .copied()
                            .filter(|v| v.is_finite())
                            .map(f32::abs)
                            .fold(0.0f32, f32::max);
                        sc[ni] = max_v;
                        if max_v > 0.0 {
                            for (dst, &v) in rv_q[d_off..d_off + len].iter_mut().zip(fbuf.iter()) {
                                if v != 0.0 && v.is_finite() {
                                    let ratio = (v.abs() / max_v).min(1.0);
                                    let q8 =
                                        (ratio.sqrt() * 127.0).round().clamp(0.0, 127.0) as i8;
                                    *dst = if v > 0.0 { q8 } else { -q8 };
                                }
                            }
                        }
                    } else {
                        let d_off = layout.ft_offset[ni] as usize;
                        sc[ni] = crate::store::encode_i16(&fbuf, &mut ft_q[d_off..d_off + len]);
                    }
                }
                Ok((
                    upload(stream, &ft_q, 1)?,
                    upload(stream, &rv_q, 1)?,
                    upload(stream, &sc, nn)?,
                ))
            };
            let unsigned_split = |p: usize| -> Result<
                (CudaSlice<u16>, DevRiverStrat, CudaSlice<f32>),
                String,
            > {
                let ft_len = layout.ft_size[p] as usize;
                let rv_len = layout.rv_size[p] as usize;
                let Some(store) = source(p, 1) else {
                    let drv = if river_mode.uses_u16_strat() {
                        DevRiverStrat::U16(upload::<u16>(stream, &[], rv_len)?)
                    } else {
                        DevRiverStrat::U8(upload::<u8>(stream, &[], rv_len)?)
                    };
                    return Ok((
                        upload::<u16>(stream, &[], ft_len)?,
                        drv,
                        upload::<f32>(stream, &[], nn)?,
                    ));
                };
                let nh = spot.hands[p].len();
                let mut ft_q = vec![0u16; ft_len.max(1)];
                let mut rv_u8 = if river_mode.uses_u16_strat() {
                    Vec::new()
                } else {
                    vec![0u8; rv_len.max(1)]
                };
                let mut rv_u16 = if river_mode.uses_u16_strat() {
                    vec![0u16; rv_len.max(1)]
                } else {
                    Vec::new()
                };
                let mut sc = vec![0f32; nn];
                let mut fbuf = Vec::new();
                for (ni, node) in spot.tree.nodes.iter().enumerate() {
                    if node.kind != KIND_ACTION || node.player as usize != p || !layout.swept(ni) {
                        continue;
                    }
                    let len = node.num_children as usize * nh;
                    fbuf.resize(len, 0.0);
                    unsafe {
                        store.read_f32(ni as u32, node.data_offset, len, &mut fbuf);
                    }
                    if node.street >= 2 {
                        let d_off = layout.rv_offset[ni] as usize;
                        if river_mode.uses_u16_strat() {
                            sc[ni] =
                                crate::store::encode_u16(&fbuf, &mut rv_u16[d_off..d_off + len]);
                        } else {
                            let max_v = fbuf
                                .iter()
                                .copied()
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .fold(0.0f32, f32::max);
                            sc[ni] = max_v;
                            if max_v > 0.0 {
                                for (dst, &v) in
                                    rv_u8[d_off..d_off + len].iter_mut().zip(fbuf.iter())
                                {
                                    if v > 0.0 && v.is_finite() {
                                        let ratio = (v / max_v).min(1.0);
                                        *dst =
                                            (ratio.sqrt() * 255.0).round().clamp(0.0, 255.0) as u8;
                                    }
                                }
                            }
                        }
                    } else {
                        let d_off = layout.ft_offset[ni] as usize;
                        sc[ni] = crate::store::encode_u16(&fbuf, &mut ft_q[d_off..d_off + len]);
                    }
                }
                let drv = if river_mode.uses_u16_strat() {
                    DevRiverStrat::U16(upload(stream, &rv_u16, 1)?)
                } else {
                    DevRiverStrat::U8(upload(stream, &rv_u8, 1)?)
                };
                Ok((upload(stream, &ft_q, 1)?, drv, upload(stream, &sc, nn)?))
            };
            let [r0, r1, r2] = [signed_split(0, 0)?, signed_split(1, 0)?, signed_split(2, 0)?];
            let [s0, s1, s2] = [unsigned_split(0)?, unsigned_split(1)?, unsigned_split(2)?];
            let (prd, prd_rv, psc) = if pcfr {
                let [p0, p1, p2] = [signed_split(0, 2)?, signed_split(1, 2)?, signed_split(2, 2)?];
                (
                    Some([p0.0, p1.0, p2.0]),
                    Some([p0.1, p1.1, p2.1]),
                    Some([p0.2, p1.2, p2.2]),
                )
            } else {
                (None, None, None)
            };
            Ok(DevArenas::Q {
                reg: [r0.0, r1.0, r2.0],
                reg_rv: [r0.1, r1.1, r2.1],
                rsc: [r0.2, r1.2, r2.2],
                str: [s0.0, s1.0, s2.0],
                str_rv: [s0.1, s1.1, s2.1],
                ssc: [s0.2, s1.2, s2.2],
                prd,
                prd_rv,
                psc,
            })
        }
    }
}

/// Every swept action node of player p: (node, offset in the full arena,
/// offset on the device, entries).
fn for_nodes(spot: &MwSpot, layout: &Layout, p: usize, mut f: impl FnMut(u32, u64, usize, usize)) {
    let nh = spot.hands[p].len();
    for (i, n) in spot.tree.nodes.iter().enumerate() {
        if n.kind == KIND_ACTION && n.player as usize == p && layout.swept(i) {
            f(
                i as u32,
                n.data_offset,
                layout.data_offset[i] as usize,
                n.num_children as usize * nh,
            );
        }
    }
}

/// One player's swept nodes as f32, in device order.
fn decode(spot: &MwSpot, layout: &Layout, p: usize, store: &Store) -> Vec<f32> {
    let mut out = vec![0f32; layout.data_size[p] as usize];
    for_nodes(spot, layout, p, |i, host, dev, k| unsafe {
        store.read_f32(i, host, k, &mut out[dev..dev + k])
    });
    out
}

/// One player's swept nodes as 16-bit entries in device order, with the
/// scales by node.
fn encode<T: Copy>(
    spot: &MwSpot,
    layout: &Layout,
    p: usize,
    store: &Store,
    zero: T,
    enc: impl Fn(&[f32], &mut [T]) -> f32,
) -> (Vec<T>, Vec<f32>) {
    let mut q = vec![zero; layout.data_size[p] as usize];
    let mut sc = vec![0f32; spot.tree.nodes.len()];
    let mut buf = Vec::new();
    for_nodes(spot, layout, p, |i, host, dev, k| {
        buf.resize(k, 0f32);
        unsafe { store.read_f32(i, host, k, &mut buf) };
        sc[i as usize] = enc(&buf, &mut q[dev..dev + k]);
    });
    (q, sc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        multiway::{MwSpotConfig, MwTreeConfig},
        tree::parse_sizes,
    };

    /// PTX compiles (needs libnvrtc, not a device).
    #[test]
    fn kernels_compile() {
        cudarc::nvrtc::compile_ptx_with_opts(
            include_str!("kernels.cu"),
            cudarc::nvrtc::CompileOptions {
                arch: Some("compute_86"),
                ..Default::default()
            },
        )
        .expect("multiway kernels compile");
    }

    const R0: &str = "AA,KK,QQ,JJ,TT,99,AK,AQ,KQ,QJ,JT,T9s,98s,87s,A5s";
    const R1: &str = "QQ-77,AQ,AJ,KQ,KJs,QJs,JTs,T9s,98s,A4s,A3s";
    const R2: &str = "AA-88,AK,AQ,AJs,KQs,KJs,QJs,JTs,65s,54s";

    fn spot(board: &str, stacks: [f64; 3], bets: &str, raises: &str, rake: f64) -> Arc<MwSpot> {
        let mut t = MwTreeConfig::uniform(
            30.0,
            stacks[0],
            &parse_sizes(bets).unwrap(),
            &parse_sizes(raises).unwrap(),
        );
        t.stacks = stacks;
        t.rake_pct = rake;
        t.rake_cap = if rake > 0.0 { 3.0 } else { 0.0 };
        let c = MwSpotConfig {
            board: board.into(),
            ranges: [R0, R1, R2].map(String::from),
            tree: t,
            seats: None,
        };
        Arc::new(MwSpot::new(c).unwrap())
    }

    /// A tournament spot: payouts and the stacks of players outside the hand.
    fn icm_spot(
        board: &str,
        stacks: [f64; 3],
        bets: &str,
        raises: &str,
        payouts: &[f64],
        others: &[f64],
    ) -> Arc<MwSpot> {
        let mut t = MwTreeConfig::uniform(
            30.0,
            stacks[0],
            &parse_sizes(bets).unwrap(),
            &parse_sizes(raises).unwrap(),
        );
        t.stacks = stacks;
        t.icm = Some(crate::icm::postflop::PostflopIcm {
            payouts: payouts.to_vec(),
            behind: None,
            others: others.to_vec(),
            field_groups: vec![],
        });
        let c = MwSpotConfig {
            board: board.into(),
            ranges: [R0, R1, R2].map(String::from),
            tree: t,
            seats: None,
        };
        Arc::new(MwSpot::new(c).unwrap())
    }

    fn opts(storage: Storage, group: Option<usize>) -> MwGpuOptions {
        MwGpuOptions {
            storage: Some(storage),
            budget_bytes: None,
            max_cards_per_group: group,
            ..Default::default()
        }
    }

    /// Device exploitability equals the CPU's on the downloaded arenas.
    fn assert_eval_matches(g: &mut MwGpuSolver, label: &str) {
        let tol = 2e-4 * g.spot.tree.config.starting_pot;
        let (ev_g, gap_g) = g.exploitability().unwrap();
        let (ev_c, gap_c) = g.to_cpu().unwrap().exploitability();
        for p in 0..NP {
            assert!(
                (ev_g[p] - ev_c[p]).abs() < tol,
                "{label} ev p{p}: gpu {} cpu {}",
                ev_g[p],
                ev_c[p]
            );
            assert!(
                (gap_g[p] - gap_c[p]).abs() < tol,
                "{label} gap p{p}: gpu {} cpu {}",
                gap_g[p],
                gap_c[p]
            );
        }
    }

    /// A CPU solver with random strategy sums (regrets zero).
    fn random_strategies(sp: &Arc<MwSpot>, seed: u64) -> MwSolver {
        let mut c = MwSolver::new(sp.clone(), Storage::F32);
        c.use_isomorphism = false;
        let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
        for p in 0..NP {
            let Store::F32(b) = &mut c.strat[p] else {
                unreachable!()
            };
            for v in b.as_mut_slice() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *v = (x >> 40) as f32 / (1u64 << 24) as f32;
            }
        }
        c
    }

    fn eval_cases() -> Vec<Arc<MwSpot>> {
        vec![
            spot("9h9d8c8s", [60.0; 3], "75", "100", 0.0),
            spot("Ks9d4c7h", [20.0, 120.0, 60.0], "50 a", "a", 0.05),
            spot("Ks9d4c7h2s", [100.0; 3], "50 100", "100", 0.0),
            spot("QsQd3c3h", [100.0; 3], "33 a", "a", 0.05),
            // ICM: the opponents' order matters (busts, side pots, folds).
            icm_spot(
                "Ks9d4c7h2s",
                [25.0, 140.0, 60.0],
                "50 a",
                "a",
                &[50.0, 30.0, 20.0],
                &[],
            ),
            icm_spot(
                "9h9d8c8s",
                [20.0, 60.0, 45.0],
                "75 a",
                "a",
                &[40.0, 25.0, 15.0, 10.0, 10.0],
                &[30.0, 50.0],
            ),
        ]
    }

    /// Terminal and traversal math alone: random strategy sums, then BR and
    /// EV values on both engines (no CFR dynamics involved), for every
    /// storage and with the river cards swept in groups.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_eval_matches_cpu_random_strategies() {
        for (ci, sp) in eval_cases().into_iter().enumerate() {
            let c = random_strategies(&sp, ci as u64);
            let (ev_c, gap_c) = c.exploitability();
            let tol = 2e-4 * sp.tree.config.starting_pot;
            let mut g = MwGpuSolver::from_solver_with(&c, &opts(Storage::F32, None)).unwrap();
            let (ev_g, gap_g) = g.exploitability().unwrap();
            for p in 0..NP {
                assert!(
                    (ev_g[p] - ev_c[p]).abs() < tol,
                    "case {ci} ev p{p}: gpu {} cpu {}",
                    ev_g[p],
                    ev_c[p]
                );
                assert!(
                    (gap_g[p] - gap_c[p]).abs() < tol,
                    "case {ci} gap p{p}: gpu {} cpu {}",
                    gap_g[p],
                    gap_c[p]
                );
            }
            for (storage, group) in [
                (Storage::F32, Some(5)),
                (Storage::Compressed, None),
                (Storage::Compressed, Some(3)),
            ] {
                let mut g = MwGpuSolver::from_solver_with(&c, &opts(storage, group)).unwrap();
                let label = format!("case {ci} {storage:?} groups {}", g.num_groups());
                assert_eval_matches(&mut g, &label);
            }
        }
    }

    /// Iterations: for each storage and grouping, the device's
    /// exploitability matches the CPU's on its arenas, before and after
    /// further iterations (reach refresh after an evaluation), and the run
    /// tracks the CPU solver's convergence.
    fn check(sp: Arc<MwSpot>, algo: Algorithm, iters: u32) {
        let mut c = MwSolver::new(sp.clone(), Storage::F32);
        c.algo = algo;
        c.use_isomorphism = false;
        for _ in 0..iters {
            c.iterate();
        }
        let e_c = c.progress(0.0).exploit_pct_pot;
        for (storage, group) in [
            (Storage::F32, None),
            (Storage::F32, Some(4)),
            (Storage::Compressed, None),
            (Storage::Compressed, Some(4)),
        ] {
            let mut g = MwGpuSolver::with_options(sp.clone(), algo, &opts(storage, group)).unwrap();
            let label = format!("{algo:?} {storage:?} groups {}", g.num_groups());
            for _ in 0..iters {
                g.iterate().unwrap();
            }
            assert_eval_matches(&mut g, &label);
            let e_g = g.progress(0.0).unwrap().exploit_pct_pot;
            println!("{label}: gpu {e_g:.4}% cpu {e_c:.4}% after {iters}");
            // Same dynamics, different rounding: runs drift apart where regrets
            // are exactly zero, so only the convergence level is compared.
            assert!(
                (e_g - e_c).abs() < 0.3 * e_c + 0.05,
                "{label}: gpu {e_g}% cpu {e_c}% pot"
            );
            g.iterate().unwrap();
            assert_eval_matches(&mut g, &format!("{label} after eval"));
        }
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_river() {
        check(
            spot("Ks9d4c7h2s", [100.0; 3], "50 100", "100", 0.0),
            Algorithm::Dcfr,
            30,
        );
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_turn_side_pots_rake() {
        check(
            spot("Ks9d4c7h", [20.0, 120.0, 60.0], "50 a", "a", 0.05),
            Algorithm::Dcfr,
            30,
        );
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_icm_turn() {
        check(
            icm_spot(
                "Ks9d4c7h",
                [20.0, 120.0, 60.0],
                "50 a",
                "a",
                &[50.0, 30.0, 20.0],
                &[35.0],
            ),
            Algorithm::Dcfr,
            30,
        );
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_turn_pcfr() {
        check(
            spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0),
            Algorithm::PcfrPlus,
            30,
        );
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_paired_turn() {
        check(
            spot("9h9d8c8s", [60.0; 3], "75", "100", 0.0),
            Algorithm::Dcfr,
            30,
        );
    }

    /// Every regret of two f32 solvers agrees to rounding: 1e-4 of the
    /// decision's largest regret, or of `floor` where that is larger.
    fn assert_regrets_match(x: &MwSolver, y: &MwSolver, floor: f32, label: &str) {
        for p in 0..NP {
            let (Store::F32(u), Store::F32(v)) = (&x.regrets[p], &y.regrets[p]) else {
                unreachable!()
            };
            let nh = x.spot.hands[p].len();
            let nodes = x.spot.tree.nodes.iter();
            for n in nodes.filter(|n| n.kind == KIND_ACTION && n.player as usize == p) {
                let from = n.data_offset as usize;
                let r = from..from + n.num_children as usize * nh;
                let (u, v) = (&u.as_slice()[r.clone()], &v.as_slice()[r]);
                let scale = u.iter().fold(floor, |m, x| m.max(x.abs()));
                for (s, t) in u.iter().zip(v) {
                    assert!(
                        (s - t).abs() <= 1e-4 * scale,
                        "{label}: p{p} regret {s} vs {t} (node scale {scale})"
                    );
                }
            }
        }
    }

    /// Boards whose suits can be swapped: two suits off the board, a pair's
    /// two suits, two pairs, trips, one-suit boards, and a flop.
    const TWIN_BOARDS: [(&str, usize); 6] = [
        ("Ks9s4s7s", 6),
        ("Ks9s4c7s", 2),
        ("9h9d8c8s", 4),
        ("9h9d4c4s2h", 2),
        ("9h9d9c4s", 6),
        ("Ks9s4c", 2),
    ];

    /// Suit isomorphism is only a shortcut: the first iteration's regrets
    /// equal the full tree's, on the branches swept and on the twins,
    /// and the accuracy the device reports is the one a sweep of every
    /// branch finds, for every storage and grouping.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_isomorphism_matches_full_tree() {
        for (board, swaps) in TWIN_BOARDS {
            let sp = spot(board, [60.0; 3], "50", "a", 0.05);
            assert_eq!(sp.suit_perms.len(), swaps, "{board}");
            let full = MwGpuOptions {
                no_isomorphism: true,
                ..opts(Storage::F32, None)
            };
            let mut a = MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &full).unwrap();
            a.iterate().unwrap();
            // The full tree with every twin branch replaced by a copy of the
            // one that stands for it: what the merged sweep must reproduce.
            let every = a.to_cpu().unwrap();
            let mut copied = a.to_cpu().unwrap();
            copied.use_isomorphism = true;
            copied.mark_sym_dirty();
            copied.ensure_symmetric();
            // The full tree itself treats twins alike only to rounding: the
            // two branches add the same numbers in another order, and at
            // decisions hardly ever reached little else is left of a regret.
            assert_regrets_match(&every, &copied, 1e-2, board);
            for group in [None, Some(4)] {
                let o = opts(Storage::F32, group);
                let mut b = MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &o).unwrap();
                assert!(b.device_bytes() <= a.device_bytes());
                b.iterate().unwrap();
                let mut y = b.to_cpu().unwrap();
                y.ensure_symmetric();
                assert_regrets_match(&copied, &y, 1e-3, board);
            }
            for _ in 1..40 {
                a.iterate().unwrap();
            }
            let ea = a.progress(0.0).unwrap().exploit_pct_pot;
            for (storage, group) in [(Storage::F32, None), (Storage::Compressed, Some(4))] {
                let o = opts(storage, group);
                let mut b = MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &o).unwrap();
                for _ in 0..40 {
                    b.iterate().unwrap();
                }
                let label = format!("{board} {storage:?} groups {}", b.num_groups());
                let (ev, gap) = b.exploitability().unwrap();
                let mut c = b.to_cpu().unwrap();
                c.ensure_symmetric();
                c.use_isomorphism = false;
                let mut c = MwGpuSolver::from_solver_with(&c, &opts(storage, None)).unwrap();
                assert!(c.twins.is_none());
                let (ev_c, gap_c) = c.exploitability().unwrap();
                for p in 0..NP {
                    let tol = 2e-4 * sp.tree.config.starting_pot;
                    assert!((ev[p] - ev_c[p]).abs() < tol, "{label} ev p{p}");
                    assert!((gap[p] - gap_c[p]).abs() < tol, "{label} gap p{p}");
                }
                let eb = b.progress(0.0).unwrap().exploit_pct_pot;
                println!("{label}: {eb:.4}% pot, full tree {ea:.4}%");
                assert!(eb < 1.3 * ea + 0.05, "{label}: {eb}% vs full tree {ea}%");
            }
        }
    }

    /// Without a device: what is swept, and where it lies in the full arena.
    #[test]
    fn plan_leaves_out_suit_twins() {
        for (board, swaps) in TWIN_BOARDS.into_iter().chain([("Ks9d4c", 1)]) {
            let sp = spot(board, [60.0; 3], "50", "a", 0.0);
            assert_eq!(sp.suit_perms.len(), swaps, "{board}");
            let full = Layout::build(&sp, false).unwrap();
            let layout = Layout::build(&sp, true).unwrap();
            assert_eq!(full.data_size, sp.tree.data_size);
            assert_eq!(full.order.len(), sp.tree.nodes.len());
            assert_eq!(full.runs(&sp).map(|r| r.len()), [1; NP]);
            let whole = swaps == 1 || sp.board.len() == 5;
            assert_eq!(layout.twins.is_none(), whole);
            assert_eq!(layout.order.len() == sp.tree.nodes.len(), whole);
            for (n, node) in sp.tree.nodes.iter().enumerate() {
                assert!(!full.twins.is_some() && full.data_offset[n] == node.data_offset);
                if node.kind != KIND_CHANCE || !layout.swept(n) {
                    continue;
                }
                for c in 0..52usize {
                    let at = node.children_start as usize + c;
                    let own = sp.tree.children[at];
                    let read = layout.children(&sp)[at];
                    assert_eq!(own == SENTINEL, read == SENTINEL);
                    if own == SENTINEL {
                        continue;
                    }
                    assert!(layout.swept(read as usize), "{board}: {c} reads a gap");
                    let k = layout.twins.as_ref().map_or(0, |t| t.perm[at] as usize);
                    let twin = crate::cards::permute_card(c as u8, &sp.suit_perms[k]);
                    let path = |n: u32| full.dealt[n as usize].cards;
                    let last = layout.dealt[n].len as usize;
                    assert_eq!(path(read)[last], twin);
                    assert_eq!(path(read)[..last], path(own)[..last]);
                    assert_eq!(k == 0, own == read);
                }
            }
            // Host arenas squeeze onto the device and back into place.
            let runs = layout.runs(&sp);
            for p in 0..NP {
                let host: Vec<u32> = (0..sp.tree.data_size[p] as u32).collect();
                let dev = gather(&runs[p], &host);
                assert_eq!(dev.len() as u64, layout.data_size[p]);
                for_nodes(&sp, &layout, p, |_, h, d, k| {
                    assert_eq!(dev[d..d + k], host[h as usize..h as usize + k]);
                });
            }
            let (all, swept) = (sp.tree.nodes.len(), layout.order.len());
            println!("{board}: {swept} of {all} nodes, {} runs", runs[0].len());
        }
    }

    /// Grouped sweeps do the same arithmetic as resident ones: first-iteration
    /// regrets agree to rounding (later iterations drift apart chaotically,
    /// like GPU and CPU runs, where regrets sit at exactly zero), and both
    /// runs converge alike.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_groups_match_resident() {
        let sp = spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0);
        let mut a =
            MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &opts(Storage::F32, None))
                .unwrap();
        let mut b =
            MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &opts(Storage::F32, Some(3)))
                .unwrap();
        assert!(a.num_groups() == 1 && b.num_groups() > 1);
        a.iterate().unwrap();
        b.iterate().unwrap();
        assert_regrets_match(&a.to_cpu().unwrap(), &b.to_cpu().unwrap(), 1e-3, "groups");
        for _ in 1..150 {
            a.iterate().unwrap();
            b.iterate().unwrap();
        }
        let ea = a.progress(0.0).unwrap().exploit_pct_pot;
        let eb = b.progress(0.0).unwrap().exploit_pct_pot;
        assert!(
            (ea - eb).abs() < 0.2 * ea.max(eb) + 0.02,
            "resident {ea}% vs grouped {eb}% pot"
        );
    }

    /// Compressed arenas move between host and device unchanged.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_compressed_round_trip() {
        // The second board is held without the twins' branches.
        for board in ["Ks9d4c7h", "Ks9s4c7s"] {
            let sp = spot(board, [90.0; 3], "66", "a", 0.0);
            let mut c = MwSolver::new(sp.clone(), Storage::Compressed);
            c.algo = Algorithm::PcfrPlus;
            for _ in 0..5 {
                c.iterate();
            }
            c.ensure_symmetric();
            let g = MwGpuSolver::from_solver_with(&c, &opts(Storage::Compressed, Some(6))).unwrap();
            let mut d = g.to_cpu().unwrap();
            d.ensure_symmetric();
            let same = |x: &Store, y: &Store| match (x, y) {
                (Store::I16 { q: a, scale: s }, Store::I16 { q: b, scale: t }) => {
                    a.as_slice() == b.as_slice() && s.as_slice() == t.as_slice()
                }
                (Store::U16 { q: a, scale: s }, Store::U16 { q: b, scale: t }) => {
                    a.as_slice() == b.as_slice() && s.as_slice() == t.as_slice()
                }
                _ => false,
            };
            for p in 0..NP {
                assert!(same(&c.regrets[p], &d.regrets[p]), "{board} regrets p{p}");
                assert!(same(&c.strat[p], &d.strat[p]), "{board} strat p{p}");
                assert!(
                    same(&c.preds.as_ref().unwrap()[p], &d.preds.as_ref().unwrap()[p]),
                    "{board} preds p{p}"
                );
            }
        }
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_turn_converges() {
        let s = spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0);
        for (storage, group) in [(Storage::F32, None), (Storage::Compressed, Some(5))] {
            let mut g =
                MwGpuSolver::with_options(s.clone(), Algorithm::Dcfr, &opts(storage, group))
                    .unwrap();
            for _ in 0..150 {
                g.iterate().unwrap();
            }
            let e = g.progress(0.0).unwrap().exploit_pct_pot;
            assert!(e < 1.0, "{storage:?}: gpu turn exploitability {e}% pot");
        }
    }

    /// A small flop: turn cards swept in groups on compressed arenas, the
    /// layout big trees use.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_flop_grouped_compressed() {
        let sp = spot("Ks9d4c", [60.0; 3], "50", "a", 0.0);
        let mut g = MwGpuSolver::with_options(
            sp.clone(),
            Algorithm::Dcfr,
            &opts(Storage::Compressed, Some(8)),
        )
        .unwrap();
        println!("{}", g.describe());
        assert!(g.num_groups() > 1);
        for _ in 0..40 {
            g.iterate().unwrap();
        }
        assert_eval_matches(&mut g, "flop");
        let e = g.progress(0.0).unwrap().exploit_pct_pot;
        println!("flop after 40: {e:.3}% pot");
        assert!(e < 5.0, "flop exploitability {e}% pot");
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_compact_river_and_u16_reach_converge() {
        // Test suit-isomorphic turn board + flop board across all three river
        // precision modes and u16 sqrt-companded reach.
        let sp = spot("Ks9s4c", [60.0; 3], "50", "a", 0.0);
        let base_opts = MwGpuOptions {
            storage: Some(Storage::Compressed),
            river_mode: Some(RiverMode::Exact),
            compact_reach: Some(false),
            ..Default::default()
        };
        let mut exact = MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &base_opts).unwrap();
        let exact_bytes = exact.device_bytes();
        for _ in 0..40 {
            exact.iterate().unwrap();
        }
        let exact_e = exact.progress(0.0).unwrap().exploit_pct_pot;

        for (label, rm, cr) in [
            ("i8_u16+u16reach", RiverMode::I8RegretU16Strat, true),
            ("compact+u16reach", RiverMode::CompactSqrt, true),
        ] {
            let o = MwGpuOptions {
                storage: Some(Storage::Compressed),
                river_mode: Some(rm),
                compact_reach: Some(cr),
                ..Default::default()
            };
            let mut g = MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &o).unwrap();
            assert!(
                g.device_bytes() < exact_bytes,
                "{label}: expected smaller VRAM than exact ({} vs {})",
                g.device_bytes(),
                exact_bytes
            );
            for _ in 0..40 {
                g.iterate().unwrap();
            }
            assert_eval_matches(&mut g, label);
            let e = g.progress(0.0).unwrap().exploit_pct_pot;
            println!(
                "{label}: {:.2} MB (exact {:.2} MB), exploit {e:.3}% (exact {exact_e:.3}%)",
                g.device_bytes() as f64 / 1e6,
                exact_bytes as f64 / 1e6,
            );
            assert!(
                (e - exact_e).abs() < 0.75,
                "{label}: exploit {e:.3}% diverged from exact {exact_e:.3}%"
            );
        }
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_mw_paged_matches_resident() {
        // Verify paged double-buffered ring-buffer arenas match resident GPU
        // and CPU eval across suit-isomorphic (Ks9s4c) and rainbow (Ks9d4c)
        // flops, DCFR & PCFR+, all three river modes + u16 reach, and resume.
        let cases = [
            ("Ks9s4c", Algorithm::Dcfr, RiverMode::Exact, false),
            ("Ks9s4c", Algorithm::Dcfr, RiverMode::I8RegretU16Strat, true),
            ("Ks9s4c", Algorithm::Dcfr, RiverMode::CompactSqrt, true),
            ("Ks9s4c", Algorithm::PcfrPlus, RiverMode::CompactSqrt, true),
            ("Ks9d4c", Algorithm::Dcfr, RiverMode::CompactSqrt, true),
        ];
        for (board, algo, mode, cr) in cases {
            let sp = spot(board, [60.0; 3], "50", "a", 0.0);
            let res_o = MwGpuOptions {
                storage: Some(Storage::Compressed),
                max_cards_per_group: Some(4),
                river_mode: Some(mode),
                compact_reach: Some(cr),
                paged_arenas: Some(false),
                ..Default::default()
            };
            let pg_o = MwGpuOptions {
                paged_arenas: Some(true),
                ..res_o.clone()
            };
            let mut g_res = MwGpuSolver::with_options(sp.clone(), algo, &res_o).unwrap();
            let mut g_pg = MwGpuSolver::with_options(sp.clone(), algo, &pg_o).unwrap();
            assert!(!g_res.is_paged());
            assert!(g_pg.is_paged());
            assert!(g_pg.pinned_host_bytes() > 0);
            assert!(
                g_pg.device_bytes() < g_res.device_bytes(),
                "{board} {algo:?} {mode:?}: paged {} >= resident {}",
                g_pg.device_bytes(),
                g_res.device_bytes()
            );
            for _ in 0..15 {
                g_res.iterate().unwrap();
                g_pg.iterate().unwrap();
            }
            let label = format!("mw_paged {board} {algo:?} {mode:?}");
            assert_eval_matches(&mut g_pg, &label);
            let e_res = g_res.progress(0.0).unwrap().exploit_pct_pot;
            let e_pg = g_pg.progress(0.0).unwrap().exploit_pct_pot;
            println!("{label}: res={e_res:.4}% pg={e_pg:.4}% | {}", g_pg.describe());
            assert!(
                (e_res - e_pg).abs() < 0.05 * e_res.max(1.0),
                "{label}: resident {e_res:.4}% vs paged {e_pg:.4}%"
            );
            // Warm-start resume round-trip into paged mode.
            let cpu = g_pg.to_cpu().unwrap();
            let mut g_pg2 = MwGpuSolver::from_solver_with(&cpu, &pg_o).unwrap();
            assert!(g_pg2.is_paged());
            assert_eval_matches(&mut g_pg2, &format!("{label} resumed"));
            for _ in 0..5 {
                g_pg2.iterate().unwrap();
            }
            assert_eval_matches(&mut g_pg2, &format!("{label} resumed+5"));
        }
    }

    /// Planning alone (no device): grouping and paging kick in under a small
    /// budget and fail cleanly under a tiny one.
    #[test]
    fn plan_groups_under_budget() {
        let sp = spot("Ks9d4c", [60.0; 3], "50", "a", 0.0);
        let layout = Layout::build(&sp, true).unwrap();
        let rivers = terminals(&sp, &layout).river_keys.len();
        let o = MwGpuOptions::default();
        let (full, min) = estimate_device_bytes(&sp, Algorithm::Dcfr);
        assert!(min < full);
        let (s, g, b, paged) = choose(
            &sp,
            &layout,
            Algorithm::Dcfr,
            full,
            &o,
            rivers,
            RiverMode::Exact,
            false,
        )
        .unwrap();
        assert_eq!((s, g.len(), paged), (Storage::F32, 1, false));
        assert!(b.total() <= full);
        let (s, g, b, paged) = choose(
            &sp,
            &layout,
            Algorithm::Dcfr,
            min,
            &o,
            rivers,
            RiverMode::Exact,
            false,
        )
        .unwrap();
        println!(
            "full {full}, min {min}: {s:?}, {} groups, paged={paged}, {b:?}",
            g.len()
        );
        assert!(
            g.len() > 1 && b.total() <= min,
            "{} groups, {} > {}",
            g.len(),
            b.total(),
            min
        );
        let plan = Plan::build(
            &sp,
            &layout,
            terminals(&sp, &layout),
            &g,
            Storage::Compressed,
            RiverMode::Exact,
            paged,
        )
        .unwrap();
        assert_eq!(plan.sweeps.len(), g.len() + 1);
        let c = MwGpuOptions {
            storage: Some(Storage::Compressed),
            ..Default::default()
        };
        let (_, g, b_exact, _) = choose(
            &sp,
            &layout,
            Algorithm::Dcfr,
            full,
            &c,
            rivers,
            RiverMode::Exact,
            false,
        )
        .unwrap();
        assert!(g.len() <= 49);
        let (_, _, b_compact, _) = choose(
            &sp,
            &layout,
            Algorithm::Dcfr,
            full,
            &c,
            rivers,
            RiverMode::CompactSqrt,
            true,
        )
        .unwrap();
        assert!(b_compact.arenas < b_exact.arenas);
        assert!(b_compact.reach < b_exact.reach);
        let pg_opts = MwGpuOptions {
            paged_arenas: Some(true),
            ..Default::default()
        };
        let (_, g_pg, b_pg, is_pg) = choose(
            &sp,
            &layout,
            Algorithm::Dcfr,
            full,
            &pg_opts,
            rivers,
            RiverMode::CompactSqrt,
            true,
        )
        .unwrap();
        assert!(is_pg && g_pg.len() >= 2 && b_pg.arenas < b_compact.arenas);
        assert!(choose(
            &sp,
            &layout,
            Algorithm::Dcfr,
            min.saturating_sub(HEADROOM) / 4,
            &o,
            rivers,
            RiverMode::Exact,
            false,
        )
        .is_err());
    }
}
