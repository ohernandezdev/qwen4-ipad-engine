//! GPU-resident Qwen4-35B-A3B forward pass. Line-by-line port of the earlier Python engine (forward_gpu.py)
//! (same kernels, same dispatch order, same LRU expert cache); speculative decoding not ported yet.
use crate::rt::{as_bytes, Bind, Buffer, Enc, Gpu};
use q4core::model::{rms_inplace, sigmoid, silu, Arch, Model, Split, Tensor};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

/// Positioned read of `n` bytes into a shared buffer (free function so rayon closures only borrow the model).
fn read_into(m: &Model, buf: &Buffer, boff: u64, split: Split, foff: u64, n: usize) {
    m.file(split).read_at(buf.bytes(boff as usize, n), foff).expect("short read");
}

pub fn gpu_source() -> String {
    let mut s = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    s.push_str(include_str!("../../../Sources/Qwen4Metal/Kernels/Qwen4QuantTables.metal"));
    s.push('\n');
    s.push_str(include_str!("../../../Sources/Qwen4Metal/Kernels/Qwen4MatVec.metal"));
    s.push('\n');
    s.push_str(include_str!("../../../Sources/Qwen4Metal/Kernels/Qwen4Forward.metal"));
    s.push('\n');
    s.push_str(include_str!("../../../Sources/Qwen4Metal/Kernels/Gemma4.metal"));
    s
}

/// ggml type -> mat-vec kernel suffix (the mat-vec kernel names without the "mv_" prefix).
fn kernel_suffix(type_id: u32) -> &'static str {
    match type_id {
        0 => "f32",
        1 => "f16",
        30 => "bf16",
        8 => "q8_0",
        20 => "iq4_nl",
        12 => "q4_K",
        13 => "q5_K",
        14 => "q6_K",
        16 => "iq2_xxs",
        17 => "iq2_xs",
        22 => "iq2_s",
        19 => "iq1_s",
        29 => "iq1_m",
        t => panic!("no mat-vec kernel for ggml type {t}"),
    }
}

fn has_kernel(type_id: u32) -> bool {
    matches!(type_id, 0 | 1 | 30 | 8 | 20 | 12 | 13 | 14 | 16 | 17 | 22 | 19 | 29)
}

#[repr(C)]
struct NormArgs { n: u32, in_stride: u32, out_stride: u32, w_rows: u32, eps: f32, mode: u32, rows_per_group: u32, group_stride_in: u32, group_stride_out: u32 }
#[repr(C)]
struct HCLoArgs { rank: u32, hc: u32, li_stride: u32, s: f32 }
#[repr(C)]
struct HCMixArgs { n: u32, hc: u32 }
#[repr(C)]
struct ConvArgs { ch: u32, t: u32, in_stride: u32, k: u32, snap: u32 }
#[repr(C)]
struct GdnPrepArgs { nv: u32 }
#[repr(C)]
struct GdnArgs { s: u32, nk: u32, nv: u32, t: u32, ch: u32, scale: f32, snap: u32 }
#[repr(C)]
struct NormGatedArgs { s: u32, nv: u32, z_stride: u32, z_off: u32, eps: f32 }
#[repr(C)]
struct RopeArgs { hd: u32, heads: u32, in_stride: u32, tok_in: u32, tok_out: u32, n_rot: u32, pos0: u32, base: f32, eps: f32 }
#[repr(C)]
struct AttnArgs { hd: u32, nh: u32, nkv: u32, pos0: u32, scale: f32 }
#[repr(C)]
struct GateArgs { hd: u32, nh: u32 }
#[repr(C)]
struct CombineArgs { n: u32, k: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct RopeGArgs { hd: u32, heads: u32, in_stride: u32, tok_in: u32, tok_out: u32, n_rot: u32, pos0: u32, base: f32, eps: f32, use_w: u32, use_ff: u32 }
#[repr(C)]
struct AttnWArgs { hd: u32, nh: u32, nkv: u32, pos0: u32, scale: f32, window: u32 }
#[repr(C)]
struct GeluMulArgs { per_tok: u32, stride: u32, off: u32, total: u32 }
#[repr(C)]
struct SoftcapArgs { n: u32, cap: f32 }
#[repr(C)]
struct MVGArgs { rows: u32, cols: u32, row_bytes: u32, n: u32, x_stride: u32, y_stride: u32, lanes: u32, x_tok: u32, y_tok: u32 }

/// Shape of a weight for the mat-vec kernels.
#[derive(Clone)]
struct WShape {
    dims: Vec<u64>,
    type_id: u32,
    nbytes: u64,
}

impl WShape {
    fn of(t: &Tensor) -> WShape {
        WShape { dims: t.info.dims.clone(), type_id: t.info.type_id, nbytes: t.info.nbytes }
    }
    /// A [n] vector viewed as a 1 x n matrix (Python _Vec).
    fn vec(t: &Tensor) -> WShape {
        WShape { dims: vec![t.info.dims[0], 1], type_id: t.info.type_id, nbytes: t.info.nbytes }
    }
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub expert_bytes: u64,
    pub flash_s: f64,
    pub load_s: f64,
    pub cpu_s: f64,
    pub experts_unique: u64,
    pub cache_slots: usize,
    pub cache_bytes: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

struct Bufs {
    res: Buffer, xn: Buffer, li: Buffer, lo: Buffer, gate: Buffer, mixed: Buffer, inj_a: Buffer, inj_f: Buffer,
    blk: Buffer, qkvz: Buffer, ba: Buffer, conv: Buffer, g: Buffer, beta: Buffer, gdn: Buffer, y: Buffer,
    qf: Buffer, kx: Buffer, qr: Buffer, att: Buffer, logits: Buffer, sgv: Buffer, sg_g: Buffer, sg_u: Buffer,
    sg_h: Buffer, sh: Buffer, xg: Buffer, eg: Buffer, eu: Buffer, eh: Buffer, d: Buffer, ffn: Buffer,
    wts: Buffer, ridx: Buffer, out: Buffer, tmpx: Buffer, tmpy: Buffer, dummy: Buffer,
    offs0: Buffer, offs_gu: Buffer, offs_d: Buffer, egu: Buffer, xg2: Buffer,
    // dense FFN (Qwen3.5, Gemma 4)
    ffg: Buffer, ffu: Buffer, ffh: Buffer,
    // Gemma 4 per-layer embeddings: projected [T][L*ple], table rows [T][L*ple], gate [T][ple]; V scratch
    pl: Buffer, plin: Buffer, pg: Buffer, vtmp: Buffer,
}

/// LRU over (layer, expert) -> slot, oldest first.
#[derive(Default)]
struct Lru {
    map: HashMap<(u32, u32), (usize, u64)>,
    order: BTreeMap<u64, (u32, u32)>,
    clock: u64,
}

impl Lru {
    fn len(&self) -> usize {
        self.map.len()
    }
    fn get_touch(&mut self, k: (u32, u32)) -> Option<usize> {
        let (slot, stamp) = *self.map.get(&k)?;
        self.order.remove(&stamp);
        self.clock += 1;
        self.order.insert(self.clock, k);
        self.map.insert(k, (slot, self.clock));
        Some(slot)
    }
    fn insert(&mut self, k: (u32, u32), slot: usize) {
        self.clock += 1;
        self.order.insert(self.clock, k);
        self.map.insert(k, (slot, self.clock));
    }
    /// Remove and return the slot of the least recently used key not in `in_use`.
    fn evict(&mut self, in_use: &[(u32, u32)]) -> usize {
        let (&stamp, &k) = self.order.iter().find(|(_, k)| !in_use.contains(k)).expect("no evictable slot");
        self.order.remove(&stamp);
        self.map.remove(&k).unwrap().0
    }
}

struct Routed {
    top: Vec<Vec<u32>>, // [T][k]
    wts: Vec<Vec<f32>>, // [T][k]
    uniq: Vec<u32>,
    per: [u64; 3],
    ts: [WShape; 3],
    buf: Buffer,
    offs: Vec<u64>,
    reads: Vec<(Split, u64, usize, u64)>, // (file, file offset, len, buffer offset)
    read_bytes: u64,
}

pub struct Engine {
    pub m: Model,
    pub gpu: Gpu,
    pub max_t: usize,
    pub max_ctx: usize,
    b: Bufs,
    state: Vec<(Buffer, Buffer)>,
    conv_ch: usize,
    wb: HashMap<String, Buffer>,
    small: HashMap<String, Buffer>,
    np_small: HashMap<String, Vec<f32>>,
    stage: Option<Buffer>,
    slot_bytes: u64,
    cache: Option<Buffer>,
    n_slots: usize,
    lru: Lru,
    chunks_per_lane: usize,
    pub pos: usize,
    pub history: Vec<u32>,
    ple_hist: Vec<f32>,
    engram: Vec<f32>,
    pub stats: Stats,
}

impl Engine {
    pub fn new(m: Model, max_t: usize, max_ctx: usize) -> Result<Engine, String> {
        let gpu = Gpu::new(&gpu_source())?;
        let c = m.cfg.clone();
        let (n, hc, t, k, f) = (c.n_embd, c.hc, max_t, c.n_expert_used, c.n_ff_exp);
        let conv_ch = c.ssm_nk * c.ssm_dk * 2 + c.ssm_nv * c.ssm_dv;
        let bf = |floats: usize| gpu.buffer(floats * 4);
        let pt = 8; // max tokens on the (token, expert)-pair path
        let b = Bufs {
            res: bf(t * hc * n), xn: bf(t * hc * n), li: bf(t * 512), lo: bf(t * 256), gate: bf(t * hc * n),
            mixed: bf(t * n), inj_a: bf(t * hc), inj_f: bf(t * hc), blk: bf(t * n), qkvz: bf(t * 12288),
            ba: bf(t * 64), conv: bf(t * conv_ch), g: bf(t * 64), beta: bf(t * 64), gdn: bf(t * c.ssm_inner),
            y: bf(t * 8192), qf: bf(t * c.n_head * 2 * c.head_dim), kx: bf(t * c.n_head_kv * c.head_dim),
            qr: bf(t * c.n_head * c.head_dim), att: bf(t * c.n_head * c.head_dim), logits: bf(t * c.n_expert),
            sgv: bf(t), sg_g: bf(t * f), sg_u: bf(t * f), sg_h: bf(t * f), sh: bf(t * n), xg: bf(t * k * n),
            eg: bf(t * k * f), eu: bf(t * k * f), eh: bf(t * k * f), d: bf(t * k * n), ffn: bf(t * n),
            wts: bf(t * k), ridx: bf(t * k), out: bf(8 * c.vocab), tmpx: bf(t * hc * n), tmpy: bf(t * 12288),
            dummy: gpu.buffer(64), offs0: gpu.buffer(64), offs_gu: gpu.buffer(4 * 2 * pt * k),
            offs_d: gpu.buffer(4 * pt * k), egu: bf(2 * pt * k * f), xg2: bf(2 * pt * k * n),
            ffg: bf(t * c.n_ff), ffu: bf(t * c.n_ff), ffh: bf(t * c.n_ff),
            pl: bf(t * c.n_layer * c.ple_dim.max(1)), plin: bf(t * c.n_layer * c.ple_dim.max(1)),
            pg: bf(t * c.ple_dim.max(1)), vtmp: bf(t * c.n_head_kv * c.head_dim),
        };
        b.offs0.zero();
        let mut state: Vec<(Buffer, Buffer)> = Vec::with_capacity(c.n_layer);
        for l in 0..c.n_layer {
            if c.arch == Arch::Gemma4 {
                if l >= c.kv_from_start {
                    // shared layers read the KV of the last layer with own KV of the same kind
                    let src = c.kv_from_start - if c.is_swa[l] { 2 } else { 1 };
                    state.push(state[src].clone());
                } else {
                    let hd = if c.is_swa[l] { c.head_dim_swa } else { c.head_dim };
                    let kv = max_ctx * c.n_head_kv * hd * 4;
                    state.push((gpu.buffer(kv), gpu.buffer(kv)));
                }
                continue;
            }
            if c.recurrent[l] {
                state.push((gpu.buffer((c.conv_kernel - 1) * conv_ch * 4), gpu.buffer(c.ssm_nv * c.ssm_dk * c.ssm_dv * 4)));
            } else {
                let kv = max_ctx * c.n_head_kv * c.head_dim * 4;
                state.push((gpu.buffer(kv), gpu.buffer(kv)));
            }
        }
        let mut spans = 0u64;
        for l in (0..c.n_layer).filter(|_| c.arch == Arch::Qwen4Exp) {
            let s: u64 = ["gate", "up", "down"]
                .iter()
                .map(|x| {
                    let ti = &m.tensor(&format!("blk.{l}.ffn_{x}_exps.weight")).info;
                    ti.nbytes / ti.dims[2]
                })
                .sum();
            spans = spans.max(s);
        }
        let slot_bytes = (spans.div_ceil(256) * 256).max(256);
        let ple_rows = c.ple_conv_kernel.saturating_sub(1) * c.ple_ngram;
        let mut e = Engine {
            m, gpu, max_t, max_ctx, b, state, conv_ch, wb: HashMap::new(), small: HashMap::new(),
            np_small: HashMap::new(), stage: None, slot_bytes, cache: None, n_slots: 0, lru: Lru::default(),
            chunks_per_lane: 4, pos: 0, history: Vec::new(), ple_hist: vec![0.0; ple_rows * hc * n],
            engram: Vec::new(), stats: Stats::default(),
        };
        e.reset();
        Ok(e)
    }

    /// (Re)allocate the LRU expert cache; call after preload().
    pub fn set_cache(&mut self, cache_bytes: u64) {
        self.cache = None;
        self.n_slots = (cache_bytes / self.slot_bytes) as usize;
        if self.n_slots > 0 {
            let buf = self.gpu.buffer(self.n_slots * self.slot_bytes as usize);
            buf.zero(); // touch the pages so the OS accounts for them now
            self.cache = Some(buf);
        }
        self.lru = Lru::default();
        self.stats.cache_slots = self.n_slots;
        self.stats.cache_bytes = self.n_slots * self.slot_bytes as usize;
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.history.clear();
        for (a, b) in &self.state {
            a.zero();
            b.zero();
        }
        self.ple_hist.iter_mut().for_each(|v| *v = 0.0);
    }

    // ------------------------------------------------------------------ weights

    fn w(&mut self, name: &str) -> Buffer {
        if let Some(b) = self.wb.get(name) {
            return b.clone();
        }
        let t = self.m.tensor(name).clone();
        let t0 = Instant::now();
        let buf = self.gpu.buffer(t.info.nbytes as usize);
        let chunk = 8u64 << 20;
        let parts: Vec<u64> = (0..t.info.nbytes).step_by(chunk as usize).collect();
        let m = &self.m;
        parts.par_iter().for_each(|&o| {
            let n = chunk.min(t.info.nbytes - o) as usize;
            read_into(m, &buf, o, t.split, t.info.offset + o, n);
        });
        self.stats.load_s += t0.elapsed().as_secs_f64();
        self.wb.insert(name.to_string(), buf.clone());
        buf
    }

    fn npw(&mut self, name: &str) -> Vec<f32> {
        if let Some(v) = self.np_small.get(name) {
            return v.clone();
        }
        let v = self.m.load_f32(name).expect("load_f32");
        self.np_small.insert(name.to_string(), v.clone());
        v
    }

    fn wf(&mut self, name: &str) -> Buffer {
        if let Some(b) = self.small.get(name) {
            return b.clone();
        }
        let a = self.npw(name);
        let buf = self.gpu.buffer(a.len() * 4);
        buf.f32(0, a.len()).copy_from_slice(&a);
        self.small.insert(name.to_string(), buf.clone());
        buf
    }

    /// Read every resident (dense) weight once. Returns the resident bytes.
    pub fn preload(&mut self) -> u64 {
        let nl = self.m.cfg.n_layer;
        let mut names: Vec<String> = self
            .m
            .main
            .tensors
            .iter()
            .filter(|t| {
                !(t.name.ends_with("_exps.weight") || t.name.starts_with(&format!("blk.{nl}.")) || t.name == "token_embd.weight"
                    || t.name == "per_layer_token_embd.weight")
                    && has_kernel(t.type_id)
                    && t.dims.len() >= 2
                    && t.dims[0] % 32 == 0
                    && !t.name.contains("ffn_gate_inp.weight")
            })
            .map(|t| t.name.clone())
            .collect();
        names.sort();
        for nm in names {
            self.w(&nm);
        }
        self.wb.values().map(|b| b.len as u64).sum()
    }

    // ------------------------------------------------------------------ encoding helpers
    #[allow(clippy::too_many_arguments)]
    fn mvg(&self, enc: &Enc, t: &WShape, wbuf: &Buffer, woff: u64, offs: &Buffer, n_mat: usize, x: &Buffer, xoff: usize,
           x_stride: usize, y: &Buffer, yoff: usize, y_stride: usize, tn: usize) {
        self.mvg_tok(enc, t, wbuf, woff, offs, n_mat, x, xoff, x_stride, y, yoff, y_stride, tn, None)
    }

    /// mvg with an explicit per-token output stride (floats), e.g. to write into a column block of a wider buffer.
    #[allow(clippy::too_many_arguments)]
    fn mvg_tok(&self, enc: &Enc, t: &WShape, wbuf: &Buffer, woff: u64, offs: &Buffer, n_mat: usize, x: &Buffer, xoff: usize,
               x_stride: usize, y: &Buffer, yoff: usize, y_stride: usize, tn: usize, y_tok: Option<u32>) {
        let rows = if t.dims.len() >= 2 { t.dims[1] } else { 1 };
        let cols = t.dims[0];
        let nrows: u64 = t.dims[1..].iter().product::<u64>().max(1);
        let rb = t.nbytes / nrows;
        let nchunk = cols / 32;
        let mut lanes = 32u64;
        while lanes > 1 && nchunk / lanes < self.chunks_per_lane as u64 {
            lanes /= 2;
        }
        assert!(nchunk % lanes == 0 || lanes == 1, "cols {cols}");
        let per_tg = 4 * (32 / lanes);
        let nt = if tn == 1 { 1 } else if tn == 2 { 2 } else if tn <= 4 { 4 } else { 8 };
        let kname = format!("mvg{nt}_{}", kernel_suffix(t.type_id));
        let args = MVGArgs {
            rows: rows as u32, cols: cols as u32, row_bytes: rb as u32, n: tn as u32, x_stride: x_stride as u32,
            y_stride: y_stride as u32, lanes: lanes as u32, x_tok: cols as u32, y_tok: y_tok.unwrap_or(rows as u32),
        };
        let binds: [Bind; 5] = [Some((wbuf, woff as usize)), Some((x, xoff)), Some((y, yoff)), None, Some((offs, 0))];
        self.gpu.dispatch(enc, &kname, &binds, &[(3, as_bytes(&args))],
                          [rows.div_ceil(per_tg) as usize, n_mat, tn.div_ceil(nt)], [128, 1, 1]);
    }

    /// Single-matrix mat-vec of a named weight: y[T, rows] = x[T, cols] @ W^T.
    fn mv(&mut self, enc: &Enc, name: &str, x: &Buffer, xoff: usize, y: &Buffer, yoff: usize, tn: usize) {
        let shape = WShape::of(self.m.tensor(name));
        let wb = self.w(name);
        let offs0 = self.b.offs0.clone();
        self.mvg(enc, &shape, &wb, 0, &offs0, 1, x, xoff, 0, y, yoff, 0, tn);
    }

    /// Mat-vec writing each token's rows at a per-token stride of `y_tok` floats.
    fn mv_tok(&mut self, enc: &Enc, name: &str, x: &Buffer, y: &Buffer, yoff: usize, y_tok: usize, tn: usize) {
        let shape = WShape::of(self.m.tensor(name));
        let wb = self.w(name);
        let offs0 = self.b.offs0.clone();
        self.mvg_tok(enc, &shape, &wb, 0, &offs0, 1, x, 0, 0, y, yoff, 0, tn, Some(y_tok as u32));
    }

    fn mv_shape(&mut self, enc: &Enc, name: &str, shape: &WShape, x: &Buffer, xoff: usize, y: &Buffer, yoff: usize, tn: usize) {
        let wb = self.w(name);
        let offs0 = self.b.offs0.clone();
        self.mvg(enc, shape, &wb, 0, &offs0, 1, x, xoff, 0, y, yoff, 0, tn);
    }

    fn k(&self, enc: &Enc, kernel: &str, bufs: &[Bind], params: &[(usize, &[u8])], groups: [usize; 3], tg: [usize; 3]) {
        self.gpu.dispatch(enc, kernel, bufs, params, groups, tg);
    }

    fn hc_mix(&mut self, enc: &Enc, prefix: &str, tn: usize, inj: Option<&Buffer>, res: Option<&Buffer>) {
        let c = self.m.cfg.clone();
        let (n, hc) = (c.n_embd, c.hc);
        let res = res.cloned().unwrap_or_else(|| self.b.res.clone());
        let (xn, li, lo, gate, mixed, inj_a) =
            (self.b.xn.clone(), self.b.li.clone(), self.b.lo.clone(), self.b.gate.clone(), self.b.mixed.clone(), self.b.inj_a.clone());
        let norm = self.wf(&format!("{prefix}norm.weight"));
        let a = NormArgs { n: n as u32, in_stride: n as u32, out_stride: n as u32, w_rows: hc as u32, eps: c.eps, mode: 0,
                           rows_per_group: 1, group_stride_in: n as u32, group_stride_out: n as u32 };
        self.k(enc, "norm_rows", &[Some((&res, 0)), Some((&norm, 0)), Some((&xn, 0))], &[(3, as_bytes(&a))], [tn * hc, 1, 1], [256, 1, 1]);
        let dname = if inj.is_some() { format!("{prefix}down_inject.weight") } else { format!("{prefix}down.weight") };
        let li_stride = self.m.tensor(&dname).info.dims[1] as u32;
        self.mv(enc, &dname, &xn, 0, &li, 0, tn);
        let injb = inj.cloned().unwrap_or(inj_a);
        let a = HCLoArgs { rank: c.hc_rank as u32, hc: if inj.is_some() { hc as u32 } else { 0 }, li_stride, s: 1.0 / hc as f32 };
        self.k(enc, "hc_lo", &[Some((&li, 0)), Some((&lo, 0)), Some((&injb, 0))], &[(3, as_bytes(&a))],
               [(c.hc_rank + hc).div_ceil(32), tn, 1], [32, 1, 1]);
        self.mv(enc, &format!("{prefix}up.weight"), &lo, 0, &gate, 0, tn);
        let a = HCMixArgs { n: n as u32, hc: hc as u32 };
        self.k(enc, "hc_finish", &[Some((&xn, 0)), Some((&gate, 0)), Some((&mixed, 0))], &[(3, as_bytes(&a))],
               [n.div_ceil(256), tn, 1], [256, 1, 1]);
    }

    fn hc_combine(&self, enc: &Enc, out: &Buffer, inj: &Buffer, tn: usize) {
        let c = &self.m.cfg;
        let a = HCMixArgs { n: c.n_embd as u32, hc: c.hc as u32 };
        self.k(enc, "hc_combine", &[Some((&self.b.res, 0)), Some((out, 0)), Some((inj, 0))], &[(3, as_bytes(&a))],
               [c.n_embd.div_ceil(256), c.hc, tn], [256, 1, 1]);
    }

    fn deltanet(&mut self, enc: &Enc, l: usize, tn: usize) {
        let c = self.m.cfg.clone();
        let p = format!("blk.{l}.");
        let (convst, ssm) = self.state[l].clone();
        let dummy = self.b.dummy.clone();
        let (mixed, qkvz, ba, conv, g, beta, gdn, y, blk) = (self.b.mixed.clone(), self.b.qkvz.clone(), self.b.ba.clone(),
            self.b.conv.clone(), self.b.g.clone(), self.b.beta.clone(), self.b.gdn.clone(), self.b.y.clone(), self.b.blk.clone());
        let ch = self.conv_ch;
        let zs = ch + c.ssm_inner; // per-token stride of qkvz: [q k v | z]
        if c.arch == Arch::Qwen35 {
            self.mv_tok(enc, &format!("{p}attn_qkv.weight"), &mixed, &qkvz, 0, zs, tn);
            self.mv_tok(enc, &format!("{p}attn_gate.weight"), &mixed, &qkvz, ch * 4, zs, tn);
            self.mv_tok(enc, &format!("{p}ssm_beta.weight"), &mixed, &ba, 0, 2 * c.ssm_nv, tn);
            self.mv_tok(enc, &format!("{p}ssm_alpha.weight"), &mixed, &ba, c.ssm_nv * 4, 2 * c.ssm_nv, tn);
        } else {
            self.mv(enc, &format!("{p}attn_qkv_gate.weight"), &mixed, 0, &qkvz, 0, tn);
            self.mv(enc, &format!("{p}ssm_beta_alpha.weight"), &mixed, 0, &ba, 0, tn);
        }
        let wconv = self.wf(&format!("{p}ssm_conv1d.weight"));
        let a = ConvArgs { ch: ch as u32, t: tn as u32, in_stride: zs as u32, k: c.conv_kernel as u32, snap: 0 };
        self.k(enc, "ssm_conv_silu", &[Some((&qkvz, 0)), Some((&convst, 0)), Some((&wconv, 0)), Some((&conv, 0)), None, Some((&dummy, 0))],
               &[(4, as_bytes(&a))], [ch.div_ceil(256), 1, 1], [256, 1, 1]);
        let a = NormArgs { n: c.ssm_dk as u32, in_stride: c.ssm_dk as u32, out_stride: c.ssm_dk as u32, w_rows: 1, eps: c.eps, mode: 1,
                           rows_per_group: (2 * c.ssm_nk) as u32, group_stride_in: ch as u32, group_stride_out: ch as u32 };
        self.k(enc, "norm_rows", &[Some((&conv, 0)), Some((&conv, 0)), Some((&conv, 0))], &[(3, as_bytes(&a))],
               [tn * 2 * c.ssm_nk, 1, 1], [128, 1, 1]);
        let dtb = self.wf(&format!("{p}ssm_dt.bias"));
        let ssma = self.wf(&format!("{p}ssm_a"));
        let a = GdnPrepArgs { nv: c.ssm_nv as u32 };
        self.k(enc, "gdn_prep", &[Some((&ba, 0)), Some((&dtb, 0)), Some((&ssma, 0)), Some((&g, 0)), Some((&beta, 0))],
               &[(5, as_bytes(&a))], [1, tn, 1], [c.ssm_nv, 1, 1]);
        let a = GdnArgs { s: c.ssm_dk as u32, nk: c.ssm_nk as u32, nv: c.ssm_nv as u32, t: tn as u32, ch: ch as u32,
                          scale: 1.0 / (c.ssm_dv as f32).sqrt(), snap: self.gdn_group_bits() };
        self.k(enc, "gdn_steps", &[Some((&ssm, 0)), Some((&conv, 0)), Some((&g, 0)), Some((&beta, 0)), Some((&gdn, 0)), None, Some((&dummy, 0))],
               &[(5, as_bytes(&a))], [c.ssm_nv, 1, 1], [c.ssm_dk, 1, 1]);
        let wn = self.wf(&format!("{p}ssm_norm.weight"));
        let a = NormGatedArgs { s: c.ssm_dv as u32, nv: c.ssm_nv as u32, z_stride: zs as u32, z_off: ch as u32, eps: c.eps };
        let ng = if c.arch == Arch::Qwen35 { "norm_gated_silu" } else { "norm_gated" };
        self.k(enc, ng, &[Some((&gdn, 0)), Some((&wn, 0)), Some((&qkvz, 0)), Some((&y, 0))], &[(4, as_bytes(&a))],
               [tn * c.ssm_nv, 1, 1], [c.ssm_dv, 1, 1]);
        self.mv(enc, &format!("{p}ssm_out.weight"), &y, 0, &blk, 0, tn);
    }

    fn attention(&mut self, enc: &Enc, l: usize, tn: usize) {
        let c = self.m.cfg.clone();
        let p = format!("blk.{l}.");
        let (kc, vc) = self.state[l].clone();
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let pos = self.pos;
        assert!(pos + tn <= self.max_ctx, "context beyond {} tokens needs the QSA indexer", self.max_ctx);
        let (mixed, qf, kx, qr, att, blk) =
            (self.b.mixed.clone(), self.b.qf.clone(), self.b.kx.clone(), self.b.qr.clone(), self.b.att.clone(), self.b.blk.clone());
        self.mv(enc, &format!("{p}attn_q.weight"), &mixed, 0, &qf, 0, tn);
        self.mv(enc, &format!("{p}attn_k.weight"), &mixed, 0, &kx, 0, tn);
        let row = nkv * hd * 4;
        self.mv(enc, &format!("{p}attn_v.weight"), &mixed, 0, &vc, pos * row, tn); // V straight into the cache
        let qn = self.wf(&format!("{p}attn_q_norm.weight"));
        let a = RopeArgs { hd: hd as u32, heads: nh as u32, in_stride: (2 * hd) as u32, tok_in: (nh * 2 * hd) as u32,
                           tok_out: (nh * hd) as u32, n_rot: c.n_rot as u32, pos0: pos as u32, base: c.rope_base, eps: c.eps };
        self.k(enc, "norm_rope", &[Some((&qf, 0)), Some((&qn, 0)), Some((&qr, 0))], &[(3, as_bytes(&a))], [tn * nh, 1, 1], [hd, 1, 1]);
        let kn = self.wf(&format!("{p}attn_k_norm.weight"));
        let a = RopeArgs { hd: hd as u32, heads: nkv as u32, in_stride: hd as u32, tok_in: (nkv * hd) as u32,
                           tok_out: (nkv * hd) as u32, n_rot: c.n_rot as u32, pos0: pos as u32, base: c.rope_base, eps: c.eps };
        self.k(enc, "norm_rope", &[Some((&kx, 0)), Some((&kn, 0)), Some((&kc, pos * row))], &[(3, as_bytes(&a))], [tn * nkv, 1, 1], [hd, 1, 1]);
        let a = AttnArgs { hd: hd as u32, nh: nh as u32, nkv: nkv as u32, pos0: pos as u32, scale: 1.0 / (hd as f32).sqrt() };
        self.k(enc, "attn_causal2", &[Some((&qr, 0)), Some((&kc, 0)), Some((&vc, 0)), Some((&att, 0))], &[(4, as_bytes(&a))], [nh, tn, 1], [hd, 1, 1]);
        let a = GateArgs { hd: hd as u32, nh: nh as u32 };
        self.k(enc, "attn_gate", &[Some((&att, 0)), Some((&qf, 0))], &[(2, as_bytes(&a))], [(nh * hd).div_ceil(256), tn, 1], [256, 1, 1]);
        self.mv(enc, &format!("{p}attn_output.weight"), &att, 0, &blk, 0, tn);
    }

    /// GdnArgs.snap bit 1 selects contiguous q/k head groups for the V heads (see gdn_steps).
    fn gdn_group_bits(&self) -> u32 {
        match std::env::var("Q4_GDN_GROUP").as_deref() {
            Ok("contig") => 2,
            Ok("tile") => 0,
            _ => 0,
        }
    }

    // ------------------------------------------------------------------ PLE (CPU)
    fn mm_now(&mut self, name: &str, x: &[f32], tn: usize) -> Vec<f32> {
        let rows = self.m.tensor(name).info.dims[1] as usize;
        let (tmpx, tmpy) = (self.b.tmpx.clone(), self.b.tmpy.clone());
        tmpx.f32(0, x.len()).copy_from_slice(x);
        let (cb, enc) = self.gpu.begin();
        self.mv(&enc, name, &tmpx, 0, &tmpy, 0, tn);
        self.gpu.end(cb, enc);
        tmpy.f32(0, tn * rows).to_vec()
    }

    fn ple_cpu(&mut self, tn: usize) {
        let c = self.m.cfg.clone();
        let (n, hc) = (c.n_embd, c.hc);
        let p = format!("blk.{}.", c.ple_layer);
        let emb = std::mem::take(&mut self.engram);
        let mut key = self.mm_now(&format!("{p}ple_key.weight"), &emb, tn); // [T, hc*n]
        let value = self.mm_now(&format!("{p}ple_value.weight"), &emb, tn); // [T, n]
        self.engram = emb;
        let nk = self.npw(&format!("{p}ple_norm_key.weight"));
        let nq = self.npw(&format!("{p}ple_norm_query.weight"));
        let nc = self.npw(&format!("{p}ple_norm_conv.weight"));
        let wconv = self.npw(&format!("{p}ple_conv1d.weight")); // [hc*n, K] (file order)
        let res = self.b.res.f32(0, tn * hc * n);
        rms_inplace(&mut key, n, c.eps);
        for (i, v) in key.iter_mut().enumerate() {
            *v *= nk[i % (hc * n)];
        }
        let mut query = res.to_vec();
        rms_inplace(&mut query, n, c.eps);
        for (i, v) in query.iter_mut().enumerate() {
            *v *= nq[i % (hc * n)];
        }
        let sqrt_n = (n as f32).sqrt();
        let mut gated = vec![0f32; tn * hc * n];
        for t in 0..tn {
            for h in 0..hc {
                let o = (t * hc + h) * n;
                let s: f32 = (0..n).map(|i| key[o + i] * query[o + i]).sum::<f32>() / sqrt_n;
                let sign = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 }; // numpy sign
                let gte = sigmoid(sign * s.abs().max(1e-6).sqrt());
                for i in 0..n {
                    gated[o + i] = value[t * n + i] * gte;
                }
            }
        }
        let mut normed = gated.clone();
        rms_inplace(&mut normed, n, c.eps);
        for (i, v) in normed.iter_mut().enumerate() {
            *v *= nc[i % (hc * n)];
        }
        let w = hc * n;
        let kk = c.ple_conv_kernel;
        let hist_rows = self.ple_hist.len() / w;
        let mut padded = Vec::with_capacity((hist_rows + tn) * w);
        padded.extend_from_slice(&self.ple_hist);
        padded.extend_from_slice(&normed);
        let mut out = vec![0f32; tn * w];
        for k in 0..kk {
            let r0 = k * c.ple_ngram;
            for t in 0..tn {
                let src = &padded[(r0 + t) * w..(r0 + t + 1) * w];
                let dst = &mut out[t * w..(t + 1) * w];
                for ch in 0..w {
                    dst[ch] += wconv[ch * kk + k] * src[ch];
                }
            }
        }
        let tail = padded.len() - self.ple_hist.len();
        self.ple_hist.copy_from_slice(&padded[tail..]);
        for i in 0..tn * w {
            res[i] = res[i] + gated[i] + silu(out[i]);
        }
    }

    // ------------------------------------------------------------------ experts
    fn route_plan(&mut self, l: usize, tn: usize) -> Routed {
        let c = self.m.cfg.clone();
        let (ne, k) = (c.n_expert, c.n_expert_used);
        let logits = self.b.logits.f32(0, tn * ne).to_vec();
        let mut top = Vec::with_capacity(tn);
        let mut wts = Vec::with_capacity(tn);
        for t in 0..tn {
            let row = &logits[t * ne..(t + 1) * ne];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut p: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
            let s: f32 = p.iter().sum();
            p.iter_mut().for_each(|v| *v /= s);
            let mut idx: Vec<u32> = (0..ne as u32).collect();
            idx.sort_by(|&a, &b| p[b as usize].partial_cmp(&p[a as usize]).unwrap()); // stable: ties keep index order
            let sel: Vec<u32> = idx[..k].to_vec();
            let w: Vec<f32> = sel.iter().map(|&e| p[e as usize]).collect();
            let ws: f32 = w.iter().sum();
            wts.push(w.iter().map(|v| v / ws).collect());
            top.push(sel);
        }
        let mut uniq: Vec<u32> = top.iter().flatten().cloned().collect();
        uniq.sort_unstable();
        uniq.dedup();
        let pre = format!("blk.{l}.");
        let tens: Vec<Tensor> = ["gate", "up", "down"].iter().map(|x| self.m.tensor(&format!("{pre}ffn_{x}_exps.weight")).clone()).collect();
        let e_count = tens[0].info.dims[2];
        let per = [tens[0].info.nbytes / e_count, tens[1].info.nbytes / e_count, tens[2].info.nbytes / e_count];
        let span: u64 = per.iter().sum();
        let ts = [WShape::of(&tens[0]), WShape::of(&tens[1]), WShape::of(&tens[2])];
        let mut reads = Vec::new();
        let push_reads = |e: u32, base: u64, reads: &mut Vec<(Split, u64, usize, u64)>| {
            let mut acc = 0u64;
            for (kk, t) in tens.iter().enumerate() {
                reads.push((t.split, t.info.offset + e as u64 * per[kk], per[kk] as usize, base + acc));
                acc += per[kk];
            }
        };
        let (buf, offs, read_bytes);
        if self.cache.is_some() && uniq.len() <= self.n_slots {
            let mut o: Vec<Option<u64>> = Vec::with_capacity(uniq.len());
            let mut missing = 0u64;
            for &e in &uniq {
                match self.lru.get_touch((l as u32, e)) {
                    Some(slot) => {
                        self.stats.cache_hits += 1;
                        o.push(Some(slot as u64 * self.slot_bytes));
                    }
                    None => {
                        self.stats.cache_misses += 1;
                        missing += 1;
                        o.push(None);
                    }
                }
            }
            let in_use: Vec<(u32, u32)> = uniq.iter().map(|&e| (l as u32, e)).collect();
            for (i, &e) in uniq.iter().enumerate() {
                if o[i].is_some() {
                    continue;
                }
                let slot = if self.lru.len() < self.n_slots { self.lru.len() } else { self.lru.evict(&in_use) };
                self.lru.insert((l as u32, e), slot);
                let off = slot as u64 * self.slot_bytes;
                o[i] = Some(off);
                push_reads(e, off, &mut reads);
            }
            buf = self.cache.clone().unwrap();
            offs = o.into_iter().map(|v| v.unwrap()).collect();
            read_bytes = span * missing;
        } else {
            let need = (span as usize) * uniq.len();
            if self.stage.as_ref().map(|s| s.len < need).unwrap_or(true) {
                self.stage = Some(self.gpu.buffer(need));
            }
            buf = self.stage.clone().unwrap();
            offs = (0..uniq.len() as u64).map(|i| i * span).collect::<Vec<u64>>();
            for (i, &e) in uniq.iter().enumerate() {
                push_reads(e, offs[i], &mut reads);
            }
            read_bytes = span * uniq.len() as u64;
        }
        Routed { top, wts, uniq, per, ts, buf, offs, reads, read_bytes }
    }

    fn do_reads(&self, r: &Routed) {
        let m = &self.m;
        r.reads.par_iter().for_each(|&(split, foff, n, boff)| read_into(m, &r.buf, boff, split, foff, n));
    }

    fn encode_shared(&mut self, enc: &Enc, l: usize, tn: usize) {
        let p = format!("blk.{l}.");
        let f = self.m.cfg.n_ff_exp;
        let (mixed, sg_g, sg_u, sg_h, sh) = (self.b.mixed.clone(), self.b.sg_g.clone(), self.b.sg_u.clone(), self.b.sg_h.clone(), self.b.sh.clone());
        self.mv(enc, &format!("{p}ffn_gate_shexp.weight"), &mixed, 0, &sg_g, 0, tn);
        self.mv(enc, &format!("{p}ffn_up_shexp.weight"), &mixed, 0, &sg_u, 0, tn);
        let cnt = (tn * f) as u32;
        self.k(enc, "swiglu2", &[Some((&sg_g, 0)), Some((&sg_u, 0)), Some((&sg_h, 0))], &[(3, as_bytes(&cnt))],
               [(tn * f).div_ceil(256), 1, 1], [256, 1, 1]);
        self.mv(enc, &format!("{p}ffn_down_shexp.weight"), &sg_h, 0, &sh, 0, tn);
    }

    fn combine(&self, enc: &Enc, tn: usize) {
        let c = &self.m.cfg;
        let b = &self.b;
        let a = CombineArgs { n: c.n_embd as u32, k: c.n_expert_used as u32 };
        self.k(enc, "moe_combine_idx", &[Some((&b.d, 0)), Some((&b.wts, 0)), Some((&b.ridx, 0)), Some((&b.sh, 0)), Some((&b.sgv, 0)), Some((&b.ffn, 0))],
               &[(6, as_bytes(&a))], [c.n_embd.div_ceil(256), tn, 1], [256, 1, 1]);
    }

    /// Decode: gate+up of all routed experts in ONE dispatch, all downs in one more.
    fn experts_batched(&self, enc: &Enc, h: &Routed) {
        let c = &self.m.cfg;
        let (n, f, k) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        let b = &self.b;
        let ne = h.uniq.len();
        assert_eq!(h.ts[0].type_id, h.ts[1].type_id, "gate/up types differ");
        let gu = b.offs_gu.u32(2 * k);
        for (i, &o) in h.offs.iter().enumerate() {
            gu[i] = o as u32;
            gu[ne + i] = (o + h.per[0]) as u32;
        }
        let od = b.offs_d.u32(k);
        for (i, &o) in h.offs.iter().enumerate() {
            od[i] = (o + h.per[0] + h.per[1]) as u32;
        }
        let ridx = b.ridx.u32(k);
        for (j, &e) in h.top[0].iter().enumerate() {
            ridx[j] = h.uniq.iter().position(|&u| u == e).unwrap() as u32;
        }
        b.wts.f32(0, k).copy_from_slice(&h.wts[0]);
        self.mvg(enc, &h.ts[0], &h.buf, 0, &b.offs_gu, 2 * ne, &b.mixed, 0, 0, &b.egu, 0, f, 1);
        let cnt = (ne * f) as u32;
        self.k(enc, "swiglu2", &[Some((&b.egu, 0)), Some((&b.egu, ne * f * 4)), Some((&b.eh, 0))], &[(3, as_bytes(&cnt))],
               [(ne * f).div_ceil(256), 1, 1], [256, 1, 1]);
        self.mvg(enc, &h.ts[2], &h.buf, 0, &b.offs_d, ne, &b.eh, 0, f, &b.d, 0, n, 1);
        self.combine(enc, 1);
    }

    /// T <= 8: every (token, expert) pair is one matrix of a batched dispatch.
    fn experts_pairs(&self, enc: &Enc, tn: usize, h: &Routed) {
        let c = &self.m.cfg;
        let (n, f, k) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        let b = &self.b;
        let np = tn * k;
        let base: Vec<u64> = h.top.iter().flatten().map(|e| h.offs[h.uniq.iter().position(|u| u == e).unwrap()]).collect();
        let gu = b.offs_gu.u32(2 * np);
        for (i, &o) in base.iter().enumerate() {
            gu[i] = o as u32;
            gu[np + i] = (o + h.per[0]) as u32;
        }
        let od = b.offs_d.u32(np);
        for (i, &o) in base.iter().enumerate() {
            od[i] = (o + h.per[0] + h.per[1]) as u32;
        }
        let mixed = b.mixed.f32(0, tn * n).to_vec();
        let xg2 = b.xg2.f32(0, 2 * np * n);
        for half in 0..2 {
            for t in 0..tn {
                for s in 0..k {
                    let r = half * np + t * k + s;
                    xg2[r * n..(r + 1) * n].copy_from_slice(&mixed[t * n..(t + 1) * n]);
                }
            }
        }
        let ridx = b.ridx.u32(np);
        for (i, v) in ridx.iter_mut().enumerate() {
            *v = i as u32;
        }
        let w: Vec<f32> = h.wts.iter().flatten().cloned().collect();
        b.wts.f32(0, np).copy_from_slice(&w);
        self.mvg(enc, &h.ts[0], &h.buf, 0, &b.offs_gu, 2 * np, &b.xg2, 0, n, &b.egu, 0, f, 1);
        let cnt = (np * f) as u32;
        self.k(enc, "swiglu2", &[Some((&b.egu, 0)), Some((&b.egu, np * f * 4)), Some((&b.eh, 0))], &[(3, as_bytes(&cnt))],
               [(np * f).div_ceil(256), 1, 1], [256, 1, 1]);
        self.mvg(enc, &h.ts[2], &h.buf, 0, &b.offs_d, np, &b.eh, 0, f, &b.d, 0, n, 1);
        self.combine(enc, tn);
    }

    /// General path (prefill, T > 8): rows grouped per expert, one dispatch per expert and matrix.
    fn experts_general(&self, enc: &Enc, tn: usize, h: &Routed) {
        let c = &self.m.cfg;
        let (n, f, k) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        let b = &self.b;
        let mixed = b.mixed.f32(0, tn * n).to_vec();
        let xg = b.xg.f32(0, tn * k * n);
        let mut ridx = vec![0u32; tn * k];
        let mut base = 0usize;
        let mut plan = Vec::with_capacity(h.uniq.len());
        for (i, &e) in h.uniq.iter().enumerate() {
            let mut nrow = 0;
            for t in 0..tn {
                for s in 0..k {
                    if h.top[t][s] == e {
                        let r = base + nrow;
                        xg[r * n..(r + 1) * n].copy_from_slice(&mixed[t * n..(t + 1) * n]);
                        ridx[t * k + s] = r as u32;
                        nrow += 1;
                    }
                }
            }
            plan.push((i, base, nrow));
            base += nrow;
        }
        b.ridx.u32(tn * k).copy_from_slice(&ridx);
        let w: Vec<f32> = h.wts.iter().flatten().cloned().collect();
        b.wts.f32(0, tn * k).copy_from_slice(&w);
        for &(i, r0, nrow) in &plan {
            let off = h.offs[i];
            self.mvg(enc, &h.ts[0], &h.buf, off, &b.offs0, 1, &b.xg, r0 * n * 4, 0, &b.eg, r0 * f * 4, 0, nrow);
            self.mvg(enc, &h.ts[1], &h.buf, off + h.per[0], &b.offs0, 1, &b.xg, r0 * n * 4, 0, &b.eu, r0 * f * 4, 0, nrow);
        }
        let cnt = (base * f) as u32;
        self.k(enc, "swiglu2", &[Some((&b.eg, 0)), Some((&b.eu, 0)), Some((&b.eh, 0))], &[(3, as_bytes(&cnt))],
               [(base * f).div_ceil(256), 1, 1], [256, 1, 1]);
        for &(i, r0, nrow) in &plan {
            self.mvg(enc, &h.ts[2], &h.buf, h.offs[i] + h.per[0] + h.per[1], &b.offs0, 1, &b.eh, r0 * f * 4, 0, &b.d, r0 * n * 4, 0, nrow);
        }
        self.combine(enc, tn);
    }

    fn encode_experts(&self, enc: &Enc, tn: usize, h: &Routed) {
        if tn == 1 {
            self.experts_batched(enc, h)
        } else if tn <= 8 {
            self.experts_pairs(enc, tn, h)
        } else {
            self.experts_general(enc, tn, h)
        }
    }

    // ------------------------------------------------------------------ forward
    /// Run the tokens through the model; returns the logits of the last token.
    pub fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        objc2::rc::autoreleasepool(|_| self.forward_inner(tokens))
    }

    fn forward_inner(&mut self, tokens: &[u32]) -> Vec<f32> {
        if self.m.cfg.arch == Arch::Qwen35 {
            return self.forward_dense(tokens);
        }
        if self.m.cfg.arch == Arch::Gemma4 {
            return self.forward_gemma(tokens);
        }
        let c = self.m.cfg.clone();
        let tn = tokens.len();
        assert!(tn >= 1 && tn <= self.max_t);
        let (n, hc) = (c.n_embd, c.hc);
        let tc = Instant::now();
        let mut rows = Vec::with_capacity(tn * c.ple_heads);
        for &tok in tokens {
            let ctx = self.m.ple_context(&self.history, tok);
            rows.extend(self.m.ple_rows_for(&ctx));
            self.history.push(tok);
        }
        let tf = Instant::now();
        let m = &self.m;
        let chunks: Vec<Vec<f32>> = rows
            .par_chunks(c.ple_heads)
            .map(|r| m.rows_f32("per_layer_token_embd.weight", r).expect("engram rows"))
            .collect();
        self.engram = chunks.concat();
        self.stats.flash_s += tf.elapsed().as_secs_f64();
        let ids: Vec<u64> = tokens.iter().map(|&t| t as u64).collect();
        let emb = self.m.rows_f32("token_embd.weight", &ids).expect("token rows");
        let res = self.b.res.f32(0, tn * hc * n);
        for t in 0..tn {
            for h in 0..hc {
                res[(t * hc + h) * n..(t * hc + h + 1) * n].copy_from_slice(&emb[t * n..(t + 1) * n]);
            }
        }
        self.stats.cpu_s += tc.elapsed().as_secs_f64();
        let (inj_a, inj_f, blk, ffn, mixed, logits, sgv, out) = (self.b.inj_a.clone(), self.b.inj_f.clone(), self.b.blk.clone(),
            self.b.ffn.clone(), self.b.mixed.clone(), self.b.logits.clone(), self.b.sgv.clone(), self.b.out.clone());
        let (mut cb, mut enc) = self.gpu.begin();
        for l in 0..c.n_layer {
            let p = format!("blk.{l}.");
            if l == c.ple_layer {
                self.gpu.end(cb, enc);
                let tc = Instant::now();
                self.ple_cpu(tn);
                self.stats.cpu_s += tc.elapsed().as_secs_f64();
                (cb, enc) = self.gpu.begin();
            }
            self.hc_mix(&enc, &format!("{p}hc_attn_"), tn, Some(&inj_a), None);
            if c.recurrent[l] {
                self.deltanet(&enc, l, tn);
            } else {
                self.attention(&enc, l, tn);
            }
            self.hc_combine(&enc, &blk, &inj_a, tn);
            self.hc_mix(&enc, &format!("{p}hc_ffn_"), tn, Some(&inj_f), None);
            self.mv(&enc, &format!("{p}ffn_gate_inp.weight"), &mixed, 0, &logits, 0, tn);
            let shexp = format!("{p}ffn_gate_inp_shexp.weight");
            let vshape = WShape::vec(self.m.tensor(&shexp));
            self.mv_shape(&enc, &shexp, &vshape, &mixed, 0, &sgv, 0, tn);
            self.gpu.end(cb, enc); // the one sync of the layer
            let tc = Instant::now();
            let h = self.route_plan(l, tn);
            self.stats.cpu_s += tc.elapsed().as_secs_f64();
            let (cb2, enc2) = self.gpu.begin();
            self.encode_shared(&enc2, l, tn);
            self.gpu.commit(cb2, enc2); // shared expert runs during the flash reads
            let tr = Instant::now();
            self.do_reads(&h);
            self.stats.flash_s += tr.elapsed().as_secs_f64();
            self.stats.expert_bytes += h.read_bytes;
            self.stats.experts_unique += h.uniq.len() as u64;
            (cb, enc) = self.gpu.begin();
            let tc = Instant::now();
            self.encode_experts(&enc, tn, &h);
            self.hc_combine(&enc, &ffn, &inj_f, tn);
            self.stats.cpu_s += tc.elapsed().as_secs_f64();
        }
        self.hc_mix(&enc, "output_hc_", tn, None, None);
        self.mv(&enc, "output.weight", &mixed, (tn - 1) * n * 4, &out, 0, 1);
        self.gpu.end(cb, enc);
        self.pos += tn;
        out.f32(0, c.vocab).to_vec()
    }

    fn norm(&mut self, enc: &Enc, x: &Buffer, xoff: usize, wname: &str, y: &Buffer, rows: usize) {
        let c = self.m.cfg.clone();
        let w = self.wf(wname);
        let a = NormArgs { n: c.n_embd as u32, in_stride: c.n_embd as u32, out_stride: c.n_embd as u32, w_rows: 1, eps: c.eps, mode: 0,
                           rows_per_group: 1, group_stride_in: c.n_embd as u32, group_stride_out: c.n_embd as u32 };
        self.k(enc, "norm_rows", &[Some((x, xoff)), Some((&w, 0)), Some((y, 0))], &[(3, as_bytes(&a))], [rows, 1, 1], [256, 1, 1]);
    }

    fn add(&self, enc: &Enc, res: &Buffer, x: &Buffer, n: usize) {
        let nn = n as u32;
        self.k(enc, "add_rows", &[Some((res, 0)), Some((x, 0))], &[(2, as_bytes(&nn))], [n.div_ceil(256), 1, 1], [256, 1, 1]);
    }

    /// Qwen3.5 dense forward: pre-norm residual blocks (DeltaNet or gated attention, then SwiGLU FFN),
    /// final norm and the tied output head. One command buffer for the whole ubatch.
    fn forward_dense(&mut self, tokens: &[u32]) -> Vec<f32> {
        let c = self.m.cfg.clone();
        let tn = tokens.len();
        assert!(tn >= 1 && tn <= self.max_t);
        let n = c.n_embd;
        let tc = Instant::now();
        let ids: Vec<u64> = tokens.iter().map(|&t| t as u64).collect();
        let emb = self.m.rows_f32("token_embd.weight", &ids).expect("token rows");
        self.b.res.f32(0, tn * n).copy_from_slice(&emb);
        self.history.extend_from_slice(tokens);
        self.stats.cpu_s += tc.elapsed().as_secs_f64();
        let (res, mixed, blk, ffg, ffu, ffh, out) = (self.b.res.clone(), self.b.mixed.clone(), self.b.blk.clone(),
            self.b.ffg.clone(), self.b.ffu.clone(), self.b.ffh.clone(), self.b.out.clone());
        let dbg = std::env::var_os("Q4_DEBUG_LAYERS").is_some();
        let (mut cb, mut enc) = self.gpu.begin();
        // debug: flush the GPU and print the sum of a buffer under llama.cpp's tensor name
        macro_rules! dump {
            ($name:expr, $buf:expr, $len:expr) => {
                if dbg {
                    self.gpu.end(cb, enc);
                    let v = $buf.f32(0, $len);
                    eprintln!("[layers] {} sum {:.6}", $name, v.iter().map(|x| *x as f64).sum::<f64>());
                    (cb, enc) = self.gpu.begin();
                }
            };
        }
        dump!("model.input_embed", res, tn * n);
        for l in 0..c.n_layer {
            let p = format!("blk.{l}.");
            self.norm(&enc, &res, 0, &format!("{p}attn_norm.weight"), &mixed, tn);
            dump!(format!("attn_norm-{l}"), mixed, tn * n);
            if c.recurrent[l] {
                self.deltanet(&enc, l, tn);
                if l == 0 {
                    let (conv, gdn) = (self.b.conv.clone(), self.b.gdn.clone());
                    dump!("conv_output_silu-0 (after l2 norm of q,k)", conv, tn * self.conv_ch);
                    dump!("gdn_out-0 (core attn, before gated norm)", gdn, tn * c.ssm_inner);
                    if dbg {
                        let zs = self.conv_ch + c.ssm_inner;
                        let q = self.b.qkvz.f32(0, tn * zs);
                        let z: f64 = (0..tn).map(|t| q[t * zs + self.conv_ch..t * zs + zs].iter().map(|x| *x as f64).sum::<f64>()).sum();
                        let qkv: f64 = (0..tn).map(|t| q[t * zs..t * zs + self.conv_ch].iter().map(|x| *x as f64).sum::<f64>()).sum();
                        eprintln!("[layers] linear_attn_qkv_mixed-0 sum {qkv:.6}");
                        eprintln!("[layers] z-0 sum {z:.6}");
                    }
                    let y = self.b.y.clone();
                    dump!("final_output-0 (gated norm)", y, tn * c.ssm_inner);
                }
                dump!(format!("linear_attn_out-{l}"), blk, tn * n);
            } else {
                self.attention(&enc, l, tn);
                dump!(format!("attn_output-{l}"), blk, tn * n);
            }
            self.add(&enc, &res, &blk, tn * n);
            dump!(format!("attn_residual-{l}"), res, tn * n);
            self.norm(&enc, &res, 0, &format!("{p}post_attention_norm.weight"), &mixed, tn);
            self.mv(&enc, &format!("{p}ffn_gate.weight"), &mixed, 0, &ffg, 0, tn);
            self.mv(&enc, &format!("{p}ffn_up.weight"), &mixed, 0, &ffu, 0, tn);
            let cnt = (tn * c.n_ff) as u32;
            self.k(&enc, "swiglu2", &[Some((&ffg, 0)), Some((&ffu, 0)), Some((&ffh, 0))], &[(3, as_bytes(&cnt))],
                   [(tn * c.n_ff).div_ceil(256), 1, 1], [256, 1, 1]);
            self.mv(&enc, &format!("{p}ffn_down.weight"), &ffh, 0, &blk, 0, tn);
            dump!(format!("ffn_out-{l}"), blk, tn * n);
            self.add(&enc, &res, &blk, tn * n);
            dump!(format!("post_ffn-{l}"), res, tn * n);
        }
        self.norm(&enc, &res, (tn - 1) * n * 4, "output_norm.weight", &mixed, 1);
        let head = if c.tied_output { "token_embd.weight" } else { "output.weight" };
        self.mv(&enc, head, &mixed, 0, &out, 0, 1);
        self.gpu.end(cb, enc);
        self.pos += tn;
        if std::env::var_os("Q4_DEBUG_HEAD").is_some() {
            // cross-check the GPU head against a CPU dot product with the validated CPU dequant
            let h = mixed.f32(0, n).to_vec();
            let hn: f32 = h.iter().map(|v| v * v).sum::<f32>().sqrt();
            for id in [11u32, 279, 0, 100000, 248000] {
                let row = self.m.rows_f32(head, &[id as u64]).unwrap();
                let cpu: f32 = row.iter().zip(&h).map(|(a, b)| a * b).sum();
                eprintln!("[debug] |h|={hn:.3} token {id}: gpu {:.5} cpu {:.5}", out.f32(0, c.vocab)[id as usize], cpu);
            }
            let r = self.b.res.f32((tn - 1) * n, n);
            eprintln!("[debug] residual last token: max |x| {:.3}, mean |x| {:.4}",
                      r.iter().fold(0f32, |m, v| m.max(v.abs())), r.iter().map(|v| v.abs()).sum::<f32>() / n as f32);
        }
        out.f32(0, c.vocab).to_vec()
    }

    /// Gemma 4 forward (llama.cpp gemma4.cpp): scaled embeddings + per-layer embeddings, then per layer
    /// pre/post-normed attention (sliding-window or global, shared KV in the tail), pre/post-normed GELU
    /// FFN, the per-layer-embedding block and the layer scale; final norm, tied head, softcap.
    fn forward_gemma(&mut self, tokens: &[u32]) -> Vec<f32> {
        let c = self.m.cfg.clone();
        let tn = tokens.len();
        assert!(tn >= 1 && tn <= self.max_t);
        assert!(self.pos + tn <= self.max_ctx, "context beyond {} tokens", self.max_ctx);
        let (n, nl, ple) = (c.n_embd, c.n_layer, c.ple_dim);
        let tc = Instant::now();
        let ids: Vec<u64> = tokens.iter().map(|&t| t as u64).collect();
        let mut emb = self.m.rows_f32("token_embd.weight", &ids).expect("token rows");
        let es = (n as f32).sqrt();
        emb.iter_mut().for_each(|v| *v *= es);
        self.b.res.f32(0, tn * n).copy_from_slice(&emb);
        // per-layer table rows, scaled by sqrt(ple) / sqrt(2) (llama.cpp folds per_layer_input_scale here)
        let mut plr = self.m.rows_f32("per_layer_token_embd.weight", &ids).expect("per-layer rows");
        let ps = (ple as f32).sqrt() / 2f32.sqrt();
        plr.iter_mut().for_each(|v| *v *= ps);
        self.b.plin.f32(0, tn * nl * ple).copy_from_slice(&plr);
        self.history.extend_from_slice(tokens);
        self.stats.cpu_s += tc.elapsed().as_secs_f64();
        if !self.small.contains_key("__ple_norm_w") {
            let w: Vec<f32> = self.npw("per_layer_proj_norm.weight").iter().map(|v| v / 2f32.sqrt()).collect();
            let buf = self.gpu.buffer(w.len() * 4);
            buf.f32(0, w.len()).copy_from_slice(&w);
            self.small.insert("__ple_norm_w".into(), buf);
        }
        let ple_w = self.small["__ple_norm_w"].clone();
        let ropef = self.wf("rope_freqs.weight");
        let (res, mixed, blk, ffg, ffu, ffh, out) = (self.b.res.clone(), self.b.mixed.clone(), self.b.blk.clone(),
            self.b.ffg.clone(), self.b.ffu.clone(), self.b.ffh.clone(), self.b.out.clone());
        let (pl, plin, pg, vtmp, qf, qr, kx, att) = (self.b.pl.clone(), self.b.plin.clone(), self.b.pg.clone(), self.b.vtmp.clone(),
            self.b.qf.clone(), self.b.qr.clone(), self.b.kx.clone(), self.b.att.clone());
        let dbg = std::env::var_os("Q4_DEBUG_LAYERS").is_some();
        let (mut cb, mut enc) = self.gpu.begin();
        macro_rules! dump {
            ($name:expr, $buf:expr, $len:expr) => {
                if dbg {
                    self.gpu.end(cb, enc);
                    let v = $buf.f32(0, $len);
                    eprintln!("[layers] {} sum {:.6}", $name, v.iter().map(|x| *x as f64).sum::<f64>());
                    (cb, enc) = self.gpu.begin();
                }
            };
        }
        dump!("inp_scaled", res, tn * n);
        // per-layer inputs: rms_norm(proj(x)) * w / sqrt(2) + table rows   -> pl [T][L][ple]
        self.mv(&enc, "per_layer_model_proj.weight", &res, 0, &pl, 0, tn);
        let a = NormArgs { n: ple as u32, in_stride: ple as u32, out_stride: ple as u32, w_rows: 1, eps: c.eps * n as f32, mode: 0,
                           rows_per_group: 1, group_stride_in: ple as u32, group_stride_out: ple as u32 };
        self.k(&enc, "norm_rows", &[Some((&pl, 0)), Some((&ple_w, 0)), Some((&pl, 0))], &[(3, as_bytes(&a))], [tn * nl, 1, 1], [256, 1, 1]);
        self.add(&enc, &pl, &plin, tn * nl * ple);
        dump!("inp_per_layer", pl, tn * nl * ple);
        for l in 0..nl {
            let p = format!("blk.{l}.");
            let swa = c.is_swa[l];
            let hd = if swa { c.head_dim_swa } else { c.head_dim };
            let (nq, nk) = (c.n_head * hd, c.n_head_kv * hd);
            let (n_rot, base) = if swa { (c.n_rot_swa, c.rope_base_swa) } else { (c.n_rot, c.rope_base) };
            let (kc, vc) = self.state[l].clone();
            self.norm(&enc, &res, 0, &format!("{p}attn_norm.weight"), &mixed, tn);
            self.mv(&enc, &format!("{p}attn_q.weight"), &mixed, 0, &qf, 0, tn);
            let qn = self.wf(&format!("{p}attn_q_norm.weight"));
            let ra = RopeGArgs { hd: hd as u32, heads: c.n_head as u32, in_stride: hd as u32, tok_in: nq as u32, tok_out: nq as u32,
                                 n_rot: n_rot as u32, pos0: self.pos as u32, base, eps: c.eps, use_w: 1, use_ff: (!swa) as u32 };
            self.k(&enc, "norm_rope_g", &[Some((&qf, 0)), Some((&qn, 0)), Some((&qr, 0)), None, Some((&ropef, 0))],
                   &[(3, as_bytes(&ra))], [tn * c.n_head, 1, 1], [hd, 1, 1]);
            if l < c.kv_from_start {
                let row = nk * 4;
                self.mv(&enc, &format!("{p}attn_k.weight"), &mixed, 0, &kx, 0, tn);
                let kn = self.wf(&format!("{p}attn_k_norm.weight"));
                let ka = RopeGArgs { heads: c.n_head_kv as u32, tok_in: nk as u32, tok_out: nk as u32, ..ra };
                self.k(&enc, "norm_rope_g", &[Some((&kx, 0)), Some((&kn, 0)), Some((&kc, self.pos * row)), None, Some((&ropef, 0))],
                       &[(3, as_bytes(&ka))], [tn * c.n_head_kv, 1, 1], [hd, 1, 1]);
                self.mv(&enc, &format!("{p}attn_v.weight"), &mixed, 0, &vtmp, 0, tn);
                let va = RopeGArgs { n_rot: 0, use_w: 0, use_ff: 0, ..ka };
                self.k(&enc, "norm_rope_g", &[Some((&vtmp, 0)), Some((&kn, 0)), Some((&vc, self.pos * row)), None, Some((&ropef, 0))],
                       &[(3, as_bytes(&va))], [tn * c.n_head_kv, 1, 1], [hd, 1, 1]);
            }
            let aa = AttnWArgs { hd: hd as u32, nh: c.n_head as u32, nkv: c.n_head_kv as u32, pos0: self.pos as u32, scale: 1.0,
                                 window: if swa { c.n_swa as u32 } else { 0 } };
            self.k(&enc, "attn_win", &[Some((&qr, 0)), Some((&kc, 0)), Some((&vc, 0)), Some((&att, 0))], &[(4, as_bytes(&aa))],
                   [c.n_head, tn, 1], [hd, 1, 1]);
            self.mv(&enc, &format!("{p}attn_output.weight"), &att, 0, &blk, 0, tn);
            self.norm(&enc, &blk, 0, &format!("{p}post_attention_norm.weight"), &blk, tn);
            self.add(&enc, &res, &blk, tn * n);
            dump!(format!("attn_out-{l}"), res, tn * n);
            self.norm(&enc, &res, 0, &format!("{p}ffn_norm.weight"), &mixed, tn);
            self.mv(&enc, &format!("{p}ffn_gate.weight"), &mixed, 0, &ffg, 0, tn);
            self.mv(&enc, &format!("{p}ffn_up.weight"), &mixed, 0, &ffu, 0, tn);
            let cnt = (tn * c.n_ff) as u32;
            self.k(&enc, "geglu", &[Some((&ffg, 0)), Some((&ffu, 0)), Some((&ffh, 0))], &[(3, as_bytes(&cnt))],
                   [(tn * c.n_ff).div_ceil(256), 1, 1], [256, 1, 1]);
            self.mv(&enc, &format!("{p}ffn_down.weight"), &ffh, 0, &blk, 0, tn);
            self.norm(&enc, &blk, 0, &format!("{p}post_ffw_norm.weight"), &blk, tn);
            self.add(&enc, &res, &blk, tn * n);
            dump!(format!("pe_in-{l}"), res, tn * n);
            self.mv(&enc, &format!("{p}inp_gate.weight"), &res, 0, &pg, 0, tn);
            let ga = GeluMulArgs { per_tok: ple as u32, stride: (nl * ple) as u32, off: (l * ple) as u32, total: (tn * ple) as u32 };
            self.k(&enc, "gelu_mul", &[Some((&pg, 0)), Some((&pl, 0))], &[(2, as_bytes(&ga))], [(tn * ple).div_ceil(256), 1, 1], [256, 1, 1]);
            self.mv(&enc, &format!("{p}proj.weight"), &pg, 0, &blk, 0, tn);
            self.norm(&enc, &blk, 0, &format!("{p}post_norm.weight"), &blk, tn);
            self.add(&enc, &res, &blk, tn * n);
            let sc = self.wf(&format!("{p}layer_output_scale.weight"));
            let cntn = (tn * n) as u32;
            self.k(&enc, "scale_by", &[Some((&res, 0)), Some((&sc, 0))], &[(2, as_bytes(&cntn))], [(tn * n).div_ceil(256), 1, 1], [256, 1, 1]);
            dump!(format!("l_out-{l}"), res, tn * n);
        }
        self.norm(&enc, &res, (tn - 1) * n * 4, "output_norm.weight", &mixed, 1);
        let head = if c.tied_output { "token_embd.weight" } else { "output.weight" };
        self.mv(&enc, head, &mixed, 0, &out, 0, 1);
        if c.softcap > 0.0 {
            let sa = SoftcapArgs { n: c.vocab as u32, cap: c.softcap };
            self.k(&enc, "softcap", &[Some((&out, 0))], &[(1, as_bytes(&sa))], [c.vocab.div_ceil(256), 1, 1], [256, 1, 1]);
        }
        self.gpu.end(cb, enc);
        self.pos += tn;
        out.f32(0, c.vocab).to_vec()
    }
}
