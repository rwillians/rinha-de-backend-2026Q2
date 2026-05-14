//! IVF scan: centroid pass → top-N probe cells → per-cell exact scan →
//! top-5 nearest → fraud count.
//!
//! Three implementations of the inner kernels:
//!   - aarch64 NEON (dev on Apple Silicon)
//!   - x86_64 AVX2 (eval host, Haswell)
//!   - scalar fallback
//!
//! Per-dim squared diff is computed as i32 (|diff| ≤ 20_000, sq ≤ 4·10^8
//! fits i32), then accumulated into i64 to avoid sum-of-14-dims overflow.

use rinha_index::{IndexView, DIMS};

pub const PROBE_COUNT_DEFAULT: usize = 48;

pub struct Scratch {
    pub cell_dists: Vec<i64>,
    pub cell_idx: Vec<u16>,
}

impl Scratch {
    pub fn new(n_cells: usize) -> Self {
        let mut idx: Vec<u16> = Vec::with_capacity(n_cells);
        for c in 0..n_cells {
            idx.push(c as u16);
        }
        Self {
            cell_dists: vec![0; n_cells],
            cell_idx: idx,
        }
    }
}

pub struct TopK5 {
    pub dists: [i64; 5],
    pub idxs: [u32; 5],
}

impl TopK5 {
    #[inline]
    pub fn new() -> Self {
        Self {
            dists: [i64::MAX; 5],
            idxs: [u32::MAX; 5],
        }
    }

    #[inline(always)]
    pub fn try_insert(&mut self, dist: i64, idx: u32) {
        if dist >= self.dists[4] {
            return;
        }
        let mut pos = 4;
        while pos > 0 && self.dists[pos - 1] > dist {
            self.dists[pos] = self.dists[pos - 1];
            self.idxs[pos] = self.idxs[pos - 1];
            pos -= 1;
        }
        self.dists[pos] = dist;
        self.idxs[pos] = idx;
    }
}

#[inline]
pub fn fraud_count(
    view: &IndexView,
    q: &[i16; DIMS],
    scratch: &mut Scratch,
    probes: usize,
) -> u8 {
    let n_cells = view.header.n_cells as usize;
    centroid_scan(view, q, &mut scratch.cell_dists, n_cells);

    for c in 0..n_cells {
        scratch.cell_idx[c] = c as u16;
    }

    let probes = probes.min(n_cells);
    let dists_view = &scratch.cell_dists[..n_cells];
    let idx_view = &mut scratch.cell_idx[..n_cells];
    if probes < n_cells {
        idx_view.select_nth_unstable_by_key(probes - 1, |&i| dists_view[i as usize]);
    }
    // Sort the chosen probes ascending by centroid distance so the closest
    // cells are scanned first — top-5 fills early, raising the rejection
    // threshold for the remaining cells.
    idx_view[..probes].sort_unstable_by_key(|&i| dists_view[i as usize]);

    let mut top = TopK5::new();
    for &cell in &idx_view[..probes] {
        scan_cell(view, q, cell as usize, &mut top);
    }

    let mut count = 0u8;
    for k in 0..5 {
        let i = top.idxs[k];
        if i != u32::MAX && view.label(i as usize) {
            count += 1;
        }
    }
    count
}

// --------------------------- NEON (aarch64) ---------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use core::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn centroid_scan_neon(
        view: &IndexView,
        q: &[i16; DIMS],
        dists: &mut [i64],
        n_cells: usize,
    ) {
        let mut row_ptrs: [*const i16; DIMS] = [core::ptr::null(); DIMS];
        let mut qd_v: [int16x8_t; DIMS] = [vdupq_n_s16(0); DIMS];
        for d in 0..DIMS {
            row_ptrs[d] = view.centroids_dim(d).as_ptr();
            qd_v[d] = vdupq_n_s16(q[d]);
        }

        const GROUPS: [(usize, usize); 3] = [(0, 5), (5, 10), (10, DIMS)];

        let mut c = 0;
        while c + 8 <= n_cells {
            let mut acc_a = vdupq_n_s64(0);
            let mut acc_b = vdupq_n_s64(0);
            let mut acc_c64 = vdupq_n_s64(0);
            let mut acc_d = vdupq_n_s64(0);

            for (start_d, end_d) in GROUPS {
                let mut lo_i32 = vdupq_n_s32(0);
                let mut hi_i32 = vdupq_n_s32(0);
                for d in start_d..end_d {
                    let v = vld1q_s16(row_ptrs[d].add(c));
                    let diff = vsubq_s16(v, qd_v[d]);
                    lo_i32 = vmlal_s16(lo_i32, vget_low_s16(diff), vget_low_s16(diff));
                    hi_i32 = vmlal_high_s16(hi_i32, diff, diff);
                }
                acc_a = vaddq_s64(acc_a, vmovl_s32(vget_low_s32(lo_i32)));
                acc_b = vaddq_s64(acc_b, vmovl_high_s32(lo_i32));
                acc_c64 = vaddq_s64(acc_c64, vmovl_s32(vget_low_s32(hi_i32)));
                acc_d = vaddq_s64(acc_d, vmovl_high_s32(hi_i32));
            }

            let dp = dists.as_mut_ptr().add(c);
            vst1q_s64(dp, acc_a);
            vst1q_s64(dp.add(2), acc_b);
            vst1q_s64(dp.add(4), acc_c64);
            vst1q_s64(dp.add(6), acc_d);
            c += 8;
        }
        while c < n_cells {
            let mut s = 0i64;
            for d in 0..DIMS {
                let diff = *row_ptrs[d].add(c) as i32 - q[d] as i32;
                s += (diff * diff) as i64;
            }
            dists[c] = s;
            c += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn scan_cell_neon(
        view: &IndexView,
        q: &[i16; DIMS],
        cell: usize,
        top: &mut TopK5,
    ) {
        let start = view.cell_offsets[cell] as usize;
        let end = view.cell_offsets[cell + 1] as usize;
        let n_c = end - start;
        if n_c == 0 {
            return;
        }
        let cell_base = start * DIMS;
        let data = view.cell_data.as_ptr();

        // Pre-broadcast each query lane.
        let mut qd_v: [int16x8_t; DIMS] = [vdupq_n_s16(0); DIMS];
        for d in 0..DIMS {
            qd_v[d] = vdupq_n_s16(q[d]);
        }

        const LANES: usize = 8;
        let n_chunks = n_c / LANES;
        let tail_start = n_chunks * LANES;

        // Per-j_block accumulators. Strategy: group dims so each group's
        // partial i32 sum can't overflow (max 5 dims @ 4·10^8 each = 2·10^9
        // < 2^31), then widen+add into i64 across groups.
        for j_block in 0..n_chunks {
            // Final i64 accumulators (8 lanes split across 4 i64x2 regs).
            let mut acc_a = vdupq_n_s64(0);
            let mut acc_b = vdupq_n_s64(0);
            let mut acc_c = vdupq_n_s64(0);
            let mut acc_d = vdupq_n_s64(0);

            // Group 0: dims 0..5 (5 dims).
            let mut lo_i32 = vdupq_n_s32(0);
            let mut hi_i32 = vdupq_n_s32(0);
            for d in 0..5 {
                let p = data.add(cell_base + d * n_c + j_block * LANES);
                let v = vld1q_s16(p);
                let diff = vsubq_s16(v, qd_v[d]);
                lo_i32 = vmlal_s16(lo_i32, vget_low_s16(diff), vget_low_s16(diff));
                hi_i32 = vmlal_high_s16(hi_i32, diff, diff);
            }
            acc_a = vaddq_s64(acc_a, vmovl_s32(vget_low_s32(lo_i32)));
            acc_b = vaddq_s64(acc_b, vmovl_high_s32(lo_i32));
            acc_c = vaddq_s64(acc_c, vmovl_s32(vget_low_s32(hi_i32)));
            acc_d = vaddq_s64(acc_d, vmovl_high_s32(hi_i32));

            // Group 1: dims 5..10 (5 dims).
            lo_i32 = vdupq_n_s32(0);
            hi_i32 = vdupq_n_s32(0);
            for d in 5..10 {
                let p = data.add(cell_base + d * n_c + j_block * LANES);
                let v = vld1q_s16(p);
                let diff = vsubq_s16(v, qd_v[d]);
                lo_i32 = vmlal_s16(lo_i32, vget_low_s16(diff), vget_low_s16(diff));
                hi_i32 = vmlal_high_s16(hi_i32, diff, diff);
            }
            acc_a = vaddq_s64(acc_a, vmovl_s32(vget_low_s32(lo_i32)));
            acc_b = vaddq_s64(acc_b, vmovl_high_s32(lo_i32));
            acc_c = vaddq_s64(acc_c, vmovl_s32(vget_low_s32(hi_i32)));
            acc_d = vaddq_s64(acc_d, vmovl_high_s32(hi_i32));

            // Group 2: dims 10..14 (4 dims).
            lo_i32 = vdupq_n_s32(0);
            hi_i32 = vdupq_n_s32(0);
            for d in 10..DIMS {
                let p = data.add(cell_base + d * n_c + j_block * LANES);
                let v = vld1q_s16(p);
                let diff = vsubq_s16(v, qd_v[d]);
                lo_i32 = vmlal_s16(lo_i32, vget_low_s16(diff), vget_low_s16(diff));
                hi_i32 = vmlal_high_s16(hi_i32, diff, diff);
            }
            acc_a = vaddq_s64(acc_a, vmovl_s32(vget_low_s32(lo_i32)));
            acc_b = vaddq_s64(acc_b, vmovl_high_s32(lo_i32));
            acc_c = vaddq_s64(acc_c, vmovl_s32(vget_low_s32(hi_i32)));
            acc_d = vaddq_s64(acc_d, vmovl_high_s32(hi_i32));

            let mut lanes = [0i64; 8];
            vst1q_s64(lanes.as_mut_ptr(), acc_a);
            vst1q_s64(lanes.as_mut_ptr().add(2), acc_b);
            vst1q_s64(lanes.as_mut_ptr().add(4), acc_c);
            vst1q_s64(lanes.as_mut_ptr().add(6), acc_d);
            let base_idx = start + j_block * LANES;
            for k in 0..LANES {
                top.try_insert(lanes[k], (base_idx + k) as u32);
            }
        }

        for j in tail_start..n_c {
            let mut s = 0i64;
            for d in 0..DIMS {
                let diff = *data.add(cell_base + d * n_c + j) as i32 - q[d] as i32;
                s += (diff * diff) as i64;
            }
            top.try_insert(s, (start + j) as u32);
        }
    }
}

// --------------------------- AVX2 (x86_64) ----------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn centroid_scan_avx2(
        view: &IndexView,
        q: &[i16; DIMS],
        dists: &mut [i64],
        n_cells: usize,
    ) {
        let mut row_ptrs: [*const i16; DIMS] = [core::ptr::null(); DIMS];
        let mut qd_v: [__m256i; DIMS] = [_mm256_setzero_si256(); DIMS];
        for d in 0..DIMS {
            row_ptrs[d] = view.centroids_dim(d).as_ptr();
            qd_v[d] = _mm256_set1_epi16(q[d]);
        }

        let mut c = 0;
        while c + 16 <= n_cells {
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            for d in 0..DIMS {
                let v = _mm256_loadu_si256(row_ptrs[d].add(c) as *const __m256i);
                let diff = _mm256_sub_epi16(v, qd_v[d]);
                let lo_i32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(diff));
                let hi_i32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(diff));
                let sq_lo = _mm256_mullo_epi32(lo_i32, lo_i32);
                let sq_hi = _mm256_mullo_epi32(hi_i32, hi_i32);
                a0 = _mm256_add_epi64(
                    a0,
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sq_lo)),
                );
                a1 = _mm256_add_epi64(
                    a1,
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(sq_lo)),
                );
                a2 = _mm256_add_epi64(
                    a2,
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sq_hi)),
                );
                a3 = _mm256_add_epi64(
                    a3,
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(sq_hi)),
                );
            }
            let dp = dists.as_mut_ptr().add(c);
            _mm256_storeu_si256(dp as *mut __m256i, a0);
            _mm256_storeu_si256(dp.add(4) as *mut __m256i, a1);
            _mm256_storeu_si256(dp.add(8) as *mut __m256i, a2);
            _mm256_storeu_si256(dp.add(12) as *mut __m256i, a3);
            c += 16;
        }
        while c < n_cells {
            let mut s = 0i64;
            for d in 0..DIMS {
                let diff = *row_ptrs[d].add(c) as i32 - q[d] as i32;
                s += (diff * diff) as i64;
            }
            dists[c] = s;
            c += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn scan_cell_avx2(
        view: &IndexView,
        q: &[i16; DIMS],
        cell: usize,
        top: &mut TopK5,
    ) {
        let start = view.cell_offsets[cell] as usize;
        let end = view.cell_offsets[cell + 1] as usize;
        let n_c = end - start;
        if n_c == 0 {
            return;
        }
        let cell_base = start * DIMS;
        let data = view.cell_data.as_ptr();

        const LANES: usize = 16;
        let n_chunks = n_c / LANES;
        let tail_start = n_chunks * LANES;

        for j_block in 0..n_chunks {
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            for d in 0..DIMS {
                let qd_v = _mm256_set1_epi16(q[d]);
                let p = data.add(cell_base + d * n_c + j_block * LANES);
                let v = _mm256_loadu_si256(p as *const __m256i);
                let diff = _mm256_sub_epi16(v, qd_v);
                let diff_lo16 = _mm256_castsi256_si128(diff);
                let diff_hi16 = _mm256_extracti128_si256::<1>(diff);
                let lo_i32 = _mm256_cvtepi16_epi32(diff_lo16);
                let hi_i32 = _mm256_cvtepi16_epi32(diff_hi16);
                let sq_lo = _mm256_mullo_epi32(lo_i32, lo_i32);
                let sq_hi = _mm256_mullo_epi32(hi_i32, hi_i32);
                acc0 = _mm256_add_epi64(
                    acc0,
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sq_lo)),
                );
                acc1 = _mm256_add_epi64(
                    acc1,
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(sq_lo)),
                );
                acc2 = _mm256_add_epi64(
                    acc2,
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sq_hi)),
                );
                acc3 = _mm256_add_epi64(
                    acc3,
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(sq_hi)),
                );
            }

            let mut lanes = [0i64; LANES];
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc0);
            _mm256_storeu_si256(lanes.as_mut_ptr().add(4) as *mut __m256i, acc1);
            _mm256_storeu_si256(lanes.as_mut_ptr().add(8) as *mut __m256i, acc2);
            _mm256_storeu_si256(lanes.as_mut_ptr().add(12) as *mut __m256i, acc3);
            let base_idx = start + j_block * LANES;
            for k in 0..LANES {
                top.try_insert(lanes[k], (base_idx + k) as u32);
            }
        }

        for j in tail_start..n_c {
            let mut s = 0i64;
            for d in 0..DIMS {
                let diff = *data.add(cell_base + d * n_c + j) as i32 - q[d] as i32;
                s += (diff * diff) as i64;
            }
            top.try_insert(s, (start + j) as u32);
        }
    }
}

// ----------------------------- dispatcher -----------------------------

#[inline]
fn centroid_scan(view: &IndexView, q: &[i16; DIMS], dists: &mut [i64], n_cells: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::centroid_scan_neon(view, q, dists, n_cells);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        avx2::centroid_scan_avx2(view, q, dists, n_cells);
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    centroid_scan_scalar(view, q, dists, n_cells);
}

#[inline]
fn scan_cell(view: &IndexView, q: &[i16; DIMS], cell: usize, top: &mut TopK5) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::scan_cell_neon(view, q, cell, top);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        avx2::scan_cell_avx2(view, q, cell, top);
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    scan_cell_scalar(view, q, cell, top);
}

#[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
#[allow(dead_code)]
fn centroid_scan_scalar(
    view: &IndexView,
    q: &[i16; DIMS],
    dists: &mut [i64],
    n_cells: usize,
) {
    for c in 0..n_cells {
        dists[c] = 0;
    }
    for d in 0..DIMS {
        let qd = q[d] as i32;
        let row = view.centroids_dim(d);
        for c in 0..n_cells {
            let diff = row[c] as i32 - qd;
            dists[c] += (diff * diff) as i64;
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
#[allow(dead_code)]
fn scan_cell_scalar(view: &IndexView, q: &[i16; DIMS], cell: usize, top: &mut TopK5) {
    let start = view.cell_offsets[cell] as usize;
    let end = view.cell_offsets[cell + 1] as usize;
    let n_c = end - start;
    if n_c == 0 {
        return;
    }
    let cell_base = start * DIMS;
    for j in 0..n_c {
        let mut s = 0i64;
        for d in 0..DIMS {
            let diff = view.cell_data[cell_base + d * n_c + j] as i32 - q[d] as i32;
            s += (diff * diff) as i64;
        }
        top.try_insert(s, (start + j) as u32);
    }
}
