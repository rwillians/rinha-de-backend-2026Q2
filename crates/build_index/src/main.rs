//! Build the IVF index from `data/references.json.gz`.
//!
//! Output layout is defined in `rinha-index::lib`.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::time::Instant;

use anyhow::{Context, Result};
use bytemuck::cast_slice;
use flate2::read::GzDecoder;
use rand::prelude::*;
use rayon::prelude::*;
use serde::Deserialize;

use rinha_index::{Header, DEFAULT_N_CELLS, DIMS};

const SCALE: f32 = 10_000.0;
const KMEANS_ITERS: usize = 12;
const KMEANS_PP_SAMPLE: usize = 50_000;

#[derive(Deserialize)]
struct RefRecord {
    vector: [f32; DIMS],
    label: String,
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let in_path = args.next().unwrap_or_else(|| "data/references.json.gz".into());
    let out_path = args.next().unwrap_or_else(|| "data/index.bin".into());

    eprintln!("[build] decompressing + parsing {in_path}");
    let t = Instant::now();
    let records = read_records(&in_path)?;
    eprintln!(
        "[build] {} records in {:.1}s",
        records.len(),
        t.elapsed().as_secs_f64()
    );

    eprintln!("[build] quantizing");
    let t = Instant::now();
    let (qvecs, labels) = quantize(&records);
    eprintln!("[build] quantized in {:.1}s", t.elapsed().as_secs_f64());
    drop(records);

    let n = qvecs.len();
    let k = DEFAULT_N_CELLS;

    eprintln!("[build] k-means++ init (sample={KMEANS_PP_SAMPLE}, k={k})");
    let t = Instant::now();
    let mut centroids = kmeans_pp_init(&qvecs, k);
    eprintln!("[build] init in {:.1}s", t.elapsed().as_secs_f64());

    let mut assignments = vec![0u32; n];
    for iter in 0..KMEANS_ITERS {
        let t = Instant::now();
        qvecs
            .par_iter()
            .zip(assignments.par_iter_mut())
            .for_each(|(v, a)| {
                *a = nearest_centroid_i16(v, &centroids) as u32;
            });

        let new_centroids = update_centroids(&qvecs, &assignments, k);
        let shifted = total_shift(&centroids, &new_centroids);
        centroids = new_centroids;
        eprintln!(
            "[build] iter {iter}: shift={:.3} t={:.1}s",
            shifted.sqrt(),
            t.elapsed().as_secs_f64()
        );
    }

    eprintln!("[build] sorting vectors by cell");
    let t = Instant::now();
    let mut counts = vec![0u32; k];
    for &a in &assignments {
        counts[a as usize] += 1;
    }
    let mut offsets = vec![0u32; k + 1];
    for c in 0..k {
        offsets[c + 1] = offsets[c] + counts[c];
    }
    let mut sorted_vecs: Vec<[i16; DIMS]> = vec![[0; DIMS]; n];
    let mut sorted_labels: Vec<bool> = vec![false; n];
    let mut cursors = offsets.clone();
    for i in 0..n {
        let c = assignments[i] as usize;
        let pos = cursors[c] as usize;
        sorted_vecs[pos] = qvecs[i];
        sorted_labels[pos] = labels[i];
        cursors[c] += 1;
    }
    eprintln!("[build] sorted in {:.1}s", t.elapsed().as_secs_f64());

    eprintln!("[build] writing {out_path}");
    write_index(
        &out_path,
        n,
        k,
        &centroids,
        &offsets,
        &sorted_vecs,
        &sorted_labels,
    )?;
    eprintln!("[build] done");
    Ok(())
}

fn read_records(path: &str) -> Result<Vec<RefRecord>> {
    let file = File::open(path).with_context(|| format!("open {path}"))?;
    let gz = GzDecoder::new(BufReader::with_capacity(1 << 20, file));
    let buf = BufReader::with_capacity(8 << 20, gz);
    let records: Vec<RefRecord> = serde_json::from_reader(buf)?;
    Ok(records)
}

fn quantize(records: &[RefRecord]) -> (Vec<[i16; DIMS]>, Vec<bool>) {
    let n = records.len();
    let mut qvecs: Vec<[i16; DIMS]> = vec![[0; DIMS]; n];
    let mut labels: Vec<bool> = vec![false; n];
    qvecs
        .par_iter_mut()
        .zip(labels.par_iter_mut())
        .zip(records.par_iter())
        .for_each(|((q, l), r)| {
            for d in 0..DIMS {
                let v = (r.vector[d] * SCALE).round();
                q[d] = v.clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            }
            *l = r.label == "fraud";
        });
    (qvecs, labels)
}

#[inline]
fn nearest_centroid_i16(v: &[i16; DIMS], centroids: &[[f32; DIMS]]) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, c) in centroids.iter().enumerate() {
        let mut s = 0.0f32;
        for d in 0..DIMS {
            let x = v[d] as f32 - c[d];
            s += x * x;
        }
        if s < best_d {
            best_d = s;
            best = i;
        }
    }
    best
}

fn update_centroids(
    qvecs: &[[i16; DIMS]],
    assignments: &[u32],
    k: usize,
) -> Vec<[f32; DIMS]> {
    let nthreads = rayon::current_num_threads().max(1);
    let chunk_size = (qvecs.len() + nthreads - 1) / nthreads;

    let partials: Vec<(Vec<[f64; DIMS]>, Vec<u32>)> = qvecs
        .par_chunks(chunk_size)
        .zip(assignments.par_chunks(chunk_size))
        .map(|(vchunk, achunk)| {
            let mut sums = vec![[0.0f64; DIMS]; k];
            let mut cnts = vec![0u32; k];
            for (v, &a) in vchunk.iter().zip(achunk.iter()) {
                let a = a as usize;
                for d in 0..DIMS {
                    sums[a][d] += v[d] as f64;
                }
                cnts[a] += 1;
            }
            (sums, cnts)
        })
        .collect();

    let mut sums = vec![[0.0f64; DIMS]; k];
    let mut cnts = vec![0u32; k];
    for (s, c) in partials {
        for ci in 0..k {
            cnts[ci] += c[ci];
            for d in 0..DIMS {
                sums[ci][d] += s[ci][d];
            }
        }
    }

    let mut centroids = vec![[0.0f32; DIMS]; k];
    for ci in 0..k {
        let n = cnts[ci].max(1) as f64;
        for d in 0..DIMS {
            centroids[ci][d] = (sums[ci][d] / n) as f32;
        }
    }
    centroids
}

fn total_shift(a: &[[f32; DIMS]], b: &[[f32; DIMS]]) -> f32 {
    a.par_iter()
        .zip(b.par_iter())
        .map(|(x, y)| {
            let mut s = 0.0;
            for d in 0..DIMS {
                let z = x[d] - y[d];
                s += z * z;
            }
            s
        })
        .sum()
}

fn kmeans_pp_init(qvecs: &[[i16; DIMS]], k: usize) -> Vec<[f32; DIMS]> {
    let mut rng = StdRng::seed_from_u64(0xC0FFEE);
    let n = qvecs.len();
    let sample_size = KMEANS_PP_SAMPLE.min(n);
    let sample_idx: Vec<usize> = (0..n).choose_multiple(&mut rng, sample_size);
    let sample: Vec<[f32; DIMS]> = sample_idx
        .iter()
        .map(|&i| {
            let mut out = [0.0f32; DIMS];
            for d in 0..DIMS {
                out[d] = qvecs[i][d] as f32;
            }
            out
        })
        .collect();

    let mut centers: Vec<[f32; DIMS]> = Vec::with_capacity(k);
    centers.push(sample[rng.gen_range(0..sample.len())]);

    let mut dist2: Vec<f32> = sample
        .iter()
        .map(|v| sq_dist(v, &centers[0]))
        .collect();

    while centers.len() < k {
        let total: f64 = dist2.iter().map(|&x| x as f64).sum();
        if total <= 0.0 {
            centers.push(sample[rng.gen_range(0..sample.len())]);
            continue;
        }
        let mut t = rng.gen::<f64>() * total;
        let mut chosen = sample.len() - 1;
        for (i, &d) in dist2.iter().enumerate() {
            t -= d as f64;
            if t <= 0.0 {
                chosen = i;
                break;
            }
        }
        let new_c = sample[chosen];
        centers.push(new_c);
        dist2.par_iter_mut().enumerate().for_each(|(i, d)| {
            let nd = sq_dist(&sample[i], &new_c);
            if nd < *d {
                *d = nd;
            }
        });
    }
    centers
}

#[inline]
fn sq_dist(a: &[f32; DIMS], b: &[f32; DIMS]) -> f32 {
    let mut s = 0.0f32;
    for d in 0..DIMS {
        let x = a[d] - b[d];
        s += x * x;
    }
    s
}

fn write_index(
    path: &str,
    n: usize,
    k: usize,
    centroids_f: &[[f32; DIMS]],
    offsets: &[u32],
    vecs: &[[i16; DIMS]],
    labels: &[bool],
) -> Result<()> {
    let _ = n;
    let scale = [SCALE; DIMS];
    let n_records = (offsets[k]) as u32;
    let header = Header::new(n_records, k as u32, scale);

    let mut f = BufWriter::with_capacity(8 << 20, File::create(path)?);

    f.write_all(bytemuck::bytes_of(&header))?;

    // Column-major: [DIMS][n_cells]. centroids[d * n_cells + c].
    let mut centroids_i16: Vec<i16> = vec![0; k * DIMS];
    for c in 0..k {
        for d in 0..DIMS {
            let v = centroids_f[c][d].round();
            centroids_i16[d * k + c] =
                v.clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        }
    }
    f.write_all(cast_slice(&centroids_i16))?;

    f.write_all(cast_slice(offsets))?;

    let mut cell_buf: Vec<i16> = Vec::with_capacity(1 << 16);
    for c in 0..k {
        let start = offsets[c] as usize;
        let end = offsets[c + 1] as usize;
        let n_c = end - start;
        cell_buf.clear();
        cell_buf.resize(n_c * DIMS, 0);
        for j in 0..n_c {
            for d in 0..DIMS {
                cell_buf[d * n_c + j] = vecs[start + j][d];
            }
        }
        f.write_all(cast_slice(&cell_buf))?;
    }

    let nbytes = (n_records as usize + 7) / 8;
    let mut bits = vec![0u8; nbytes];
    let labels = &labels[..n_records as usize];
    for (i, &l) in labels.iter().enumerate() {
        if l {
            bits[i >> 3] |= 1 << (i & 7);
        }
    }
    f.write_all(&bits)?;

    f.flush()?;
    Ok(())
}
