//! Calibration: run our IVF pipeline on every test-data.json entry and
//! compare against the expected_approved/expected_fraud_score baseline.
//!
//! Goal: 0 mismatches (matches the leader's 0/0).

use std::fs::File;
use std::io::BufReader;
use std::time::Instant;

use memmap2::Mmap;
use rinha_index::{IndexView, DIMS};
use rinha_server::{json, scan, vectorize};
use serde::Deserialize;

#[derive(Deserialize)]
struct TestData {
    entries: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    request: serde_json::Value,
    expected_approved: bool,
    expected_fraud_score: f64,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let index_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "data/index.bin".into());
    let test_path = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "data/test-data.json".into());
    let probes: usize = std::env::var("RINHA_PROBES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(scan::PROBE_COUNT_DEFAULT);
    let diag = args.iter().any(|a| a == "--diag");

    eprintln!("[calibrate] loading {index_path}");
    let mmap = unsafe { Mmap::map(&File::open(&index_path).unwrap()).unwrap() };
    let view = IndexView::from_bytes(&mmap).unwrap();
    eprintln!(
        "[calibrate] index n={} k={} probes={probes}",
        view.header.n_vectors, view.header.n_cells
    );

    eprintln!("[calibrate] loading {test_path}");
    let f = BufReader::new(File::open(&test_path).unwrap());
    let td: TestData = serde_json::from_reader(f).unwrap();
    eprintln!("[calibrate] entries={}", td.entries.len());

    let mut scratch = scan::Scratch::new(view.header.n_cells as usize);
    let mut tp = 0usize;
    let mut tn = 0usize;
    let mut fp_ = 0usize;
    let mut fn_ = 0usize;
    let mut score_off = 0usize;
    let mut scan_times_ns: Vec<u64> = Vec::with_capacity(td.entries.len());
    let mut extract_times_ns: Vec<u64> = Vec::with_capacity(td.entries.len());
    let mut vectorize_times_ns: Vec<u64> = Vec::with_capacity(td.entries.len());
    let mut total_times_ns: Vec<u64> = Vec::with_capacity(td.entries.len());

    let t = Instant::now();
    let n = td.entries.len();

    for (i, e) in td.entries.iter().enumerate() {
        let body = serde_json::to_vec(&e.request).unwrap();
        let t_total = std::time::Instant::now();
        let t0 = std::time::Instant::now();
        let fields = match json::extract(&body) {
            Ok(f) => f,
            Err(err) => {
                eprintln!("[{}] extract error: {:?}", i, err);
                continue;
            }
        };
        extract_times_ns.push(t0.elapsed().as_nanos() as u64);
        let t0 = std::time::Instant::now();
        let v = vectorize::features(&fields);
        let q = vectorize::quantize(&v);
        vectorize_times_ns.push(t0.elapsed().as_nanos() as u64);
        let t0 = std::time::Instant::now();
        let cnt = scan::fraud_count(&view, &q, &mut scratch, probes);
        scan_times_ns.push(t0.elapsed().as_nanos() as u64);
        total_times_ns.push(t_total.elapsed().as_nanos() as u64);
        let my_score = cnt as f64 / 5.0;
        let my_approved = my_score < 0.6;

        match (e.expected_approved, my_approved) {
            (true, true) => tn += 1,
            (false, false) => tp += 1,
            (true, false) => {
                fp_ += 1;
                if diag && fp_ <= 5 {
                    eprintln!(
                        "FP @{i} expected_approved=true, mine_cnt={cnt} expected_score={:.2}",
                        e.expected_fraud_score
                    );
                    diag_record(&view, &q, &fields);
                }
            }
            (false, true) => {
                fn_ += 1;
                if diag && fn_ <= 5 {
                    eprintln!(
                        "FN @{i} expected_approved=false, mine_cnt={cnt} expected_score={:.2}",
                        e.expected_fraud_score
                    );
                    diag_record(&view, &q, &fields);
                }
            }
        }
        if (my_score - e.expected_fraud_score).abs() > 1e-6 {
            score_off += 1;
        }
    }

    let dt = t.elapsed().as_secs_f64();
    println!("entries:            {n}");
    println!("TN (legit approved): {tn}");
    println!("TP (fraud denied):   {tp}");
    println!("FP (legit denied):   {fp_}");
    println!("FN (fraud approved): {fn_}");
    println!("score-mismatch (same approval bucket but score differs): {score_off}");
    println!("accuracy:            {:.4}%", (tp + tn) as f64 * 100.0 / n as f64);
    println!("E (1*FP + 3*FN):     {}", fp_ + 3 * fn_);
    println!("time:                {:.1}s ({:.0} req/s)", dt, n as f64 / dt);

    let report = |name: &str, mut v: Vec<u64>| {
        v.sort_unstable();
        let pct = |p: f64| v[((v.len() as f64 - 1.0) * p) as usize];
        println!(
            "{name:>12} ns: p50={} p90={} p99={} max={}",
            pct(0.50),
            pct(0.90),
            pct(0.99),
            v.last().copied().unwrap_or(0)
        );
    };
    report("extract", extract_times_ns);
    report("vectorize", vectorize_times_ns);
    report("scan", scan_times_ns);
    report("total", total_times_ns);
}

fn diag_record(view: &IndexView, q: &[i16; DIMS], _fields: &json::Fields) {
    let mut bests = [(i64::MAX, 0u32, false); 8];
    let n_cells = view.header.n_cells as usize;
    for c in 0..n_cells {
        let start = view.cell_offsets[c] as usize;
        let end = view.cell_offsets[c + 1] as usize;
        let n_c = end - start;
        if n_c == 0 {
            continue;
        }
        let base = start * DIMS;
        for j in 0..n_c {
            let mut s = 0i64;
            for d in 0..DIMS {
                let x = view.cell_data[base + d * n_c + j] as i64 - q[d] as i64;
                s += x * x;
            }
            let mut k = 7;
            if s < bests[k].0 {
                bests[k] = (s, (start + j) as u32, view.label(start + j));
                while k > 0 && bests[k - 1].0 > bests[k].0 {
                    bests.swap(k - 1, k);
                    k -= 1;
                }
            }
        }
    }
    eprintln!("  brute-force i16 top-8:");
    for (k, b) in bests.iter().enumerate() {
        eprintln!(
            "    rank {k}: idx={} dist={} label={}",
            b.1,
            b.0,
            if b.2 { "fraud" } else { "legit" }
        );
    }
}
