//! Linux-only monoio runtime entry point.

use std::path::PathBuf;

use memmap2::{Mmap, MmapOptions};
use monoio::buf::IoBufMut;
use monoio::io::{AsyncReadRent, AsyncWriteRentExt};
use monoio::net::{TcpListener, TcpStream};
use rinha_index::IndexView;
use socket2::{Domain, Protocol, Socket, Type};

/// Zero-allocation wrapper that lets monoio's `write_all` consume a
/// `&'static [u8]`. `IoBuf` is unsafe: we promise the pointer + length stay
/// valid for the lifetime of the I/O operation, which is trivially true for
/// static slices.
struct StaticBytes(&'static [u8]);

unsafe impl monoio::buf::IoBuf for StaticBytes {
    #[inline]
    fn read_ptr(&self) -> *const u8 {
        self.0.as_ptr()
    }
    #[inline]
    fn bytes_init(&self) -> usize {
        self.0.len()
    }
}

use rinha_server::http;
use rinha_server::json;
use rinha_server::responses::{BAD_REQUEST, NOT_FOUND, READY_OK, RESPONSE_BY_COUNT};
use rinha_server::scan;
use rinha_server::vectorize;

static PROBE_COUNT: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
    std::env::var("RINHA_PROBES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(scan::PROBE_COUNT_DEFAULT)
});

const READ_BUF_BYTES: usize = 4096;

pub fn run() {
    let bind_addr: std::net::SocketAddr = std::env::var("RINHA_BIND")
        .unwrap_or_else(|_| "0.0.0.0:8080".to_string())
        .parse()
        .expect("parse RINHA_BIND");
    let index_path: PathBuf = std::env::var_os("RINHA_INDEX")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/srv/index.bin"));
    let n_workers: usize = std::env::var("RINHA_WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);

    eprintln!(
        "[server] bind={} index={} workers={}",
        bind_addr,
        index_path.display(),
        n_workers
    );

    let file = std::fs::File::open(&index_path)
        .unwrap_or_else(|e| panic!("open index {}: {e}", index_path.display()));
    let mmap: Mmap = unsafe {
        MmapOptions::new()
            .populate()
            .map(&file)
            .expect("mmap index")
    };
    let _ = mmap.advise(memmap2::Advice::WillNeed);
    {
        let bytes = mmap.as_ref();
        let mut acc: u64 = 0;
        let mut off = 0usize;
        while off < bytes.len() {
            acc = acc.wrapping_add(bytes[off] as u64);
            off += 4096;
        }
        std::hint::black_box(acc);
    }

    let mmap_static: &'static Mmap = Box::leak(Box::new(mmap));
    let view: IndexView<'static> =
        IndexView::from_bytes(mmap_static.as_ref()).expect("parse index");
    let view_static: &'static IndexView<'static> = Box::leak(Box::new(view));

    eprintln!(
        "[server] n_vectors={} n_cells={} dims={}",
        view_static.header.n_vectors, view_static.header.n_cells, view_static.header.dims
    );

    let mut handles = Vec::with_capacity(n_workers);
    for worker_id in 0..n_workers {
        let h = std::thread::Builder::new()
            .name(format!("monoio-{worker_id}"))
            .spawn(move || run_worker(worker_id, bind_addr, view_static))
            .expect("spawn worker");
        handles.push(h);
    }
    for h in handles {
        let _ = h.join();
    }
}

fn run_worker(id: usize, addr: std::net::SocketAddr, view: &'static IndexView<'static>) {
    let std_listener = make_reuseport_listener(addr);
    let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
        .enable_timer()
        .build()
        .expect("build monoio runtime");

    rt.block_on(async move {
        let listener = TcpListener::from_std(std_listener).expect("from_std listener");
        eprintln!("[server][{id}] listening on {addr}");
        loop {
            match listener.accept().await {
                Ok((stream, _)) => {
                    let _ = stream.set_nodelay(true);
                    monoio::spawn(handle_conn(stream, view));
                }
                Err(e) => {
                    eprintln!("[server][{id}] accept error: {e}");
                }
            }
        }
    });
}

fn make_reuseport_listener(addr: std::net::SocketAddr) -> std::net::TcpListener {
    let socket = Socket::new(Domain::for_address(addr), Type::STREAM, Some(Protocol::TCP))
        .expect("socket create");
    socket.set_reuse_address(true).expect("set REUSEADDR");
    socket.set_reuse_port(true).expect("set REUSEPORT");
    socket.set_nonblocking(true).expect("set nonblocking");
    socket.bind(&addr.into()).expect("bind");
    socket.listen(1024).expect("listen");
    socket.into()
}

async fn handle_conn(mut stream: TcpStream, view: &'static IndexView<'static>) {
    let n_cells = view.header.n_cells as usize;
    let mut scratch = scan::Scratch::new(n_cells);

    let mut buf: Vec<u8> = vec![0u8; READ_BUF_BYTES];
    let mut filled: usize = 0;

    'conn: loop {
        // Read into buf[filled..]
        let to_read = buf.len() - filled;
        if to_read == 0 {
            break 'conn; // request too large for our buffer
        }
        let slice = buf.slice_mut(filled..);
        let (res, slice) = stream.read(slice).await;
        buf = slice.into_inner();
        let n = match res {
            Ok(0) => break 'conn,
            Ok(n) => n,
            Err(_) => break 'conn,
        };
        filled += n;

        // Try to parse and dispatch as many complete requests as we have.
        let mut consumed = 0usize;
        loop {
            let req_buf = &buf[consumed..filled];
            let head = match http::parse(req_buf) {
                Ok(h) => h,
                Err(http::ParseStatus::Incomplete) => break,
                Err(_) => {
                    let _ = stream.write_all(BAD_REQUEST.to_vec()).await;
                    break 'conn;
                }
            };

            let needed = head.head_len + head.content_length;
            if req_buf.len() < needed {
                break; // wait for more bytes
            }

            let response: &'static [u8] =
                dispatch(&head, req_buf, view, &mut scratch);
            let (res, _) = stream.write_all(StaticBytes(response)).await;
            if res.is_err() {
                break 'conn;
            }

            consumed += needed;
            if !head.keep_alive {
                break 'conn;
            }
        }

        if consumed > 0 {
            buf.copy_within(consumed..filled, 0);
            filled -= consumed;
        }
    }
}

#[inline]
fn dispatch(
    head: &http::ReqHead<'_>,
    req_buf: &[u8],
    view: &'static IndexView<'static>,
    scratch: &mut scan::Scratch,
) -> &'static [u8] {
    use http::Method::*;
    match (head.method, head.path) {
        (Get, p) if p == b"/ready" => READY_OK,
        (Post, p) if p == b"/fraud-score" => {
            let body = &req_buf[head.head_len..head.head_len + head.content_length];
            match json::extract(body) {
                Ok(f) => {
                    let v = vectorize::features(&f);
                    let q = vectorize::quantize(&v);
                    let cnt = scan::fraud_count(view, &q, scratch, *PROBE_COUNT);
                    RESPONSE_BY_COUNT[cnt as usize]
                }
                Err(_) => BAD_REQUEST,
            }
        }
        _ => NOT_FOUND,
    }
}
