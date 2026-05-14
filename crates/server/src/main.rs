#[cfg(target_os = "linux")]
mod runtime;

#[cfg(target_os = "linux")]
fn main() {
    runtime::run();
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("rinha-server: linux-only (requires io_uring); use Docker to build/run");
    std::process::exit(2);
}
