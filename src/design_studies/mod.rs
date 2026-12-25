//! Long design sweeps and performance measurements, not regression tests. They print results
//! instead of guarding behaviour, so they are only built with the `design-studies` feature:
//! `cargo test --release --features design-studies -- --ignored --nocapture <name>`
mod arm50_no_c2;
mod gpu_containers;
mod gpu_perf;
mod shoulder;
