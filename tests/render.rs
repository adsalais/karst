//! Picture tests: render fixed views and compare them with stored pictures.
//!
//! They need a GPU (or a software one) and take a while, so they only run
//! when asked for:
//!
//!     cargo test --release -- --ignored
//!
//! After a change that is *meant* to alter the picture, look at the new
//! images in `target/render-test/`, and if they are right, store them:
//!
//!     UPDATE_REF=1 cargo test --release -- --ignored

use std::path::{Path, PathBuf};
use std::process::Command;

/// Different GPUs round a little differently; a real regression moves far more than this.
const TOLERANCE: f64 = 1.5;

fn read(path: &Path) -> (u32, u32, Vec<u8>) {
    let mut reader = png::Decoder::new(std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (info.width, info.height, buf)
}

fn check(name: &str, args: &[&str]) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out_dir = root.join("target/render-test");
    std::fs::create_dir_all(&out_dir).unwrap();
    let out = out_dir.join(format!("{name}.png"));
    let status = Command::new(env!("CARGO_BIN_EXE_voxel_terrain"))
        .args(["--screenshot", out.to_str().unwrap(), "--width", "480", "--height", "270", "--spp", "4", "--base", "1", "--ring", "16", "--rings", "4"])
        .args(args)
        .status()
        .expect("run the renderer");
    assert!(status.success(), "the renderer failed");
    let reference = root.join(format!("tests/ref/{name}.png"));
    if std::env::var_os("UPDATE_REF").is_some() {
        std::fs::copy(&out, &reference).unwrap();
        return;
    }
    let (a, b) = (read(&out), read(&reference));
    assert_eq!((a.0, a.1), (b.0, b.1), "image size changed");
    let diff = a.2.iter().zip(&b.2).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.2.len() as f64;
    assert!(diff <= TOLERANCE, "{name}: differs from the stored picture by {diff:.2} per channel (limit {TOLERANCE}); see {}", out.display());
}

#[test]
#[ignore = "needs a GPU and about a minute"]
fn day_view() {
    check("day", &["--tod", "10"]);
}

#[test]
#[ignore = "needs a GPU and about a minute"]
fn trees_at_dusk() {
    check("dusk_trees", &["--tod", "19", "--cam", " -100,3.5,455,-0.2,-0.25"]);
}
