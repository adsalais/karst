//! A gallery of the materials: one sample of each on a flat lawn, in the
//! same light and with the same renderer as the world, in a small window.
//! PageDown / PageUp (or Enter / Backspace) go from one sample to the next;
//! all the usual keys work (see lib.rs). `--plot N` starts at sample N.
fn main() {
    voxel_terrain::run(voxel_terrain::Scene::Materials);
}
