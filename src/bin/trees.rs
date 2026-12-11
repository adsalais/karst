//! A row of trees: every species at a few ages, each on its own, on a flat
//! lawn. PageDown / PageUp (or Enter / Backspace) go from one to the next;
//! M / L turn the seasons, H / J the hours (see lib.rs for the rest).
//! `--plot N` starts at tree N.
fn main() {
    voxel_terrain::run(voxel_terrain::Scene::Trees);
}
