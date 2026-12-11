//! The viewer: every material and every tree on its own on a flat lawn, in
//! the same light and with the same renderer as the world. A list down the
//! left of the window chooses the sample; the mouse wheel brings it nearer
//! or takes it further off, and with the right button held the mouse turns
//! the camera round it. The DATE slider (or M / L, or PLAY THE YEAR in the
//! list) turns the seasons. `--plot N` starts at sample N. See lib.rs.
fn main() {
    voxel_terrain::run(voxel_terrain::Scene::Viewer);
}
