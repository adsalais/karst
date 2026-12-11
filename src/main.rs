//! The world itself. (The program lives in lib.rs: see there for the keys
//! and the command line. `textures` and `trees` are its two showcases.)
fn main() {
    voxel_terrain::run(voxel_terrain::Scene::World);
}
