//! The world itself. (The program lives in lib.rs: see there for the keys
//! and the command line. `viewer` shows its materials and trees one by one.)
fn main() {
    voxel_terrain::run(voxel_terrain::Scene::World);
}
