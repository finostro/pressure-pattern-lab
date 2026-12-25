//! Pressure Pattern Lab: pattern model, pneumatic cloth simulation and desktop UI.

pub mod model;
pub mod sim;
pub mod ui;

#[cfg(all(test, feature = "design-studies"))]
mod design_studies;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_arm50_opt;
#[cfg(test)]
mod tests_contact;
#[cfg(test)]
mod tests_gpu_vbd;
#[cfg(test)]
mod tests_newton_ipc;
#[cfg(test)]
mod tests_patch;
#[cfg(test)]
mod tests_robustness;
#[cfg(test)]
mod tests_seam_diag;
#[cfg(test)]
mod tests_vbd;
