use std::path::Path;

use crate::model::types::{InflatableProject, fabric_presets};

pub fn parse_project_json(json: &str) -> Result<InflatableProject, String> {
    let mut proj: InflatableProject = serde_json::from_str(json)
        .map_err(|e| format!("Invalid Pressure Pattern Lab JSON: {e}"))?;

    // Backfill woven orthotropic defaults from matching preset for older JSON files
    let presets = fabric_presets();
    let matched = presets
        .iter()
        .find(|m| m.id == proj.material.id)
        .unwrap_or(&presets[0]);
    if proj.material.orthotropic_enabled.is_none() {
        proj.material.orthotropic_enabled = matched.orthotropic_enabled;
    }
    if proj.material.weft_stiffness_ratio.is_none() {
        proj.material.weft_stiffness_ratio = matched.weft_stiffness_ratio;
    }
    if proj.material.bias_shear_ratio.is_none() {
        proj.material.bias_shear_ratio = matched.bias_shear_ratio;
    }
    if proj.material.shear_lock_deg.is_none() {
        proj.material.shear_lock_deg = matched.shear_lock_deg;
    }
    Ok(proj)
}

pub fn serialize_project_json(project: &InflatableProject) -> Result<String, String> {
    serde_json::to_string_pretty(project).map_err(|e| format!("JSON serialize error: {e}"))
}

pub fn load_project_file(path: &Path) -> Result<InflatableProject, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("Read error: {e}"))?;
    parse_project_json(&raw)
}

pub fn save_project_file(path: &Path, project: &InflatableProject) -> Result<(), String> {
    let json = serialize_project_json(project)?;
    std::fs::write(path, json).map_err(|e| format!("Write error: {e}"))
}
