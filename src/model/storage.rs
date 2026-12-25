use std::io::Write;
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
    // JSON has no NaN/infinity: serde writes them as `null`, which cannot be read back.
    // Refuse to replace a good file with one that would not open.
    parse_project_json(&json).map_err(|e| format!("Not saved, project has invalid values: {e}"))?;
    write_file_atomic(path, json.as_bytes()).map_err(|e| format!("Write error: {e}"))
}

/// Replaces `path` with `bytes` in one step: the data goes to a temporary file in the same
/// folder, is flushed to disk, then renamed over the target. A crash, power loss or full disk
/// mid-write leaves the previous file intact.
pub fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    // Write through symlinks instead of replacing the link itself.
    let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let name = target
        .file_name()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no file name"))?;
    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(name);
    tmp_name.push(format!(".{}.tmp", std::process::id()));
    let tmp = target.with_file_name(tmp_name);

    let mut file = match std::fs::File::create(&tmp) {
        Ok(f) => f,
        // The file may be writable in a folder that is not: an in-place write is all we can do.
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            return std::fs::write(&target, bytes);
        }
        Err(e) => return Err(e),
    };
    let result = (|| {
        file.write_all(bytes)?;
        if let Ok(meta) = std::fs::metadata(&target) {
            // Renaming would bypass a read-only flag the user set on the project file.
            if meta.permissions().readonly() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "file is read-only",
                ));
            }
            file.set_permissions(meta.permissions())?;
        }
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, &target)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}
