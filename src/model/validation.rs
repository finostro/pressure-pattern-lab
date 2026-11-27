use std::collections::{HashMap, HashSet};

use crate::model::geometry::get_seam_member_length;
use crate::model::types::InflatableProject;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IssueSeverity {
    Warn,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IssueTarget {
    Piece(String),
    Seam(String),
    Chamber(i32),
    Weight(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationIssue {
    pub severity: IssueSeverity,
    pub message: String,
    pub target: IssueTarget,
}

/// Pure project validator detecting invalid or risky topology/configuration states.
pub fn validate_project(project: &InflatableProject) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();
    let piece_ids: HashSet<&str> = project.pieces.iter().map(|p| p.id.as_str()).collect();
    let piece_map: HashMap<&str, &crate::model::types::PatternPiece> = project
        .pieces
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();

    // 1. Piece inner chamber == outer chamber (when both are real chambers)
    let mut used_chambers: HashSet<i32> = HashSet::new();
    for p in &project.pieces {
        if let Some(cid) = p.chamber_in {
            used_chambers.insert(cid);
        }
        if let Some(cid) = p.chamber_out {
            used_chambers.insert(cid);
        }
        if let (Some(c_in), Some(c_out)) = (p.chamber_in, p.chamber_out)
            && c_in == c_out
        {
            issues.push(ValidationIssue {
                severity: IssueSeverity::Error,
                message: format!(
                    "Piece '{}' has the same chamber ({}) on both sides.",
                    p.name, c_in
                ),
                target: IssueTarget::Piece(p.id.clone()),
            });
        }
    }

    // 2. Chamber with no assigned pieces
    for ch in &project.chambers {
        if !used_chambers.contains(&ch.id) {
            issues.push(ValidationIssue {
                severity: IssueSeverity::Warn,
                message: format!("Chamber '{}' has no pieces assigned.", ch.name),
                target: IssueTarget::Chamber(ch.id),
            });
        }
    }

    // 3. Weight mounted on a missing piece
    for w in &project.weights {
        if !piece_ids.contains(w.piece_id.as_str()) {
            issues.push(ValidationIssue {
                severity: IssueSeverity::Error,
                message: format!(
                    "Weight '{}' references missing piece '{}'.",
                    w.name, w.piece_id
                ),
                target: IssueTarget::Weight(w.id.clone()),
            });
        }
    }

    // 4. Seams: fewer than 2 members, missing piece refs, length mismatch > 0.5 cm
    for (idx, s) in project.seams.iter().enumerate() {
        let seam_label = format!("Seam #{}", idx + 1);
        if s.members.len() < 2 {
            issues.push(ValidationIssue {
                severity: IssueSeverity::Error,
                message: format!(
                    "{seam_label} has only {} member(s) (needs at least 2).",
                    s.members.len()
                ),
                target: IssueTarget::Seam(s.id.clone()),
            });
        }

        let mut min_len = f64::INFINITY;
        let mut max_len = f64::NEG_INFINITY;
        let mut valid_len_count = 0usize;

        for m in &s.members {
            if !piece_ids.contains(m.piece_id.as_str()) {
                issues.push(ValidationIssue {
                    severity: IssueSeverity::Error,
                    message: format!(
                        "{seam_label} references missing piece '{}'.",
                        m.piece_id
                    ),
                    target: IssueTarget::Seam(s.id.clone()),
                });
            } else if let Some(&piece) = piece_map.get(m.piece_id.as_str()) {
                let len = get_seam_member_length(piece, m);
                if len.is_finite() && len > 0.0 {
                    min_len = min_len.min(len);
                    max_len = max_len.max(len);
                    valid_len_count += 1;
                }
            }
        }

        if valid_len_count >= 2 && (max_len - min_len) > 0.5 {
            issues.push(ValidationIssue {
                severity: IssueSeverity::Warn,
                message: format!(
                    "{seam_label} length mismatch: Δ {:.2} cm ({:.1}–{:.1} cm).",
                    max_len - min_len,
                    min_len,
                    max_len
                ),
                target: IssueTarget::Seam(s.id.clone()),
            });
        }
    }

    issues
}

/// Summary of what was removed by [`delete_pieces`].
#[derive(Debug, Clone, Default)]
pub struct DeletePiecesSummary {
    pub removed_names: Vec<String>,
    pub removed_seams: usize,
    pub removed_weights: usize,
}

impl DeletePiecesSummary {
    pub fn status_text(&self) -> String {
        if self.removed_names.is_empty() {
            return String::new();
        }
        let target = if self.removed_names.len() == 1 {
            format!("'{}'", self.removed_names[0])
        } else {
            format!("{} pieces", self.removed_names.len())
        };
        let mut extras = Vec::new();
        if self.removed_seams > 0 {
            extras.push(format!(
                "{} {}",
                self.removed_seams,
                if self.removed_seams == 1 {
                    "seam"
                } else {
                    "seams"
                }
            ));
        }
        if self.removed_weights > 0 {
            extras.push(format!(
                "{} {}",
                self.removed_weights,
                if self.removed_weights == 1 {
                    "weight"
                } else {
                    "weights"
                }
            ));
        }
        if extras.is_empty() {
            format!("Deleted {target} — Ctrl+Z to undo")
        } else {
            format!("Deleted {target} ({} removed) — Ctrl+Z to undo", extras.join(", "))
        }
    }
}

/// Remove one or more pieces and clean up symmetry links, seams, and mounted weights.
pub fn delete_pieces(project: &mut InflatableProject, piece_ids: &[String]) -> DeletePiecesSummary {
    let id_set: HashSet<&str> = piece_ids.iter().map(|s| s.as_str()).collect();
    let mut summary = DeletePiecesSummary::default();
    if id_set.is_empty() {
        return summary;
    }

    for p in &project.pieces {
        if id_set.contains(p.id.as_str()) {
            summary.removed_names.push(p.name.clone());
        }
    }
    if summary.removed_names.is_empty() {
        return summary;
    }

    project.pieces.retain(|p| !id_set.contains(p.id.as_str()));
    for p in &mut project.pieces {
        if p.symmetry_link
            .as_ref()
            .is_some_and(|l| id_set.contains(l.target_piece_id.as_str()))
        {
            p.symmetry_link = None;
        }
        if let Some(holes) = &mut p.holes {
            for h in holes {
                if h.symmetry_link
                    .as_ref()
                    .is_some_and(|l| id_set.contains(l.target_piece_id.as_str()))
                {
                    h.symmetry_link = None;
                }
            }
        }
    }

    let seams_before = project.seams.len();
    for s in &mut project.seams {
        s.members.retain(|m| !id_set.contains(m.piece_id.as_str()));
    }
    project.seams.retain(|s| s.members.len() >= 2);
    summary.removed_seams = seams_before.saturating_sub(project.seams.len());

    let weights_before = project.weights.len();
    project
        .weights
        .retain(|w| !id_set.contains(w.piece_id.as_str()));
    summary.removed_weights = weights_before.saturating_sub(project.weights.len());

    summary
}
