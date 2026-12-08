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

    // 4. Seams: fewer than 2 members, missing piece refs, length mismatch > 0.5 cm, duplicates
    let mut seen_seam_sigs: HashMap<Vec<(String, u8, usize, String)>, usize> = HashMap::new();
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

        let mut sig: Vec<(String, u8, usize, String)> = s
            .members
            .iter()
            .map(|m| {
                (
                    m.piece_id.clone(),
                    match m.kind {
                        crate::model::types::SeamMemberKind::Boundary => 0,
                        crate::model::types::SeamMemberKind::Internal => 1,
                    },
                    m.side_index.unwrap_or(0),
                    m.internal_line_id.clone().unwrap_or_default(),
                )
            })
            .collect();
        sig.sort();
        if let Some(&prev_idx) = seen_seam_sigs.get(&sig) {
            issues.push(ValidationIssue {
                severity: IssueSeverity::Warn,
                message: format!(
                    "{seam_label} duplicates Seam #{} (identical edges).",
                    prev_idx + 1
                ),
                target: IssueTarget::Seam(s.id.clone()),
            });
        } else if !sig.is_empty() {
            seen_seam_sigs.insert(sig, idx);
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

        if s.construction == crate::model::types::SeamConstruction::JoinedFold {
            if let Err(reason) = crate::model::fabrication::check_seam_joinability(project, idx) {
                issues.push(ValidationIssue {
                    severity: IssueSeverity::Warn,
                    message: format!(
                        "{seam_label} is marked Joined / Fold, but cannot be flat-joined: {reason}."
                    ),
                    target: IssueTarget::Seam(s.id.clone()),
                });
            }
        }
    }

    // 5. Detect reinforcement patches accidentally assigned to their host's chamber
    // (sewn exclusively onto internal lines of pieces already in the same chamber)
    for p in &project.pieces {
        let Some(cid) = p.chamber_in else {
            continue;
        };
        if p.chamber_out.is_some() {
            continue;
        }
        let mut seam_count = 0usize;
        let mut all_same_chamber_internal = true;
        for s in &project.seams {
            if !s.members.iter().any(|m| m.piece_id == p.id) {
                continue;
            }
            seam_count += 1;
            let others: Vec<_> = s.members.iter().filter(|m| m.piece_id != p.id).collect();
            if others.is_empty() {
                all_same_chamber_internal = false;
                break;
            }
            for om in others {
                let host_same_ch = piece_map
                    .get(om.piece_id.as_str())
                    .is_some_and(|hp| hp.chamber_in == Some(cid) || hp.chamber_out == Some(cid));
                if om.kind != crate::model::types::SeamMemberKind::Internal || !host_same_ch {
                    all_same_chamber_internal = false;
                    break;
                }
            }
            if !all_same_chamber_internal {
                break;
            }
        }
        if seam_count >= 2 && all_same_chamber_internal {
            issues.push(ValidationIssue {
                severity: IssueSeverity::Warn,
                message: format!(
                    "Piece '{}' is sewn onto internal lines of Chamber {cid} while also assigned to Chamber {cid}. If it is a reinforcement patch, set In/Out to Outside/Outside so it does not add unbalanced pressure.",
                    p.name
                ),
                target: IssueTarget::Piece(p.id.clone()),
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

    let mut host_lines_to_remove: Vec<(String, String)> = Vec::new();
    for p in &project.pieces {
        if id_set.contains(p.id.as_str()) {
            summary.removed_names.push(p.name.clone());
            // When deleting a linked reinforcement patch, also remove its managed sew lines on host cloth
            match &p.patch_link {
                Some(crate::model::types::PatchLink::Interior {
                    host_piece_id,
                    host_outline_line_id,
                    host_stitch_line_ids,
                    ..
                }) => {
                    host_lines_to_remove.push((host_piece_id.clone(), host_outline_line_id.clone()));
                    for lid in host_stitch_line_ids {
                        host_lines_to_remove.push((host_piece_id.clone(), lid.clone()));
                    }
                }
                Some(crate::model::types::PatchLink::SeamBridge {
                    piece_a_id,
                    outline_a_line_id,
                    stitch_a_line_ids,
                    piece_b_id,
                    outline_b_line_id,
                    stitch_b_line_ids,
                    ..
                }) => {
                    host_lines_to_remove.push((piece_a_id.clone(), outline_a_line_id.clone()));
                    for lid in stitch_a_line_ids {
                        host_lines_to_remove.push((piece_a_id.clone(), lid.clone()));
                    }
                    host_lines_to_remove.push((piece_b_id.clone(), outline_b_line_id.clone()));
                    for lid in stitch_b_line_ids {
                        host_lines_to_remove.push((piece_b_id.clone(), lid.clone()));
                    }
                }
                None => {}
            }
        }
    }
    if summary.removed_names.is_empty() {
        return summary;
    }

    project.pieces.retain(|p| !id_set.contains(p.id.as_str()));
    for p in &mut project.pieces {
        if !host_lines_to_remove.is_empty() {
            p.internal_lines.retain(|l| {
                !host_lines_to_remove
                    .iter()
                    .any(|(hp, hl)| hp == &p.id && hl == &l.id)
            });
        }
        if let Some(link) = &p.patch_link {
            let host_deleted = match link {
                crate::model::types::PatchLink::Interior { host_piece_id, .. } => {
                    id_set.contains(host_piece_id.as_str())
                }
                crate::model::types::PatchLink::SeamBridge {
                    piece_a_id,
                    piece_b_id,
                    ..
                } => id_set.contains(piece_a_id.as_str()) || id_set.contains(piece_b_id.as_str()),
            };
            if host_deleted {
                p.patch_link = None;
            }
        }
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
