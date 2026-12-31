// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Text alongside the action frame. Keep native row numbers and state.
//! Deep indentation and repeated lists of toolkit actions otherwise crowd
//! actual labels, values and document text out of a turn.

use serde_json::Value;

const LIMIT: usize = 8_000;

/// A long toolbar can occupy the entire prefix of the tree. Give the
/// model a small map of the document even when the rows below are cut.
/// Use the SDK's structured roles and original indices, never a role or
/// a row number inferred from application text.
fn outline(elements: &Value) -> String {
    let mut tabs = String::new();
    let mut headings = String::new();
    for el in elements.as_array().into_iter().flatten() {
        let (Some(i), Some(role), Some(label)) = (
            el["element_index"].as_u64(),
            el["role"].as_str(),
            el["label"].as_str(),
        ) else {
            continue;
        };
        if el["is_password"] == true || label.trim().is_empty() || label.len() > 160 {
            continue;
        }
        let (group, name) = match role.to_ascii_lowercase().as_str() {
            "tab" | "tab item" | "page tab" | "tabitem" | "axtab" => (&mut tabs, "Tabs"),
            "heading" | "axheading" => (&mut headings, "Headings"),
            _ => continue,
        };
        if group.len() >= 384 {
            continue;
        }
        if group.is_empty() {
            group.push_str(name);
        }
        // Quoting also keeps newlines in a label inside a single entry.
        group.push_str(&format!(" [{i}] {}", el["label"]));
        if el["selected"] == true {
            group.push_str(" (selected)");
        }
    }
    [tabs, headings]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Strip trailing coordinate suffix, verbose closed-menu hint, and bare
/// `[actions=[...]]` catalogue from a single markdown row.
/// Returns `(body, closed_menu_count, trailing_point)`.
fn strip_row_noise(left: &str) -> (&str, Option<&str>, &str) {
    // Drop only the trailing action catalogue, never a substring
    // inside a quoted value or a block with other state flags.
    let (body, point) = left
        .rsplit_once(" @(")
        .filter(|(_, pos)| {
            pos.bytes()
                .all(|b| b.is_ascii_digit() || b",)- x".contains(&b))
        })
        .map_or((left, ""), |(body, _)| (body, &left[body.len()..]));
    let (body, menu) = body
        .strip_suffix(" items; click it to open)")
        .and_then(|s| s.rsplit_once(" (closed menu, "))
        .filter(|(_, n)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        .map_or((body, None), |(s, n)| (s, Some(n)));
    let body = body
        .strip_suffix("]]")
        .and_then(|s| s.rsplit_once(" [actions=["))
        .filter(|(_, names)| !names.contains(['"', '[', ']']))
        .map_or(body, |(prefix, _)| prefix);
    (body, menu, point)
}

fn append_bounded_line(out: &mut String, remaining: &mut usize, row: &str) -> bool {
    if !out.is_empty() {
        if *remaining == 0 {
            return true;
        }
        *remaining -= 1;
        out.push('\n');
    }
    let len = row.chars().count();
    if len > *remaining {
        out.extend(row.chars().take(remaining.saturating_sub(1)));
        if *remaining > 0 {
            out.push('…');
        }
        return true;
    }
    *remaining -= len;
    out.push_str(row);
    false
}

pub(super) fn compact(tree: &str, elements: &Value) -> (String, bool) {
    let dense = tree.len() > 2_000;
    let mut out = if dense {
        outline(elements)
    } else {
        String::new()
    };
    let mut remaining = LIMIT.saturating_sub(out.chars().count());
    let mut previous = None;
    for line in tree.lines() {
        let left = line.trim_start_matches(' ');
        let parent = previous.take();
        let row = if left.starts_with("- ") {
            let depth = line.len() - left.len();
            let indent = (depth / 2).min(6);
            let mut row = String::from(&"      "[..if dense { indent.min(2) } else { indent }]);
            let (body, menu, point) = strip_row_noise(left);
            // Chromium containers often expose only object replacement
            // characters for their children. Don't spend the text budget
            // on wrappers or drop a real control, value or state flag.
            if let Some((_, node)) = body.split_once("] ") {
                if let Some((role, name)) = node.split_once(" \"") {
                    if matches!(
                        role,
                        "panel" | "section" | "landmark" | "list" | "list item"
                    ) && name
                        .strip_suffix('"')
                        .is_some_and(|s| !s.is_empty() && s.chars().all(|ch| ch == '\u{fffc}'))
                        && body == left.strip_suffix(point).unwrap_or(left)
                    {
                        continue;
                    }
                }
            }
            // Some web toolkits echo a parent label in a display-only
            // child. Never merge two controls or two unrelated siblings.
            if let Some(value) = body.strip_prefix("- static = ") {
                if parent.is_some_and(|(d, label)| d < depth && value == label) {
                    continue;
                }
            }
            if let Some(start) = body.find('"') {
                let label = &body[start..];
                if label.ends_with('"') && label.matches('"').count() == 2 {
                    previous = Some((depth, label));
                }
            }
            row.push_str(body);
            if let Some(n) = menu {
                row.push_str(&format!(" (closed, {n} items)"));
            }
            // On long pages the pixels supply geometry. Keep position
            // hints for unlabeled controls and ambiguous visual targets.
            if !dense || !body.contains('"') || body.contains("\"\"") || body.contains('\u{fffc}') {
                row.push_str(point);
            }
            row
        } else {
            line.to_owned()
        };
        if append_bounded_line(&mut out, &mut remaining, &row) {
            return (out, true);
        }
    }
    (out, false)
}

/// Compact a rendered diff from [`cua_driver_core::window_state_view::compute_tree_diff`].
/// Preserves headers (`since ...`, `no change since ...`), `reindexed: ...`
/// lines, and `+ ` / `~ ` / `- ` prefixes with their original `[N]` indices.
pub(super) fn compact_diff(rendered: &str) -> (String, bool) {
    let dense = rendered.len() > 2_000;
    let mut out = String::new();
    let mut remaining = LIMIT;
    for line in rendered.lines() {
        let prefixed = line
            .strip_prefix("+ ")
            .map(|rest| ("+ ", rest))
            .or_else(|| line.strip_prefix("~ ").map(|rest| ("~ ", rest)))
            .or_else(|| line.strip_prefix("- ").map(|rest| ("- ", rest)));
        let row = if let Some((prefix, rest)) = prefixed {
            let (body, menu, point) = strip_row_noise(rest);
            let mut row = String::with_capacity(line.len());
            row.push_str(prefix);
            row.push_str(body);
            if let Some(n) = menu {
                row.push_str(&format!(" (closed, {n} items)"));
            }
            if !dense || !body.contains('"') || body.contains("\"\"") || body.contains('\u{fffc}') {
                row.push_str(point);
            }
            row
        } else {
            line.to_owned()
        };
        if append_bounded_line(&mut out, &mut remaining, &row) {
            return (out, true);
        }
    }
    (out, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_state_and_coordinates_survive_compaction_without_renumbering() {
        let tree = concat!(
            "  - [3] button \"Save [actions=[press]]\" [actions=[press,showContextMenu]] @(12,22) 32x14\n",
            "    - static = \"copy [actions=[press]]\"\n",
            "  - [84] AXButton \"Close\" [enabled=false actions=[press]]\n",
            "  - [87] entry \"Key\" = \"文\" [actions=[]]"
        );
        let (text, truncated) = compact(tree, &Value::Null);
        assert!(!truncated);
        assert_eq!(
            text,
            concat!(
                " - [3] button \"Save [actions=[press]]\" @(12,22) 32x14\n",
                "  - static = \"copy [actions=[press]]\"\n",
                " - [84] AXButton \"Close\" [enabled=false actions=[press]]\n",
                " - [87] entry \"Key\" = \"文\""
            )
        );
        let (long, cut) = compact(&format!("{tree}{}", "文".repeat(LIMIT)), &Value::Null);
        assert!(cut && long.ends_with('…'));
        assert_eq!(long.chars().count(), LIMIT);
    }

    #[test]
    fn long_documents_expose_navigation_even_after_the_row_limit() {
        let elements = serde_json::json!([
            {"role":"AXHeading","label":"Appearance\nColors","element_index":72},
            {"role":"page tab","label":"Editor","element_index":7,"selected":true},
            {"role":"TabItem","label":"Other","element_index":92},
            {"role":"tab","label":"hidden","element_index":44,"is_password":true}
        ]);
        let (text, cut) = compact(&"x".repeat(LIMIT), &elements);
        assert!(cut);
        assert_eq!(text.chars().count(), LIMIT);
        assert!(text.starts_with("Tabs [7] \"Editor\" (selected) [92] \"Other\"\nHeadings [72] \"Appearance\\nColors\"\n"));
        assert!(!text.contains("hidden"));
    }

    #[test]
    fn a_crowded_web_view_keeps_the_field_and_skips_inert_wrappers() {
        let tree = format!(
            "{}\n{}",
            "- [1] panel \"\u{fffc}\" @(12,30) 24x60\n".repeat(256),
            concat!(
                "- [91] entry \"City\" value=\"London\" @(22,33) 44x21\n",
                "- [93] button \"\" @(23,36) 44x22\n",
                "- [95] list item \"\u{fffc}\" [selected=true]\n",
                "- [97] panel \"\u{fffc}\" [actions=[press]]"
            )
        );
        let (text, cut) = compact(&tree, &Value::Null);
        assert!(!cut);
        assert_eq!(
            text.trim(),
            concat!(
                "- [91] entry \"City\" value=\"London\"\n",
                "- [93] button \"\" @(23,36) 44x22\n",
                "- [95] list item \"\u{fffc}\" [selected=true]\n",
                "- [97] panel \"\u{fffc}\""
            )
        );
    }

    #[test]
    fn only_an_immediate_static_echo_is_folded() {
        let (text, cut) = compact(
            concat!(
                "- [2] menu \"Edit\" [actions=[click]] (closed menu, 12 items; click it to open)\n",
                "- [7] button \"Text\" @(30,30) 20x20\n",
                "  - static = \"Text\" @(30,30) 20x20\n",
                "- [9] button \"Text\"\n",
                "- static = \"Text\""
            ),
            &Value::Null,
        );
        assert!(!cut);
        assert_eq!(text, "- [2] menu \"Edit\" (closed, 12 items)\n- [7] button \"Text\" @(30,30) 20x20\n- [9] button \"Text\"\n- static = \"Text\"");
    }

    #[test]
    fn compact_diff_preserves_prefixes_indices_and_reindexed_runs() {
        let rendered = concat!(
            "since view 1 (s00000001): 1 added, 1 changed, 1 removed. Use element_tokens s00000002:N for + and ~ rows and unchanged rows; - ids are from view 1 (s00000001).\n",
            "+ [3] button \"Save [actions=[press]]\" [actions=[press,showContextMenu]] @(12,22) 32x14\n",
            "~ [5] menu \"Edit\" [actions=[click]] (closed menu, 12 items; click it to open)\n",
            "- [8] AXButton \"Cancel\" [enabled=false actions=[press]]\n",
            "reindexed: [9-20] -> [10-21]"
        );
        let (text, cut) = compact_diff(rendered);
        assert!(!cut);
        assert_eq!(
            text,
            concat!(
                "since view 1 (s00000001): 1 added, 1 changed, 1 removed. Use element_tokens s00000002:N for + and ~ rows and unchanged rows; - ids are from view 1 (s00000001).\n",
                "+ [3] button \"Save [actions=[press]]\" @(12,22) 32x14\n",
                "~ [5] menu \"Edit\" (closed, 12 items)\n",
                "- [8] AXButton \"Cancel\" [enabled=false actions=[press]]\n",
                "reindexed: [9-20] -> [10-21]"
            )
        );

        let no_change = "no change since view 1 (s00000001). Rows and indices are as before; use snapshot_id s00000002 in element_tokens (s00000002:N).";
        let (unchanged_text, unchanged_cut) = compact_diff(no_change);
        assert!(!unchanged_cut);
        assert_eq!(unchanged_text, no_change);

        let (long, truncated) = compact_diff(&format!("{rendered}\n+ [99] entry \"K\" = \"{}\"", "文".repeat(LIMIT)));
        assert!(truncated && long.ends_with('…'));
        assert_eq!(long.chars().count(), LIMIT);
    }
}
