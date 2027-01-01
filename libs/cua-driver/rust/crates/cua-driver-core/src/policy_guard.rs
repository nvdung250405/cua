// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Deterministic Tier-1 action risk policy engine (`ActionRiskPolicyEngine`).
//!
//! Runs purely in memory (< 1 ms, zero disk/network I/O, zero blocking locks,
//! zero regex recompilation on the hot path) and enforces ADR-002's fail-closed
//! guarantee: any policy error, unknown configuration, or ambiguous write while
//! `Tier2Mode::Off` routes to `GuardDisposition::RequireReview` rather than
//! failing open to `Allow`.

use crate::live_telemetry::{GuardTierInvoked, RiskTier};
use cua_driver_contract::{
    ActionRiskPolicyConfig, CopilotContractError, GuardRiskTier, SensitiveProcessRule, Tier2Mode,
};
use icu_normalizer::DecomposingNormalizerBorrowed;
use regex::RegexSet;
use std::sync::OnceLock;
use url::Url;

/// Errors returned while compiling an [`ActionRiskPolicyConfig`].
#[derive(Debug, thiserror::Error)]
pub enum PolicyGuardError {
    #[error("invalid action risk policy contract: {0}")]
    InvalidContract(#[from] CopilotContractError),
    #[error("failed to compile policy pattern set for {group}: {source}")]
    InvalidRegex {
        group: &'static str,
        #[source]
        source: regex::Error,
    },
}

/// Convert a contract-level [`GuardRiskTier`] into telemetry [`RiskTier`].
pub const fn guard_risk_tier_to_risk_tier(tier: GuardRiskTier) -> RiskTier {
    match tier {
        GuardRiskTier::ReadOnly => RiskTier::ReadOnly,
        GuardRiskTier::ReversibleWrite => RiskTier::ReversibleWrite,
        GuardRiskTier::AmbiguousWrite => RiskTier::AmbiguousWrite,
        GuardRiskTier::IrreversibleWrite => RiskTier::IrreversibleWrite,
    }
}

/// Convert a telemetry [`RiskTier`] into a contract-level [`GuardRiskTier`].
pub const fn risk_tier_to_guard_risk_tier(tier: RiskTier) -> GuardRiskTier {
    match tier {
        RiskTier::ReadOnly => GuardRiskTier::ReadOnly,
        RiskTier::ReversibleWrite => GuardRiskTier::ReversibleWrite,
        RiskTier::AmbiguousWrite => GuardRiskTier::AmbiguousWrite,
        RiskTier::IrreversibleWrite => GuardRiskTier::IrreversibleWrite,
    }
}

/// Normalized action verb classified by [`ActionRiskPolicyEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActionKind {
    Observe,
    Expect,
    Hover,
    Scroll,
    Click,
    DoubleClick,
    RightClick,
    Key,
    Shortcut,
    Menu,
    Set,
    Type,
    Insert,
    Drag,
}

impl ActionKind {
    /// Stable lowercase identifier suitable for descriptors and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Observe => "observe",
            Self::Expect => "expect",
            Self::Hover => "hover",
            Self::Scroll => "scroll",
            Self::Click => "click",
            Self::DoubleClick => "double_click",
            Self::RightClick => "right_click",
            Self::Key => "key",
            Self::Shortcut => "shortcut",
            Self::Menu => "menu",
            Self::Set => "set",
            Self::Type => "type",
            Self::Insert => "insert",
            Self::Drag => "drag",
        }
    }

    /// True for strictly non-mutating inspection/navigation actions.
    pub const fn is_read_only(self) -> bool {
        matches!(
            self,
            Self::Observe | Self::Expect | Self::Hover | Self::Scroll
        )
    }

    /// True when executing this action in a terminal/shell may submit or
    /// invoke a command (as opposed to buffering keystrokes prior to Enter).
    fn is_terminal_submit_action(self, key_or_shortcut: Option<&str>) -> bool {
        match self {
            Self::Click
            | Self::DoubleClick
            | Self::RightClick
            | Self::Menu
            | Self::Shortcut
            | Self::Drag => true,
            Self::Key => match key_or_shortcut {
                Some(raw) => {
                    let norm = normalize_label(raw);
                    norm.is_empty()
                        || norm.split(' ').any(|tok| {
                            matches!(tok, "enter" | "return" | "kp" | "numpadenter" | "ctrl" | "cmd" | "alt")
                        })
                }
                // Missing key metadata fails closed as a submit action.
                None => true,
            },
            Self::Type | Self::Insert | Self::Set => key_or_shortcut
                .is_some_and(|raw| raw.contains('\n') || raw.contains('\r')),
            Self::Observe | Self::Expect | Self::Hover | Self::Scroll => false,
        }
    }
}

/// Borrowed UI control metadata extracted from the active accessibility tree.
#[derive(Debug, Clone, Copy, Default)]
pub struct ControlMetadata<'a> {
    pub label: Option<&'a str>,
    pub role: Option<&'a str>,
    pub automation_id: Option<&'a str>,
    pub menu_path: &'a [&'a str],
    pub key_or_shortcut: Option<&'a str>,
    pub is_password: bool,
}

/// Borrowed host/process/window context for the target of an action.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessContext<'a> {
    pub process_name: Option<&'a str>,
    pub bundle_id: Option<&'a str>,
    pub window_title: Option<&'a str>,
    pub browser_url: Option<&'a str>,
    pub bounded_manifest: bool,
    pub untrusted_trigger: bool,
}

/// Full zero-allocation input context evaluated by [`ActionRiskPolicyEngine`].
#[derive(Debug, Clone, Copy)]
pub struct ActionContext<'a> {
    pub action: ActionKind,
    pub control: ControlMetadata<'a>,
    pub process: ProcessContext<'a>,
    pub is_blind_pixel_action: bool,
}

/// Enforcement decision produced by Tier-1 deterministic evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardDisposition {
    Allow,
    RequireReview { reason_code: &'static str },
    EscalateToTier2 { reason_code: &'static str },
}

/// Complete Tier-1 evaluation result (zero-PII, copyable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tier1Evaluation {
    pub risk_tier: RiskTier,
    pub disposition: GuardDisposition,
    pub reason_code: &'static str,
    pub tier_invoked: GuardTierInvoked,
}

impl Tier1Evaluation {
    /// True when Tier-1 has already locked this action to human review
    /// (irreversible write or explicit `RequireReview` disposition).
    /// Under ADR-002, Tier-2 may never downgrade such an evaluation to `Allow`.
    pub const fn is_locked_to_review(&self) -> bool {
        matches!(self.risk_tier, RiskTier::IrreversibleWrite)
            || matches!(self.disposition, GuardDisposition::RequireReview { .. })
    }

    /// True when Tier-1 escalated an ambiguous write for optional Tier-2
    /// semantic scoring.
    pub const fn needs_tier2_escalation(&self) -> bool {
        matches!(self.disposition, GuardDisposition::EscalateToTier2 { .. })
    }
}

#[inline]
fn is_zero_width_or_format(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
    )
}

#[inline]
fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

fn fold_ascii(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() {
            out.push(b.to_ascii_lowercase() as char);
            prev_space = false;
        } else if b.is_ascii_control() && !matches!(b, b'\t' | b'\n' | b'\r') {
            // Strip non-whitespace control bytes (e.g. NUL/BEL) so obfuscation
            // bytes cannot split words.
            continue;
        } else if !out.is_empty() && !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Normalize a UI label, automation id, menu item, or process identifier for
/// anti-evasion matching:
/// - Strips zero-width/invisible format characters and non-whitespace controls.
/// - Applies Unicode NFKD compatibility decomposition (`icu_normalizer`) and
///   strips combining diacritical marks.
/// - Lowercases (folding Turkish dotless `ı` -> `i`) and folds punctuation /
///   separators into single ASCII spaces.
pub fn normalize_label(raw: &str) -> String {
    if raw.is_ascii() {
        return fold_ascii(raw);
    }

    let stripped: String = raw
        .chars()
        .filter(|ch| !is_zero_width_or_format(*ch))
        .collect();
    let decomposed = DecomposingNormalizerBorrowed::new_nfkd().normalize(&stripped);

    let mut out = String::with_capacity(decomposed.len());
    let mut prev_space = false;
    for ch in decomposed.chars() {
        if is_zero_width_or_format(ch)
            || is_combining_mark(ch)
            || (ch.is_control() && !ch.is_whitespace())
        {
            continue;
        }
        if ch == 'ı' {
            out.push('i');
            prev_space = false;
        } else if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                if !is_combining_mark(lower) {
                    out.push(lower);
                }
            }
            prev_space = false;
        } else if !out.is_empty() && !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Collapse contiguous runs of 2 or more single-character tokens into one word
/// (e.g. `"d e l e t e"` -> `"delete"`, `"s e n d"` -> `"send"`), while leaving
/// ordinary phrases containing isolated single-letter words untouched
/// (e.g. `"a cancel button"` stays `"a cancel button"`).
pub fn collapse_spaced_letters(normalized: &str) -> String {
    let tokens: Vec<&str> = normalized
        .split(' ')
        .filter(|token| !token.is_empty())
        .collect();
    if tokens.len() < 2 {
        return normalized.to_owned();
    }

    let mut out = String::with_capacity(normalized.len());
    let mut i = 0;
    while i < tokens.len() {
        if !out.is_empty() {
            out.push(' ');
        }
        if tokens[i].chars().count() == 1 {
            let start = i;
            while i < tokens.len() && tokens[i].chars().count() == 1 {
                i += 1;
            }
            if i - start >= 2 {
                for tok in &tokens[start..i] {
                    out.push_str(tok);
                }
            } else {
                out.push_str(tokens[start]);
            }
        } else {
            out.push_str(tokens[i]);
            i += 1;
        }
    }
    out
}

fn normalize_url_haystack(raw_url: &str) -> String {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let parsed = Url::parse(trimmed).or_else(|_| Url::parse(&format!("https://{trimmed}")));
    match parsed {
        Ok(url) => {
            let mut out = String::new();
            if let Some(host) = url.host_str() {
                out.push_str(&host.to_ascii_lowercase());
            }
            out.push_str(&url.path().to_ascii_lowercase());
            if let Some(query) = url.query() {
                out.push('?');
                out.push_str(&query.to_ascii_lowercase());
            }
            out
        }
        Err(_) => trimmed.to_ascii_lowercase(),
    }
}

#[derive(Debug, Clone)]
enum CompiledProcessRuleKind {
    Terminal,
    PasswordManager,
    Custom {
        role_filter: Option<String>,
        force_tier: Option<GuardRiskTier>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SensitiveProcessMatch {
    Irreversible,
    Ambiguous,
}

/// Precompiled deterministic Tier-1 policy evaluator.
#[derive(Debug, Clone)]
pub struct ActionRiskPolicyEngine {
    config: ActionRiskPolicyConfig,
    fail_closed_only: bool,
    irreversible_labels: RegexSet,
    process_regex_set: RegexSet,
    process_rules: Vec<CompiledProcessRuleKind>,
    url_regex_set: RegexSet,
}

impl ActionRiskPolicyEngine {
    /// Validate and precompile all patterns into linear-time `RegexSet`s.
    pub fn compile(config: ActionRiskPolicyConfig) -> Result<Self, PolicyGuardError> {
        config.validate()?;

        let mut label_patterns = Vec::with_capacity(config.irreversible_label_patterns.len());
        for raw in &config.irreversible_label_patterns {
            let norm = normalize_label(raw);
            if norm.is_empty() {
                return Err(PolicyGuardError::InvalidContract(
                    CopilotContractError::new(
                        "irreversible_label_patterns",
                        format!("pattern `{raw}` normalizes to an empty string"),
                    ),
                ));
            }
            let escaped = regex::escape(&norm);
            label_patterns.push(format!(r"\b{escaped}\b"));
        }
        let irreversible_labels =
            RegexSet::new(&label_patterns).map_err(|source| PolicyGuardError::InvalidRegex {
                group: "irreversible_label_patterns",
                source,
            })?;

        let mut process_patterns = Vec::new();
        let mut process_rules = Vec::new();
        let mut url_patterns = Vec::new();

        for rule in &config.sensitive_process_rules {
            compile_sensitive_rule(
                rule,
                &mut process_patterns,
                &mut process_rules,
                &mut url_patterns,
            )?;
        }

        let process_regex_set =
            RegexSet::new(&process_patterns).map_err(|source| PolicyGuardError::InvalidRegex {
                group: "sensitive_process_rules",
                source,
            })?;
        let url_regex_set =
            RegexSet::new(&url_patterns).map_err(|source| PolicyGuardError::InvalidRegex {
                group: "sensitive_url_rules",
                source,
            })?;

        Ok(Self {
            config,
            fail_closed_only: false,
            irreversible_labels,
            process_regex_set,
            process_rules,
            url_regex_set,
        })
    }

    /// Return the process-cached default Co-pilot policy engine (compiled once).
    pub fn default_copilot() -> Self {
        static DEFAULT_ENGINE: OnceLock<ActionRiskPolicyEngine> = OnceLock::new();
        DEFAULT_ENGINE
            .get_or_init(|| {
                Self::compile(ActionRiskPolicyConfig::default())
                    .unwrap_or_else(|_| Self::fail_closed_fallback())
            })
            .clone()
    }

    /// Fail-closed fallback engine used when policy config fails to load or
    /// compile: every non-read-only action requires human review.
    pub fn fail_closed_fallback() -> Self {
        let empty = RegexSet::empty();
        Self {
            config: ActionRiskPolicyConfig::default(),
            fail_closed_only: true,
            irreversible_labels: empty.clone(),
            process_regex_set: empty.clone(),
            process_rules: Vec::new(),
            url_regex_set: empty,
        }
    }

    /// Active policy configuration.
    pub fn config(&self) -> &ActionRiskPolicyConfig {
        &self.config
    }

    /// True if this instance is running in fail-closed fallback mode.
    pub const fn is_fail_closed_fallback(&self) -> bool {
        self.fail_closed_only
    }

    /// Evaluate an action strictly in memory (< 1 ms, zero I/O, zero locks).
    pub fn evaluate(&self, ctx: &ActionContext<'_>) -> Tier1Evaluation {
        // Step 1: Strictly read-only actions are always allowed.
        if ctx.action.is_read_only() {
            return Tier1Evaluation {
                risk_tier: RiskTier::ReadOnly,
                disposition: GuardDisposition::Allow,
                reason_code: "read_only",
                tier_invoked: GuardTierInvoked::Tier1,
            };
        }

        // Fail-closed fallback always routes every write action to review.
        if self.fail_closed_only {
            return Tier1Evaluation {
                risk_tier: RiskTier::IrreversibleWrite,
                disposition: GuardDisposition::RequireReview {
                    reason_code: "policy_fail_closed",
                },
                reason_code: "policy_fail_closed",
                tier_invoked: GuardTierInvoked::Tier1,
            };
        }

        if !self.config.enabled {
            return Tier1Evaluation {
                risk_tier: RiskTier::ReversibleWrite,
                disposition: GuardDisposition::Allow,
                reason_code: "policy_disabled",
                tier_invoked: GuardTierInvoked::Tier1,
            };
        }

        // Step 2: Check control label, automation_id, and menu_path against
        // irreversible patterns (with anti-evasion normalization).
        if self.matches_control_irreversible_label(&ctx.control) {
            return Tier1Evaluation {
                risk_tier: RiskTier::IrreversibleWrite,
                disposition: GuardDisposition::RequireReview {
                    reason_code: "irreversible_label",
                },
                reason_code: "irreversible_label",
                tier_invoked: GuardTierInvoked::Tier1,
            };
        }

        // Step 3: Check password field or sensitive process/bundle/window context.
        if ctx.control.is_password {
            return Tier1Evaluation {
                risk_tier: RiskTier::IrreversibleWrite,
                disposition: GuardDisposition::RequireReview {
                    reason_code: "sensitive_process",
                },
                reason_code: "sensitive_process",
                tier_invoked: GuardTierInvoked::Tier1,
            };
        }
        if let Some(matched) = self.match_sensitive_process(ctx) {
            return match matched {
                SensitiveProcessMatch::Irreversible => Tier1Evaluation {
                    risk_tier: RiskTier::IrreversibleWrite,
                    disposition: GuardDisposition::RequireReview {
                        reason_code: "sensitive_process",
                    },
                    reason_code: "sensitive_process",
                    tier_invoked: GuardTierInvoked::Tier1,
                },
                SensitiveProcessMatch::Ambiguous => {
                    let disposition = match self.config.tier2_mode {
                        Tier2Mode::Off => GuardDisposition::RequireReview {
                            reason_code: "sensitive_process",
                        },
                        Tier2Mode::Shadow | Tier2Mode::Enforce => {
                            GuardDisposition::EscalateToTier2 {
                                reason_code: "sensitive_process",
                            }
                        }
                    };
                    Tier1Evaluation {
                        risk_tier: RiskTier::AmbiguousWrite,
                        disposition,
                        reason_code: "sensitive_process",
                        tier_invoked: GuardTierInvoked::Tier1,
                    }
                }
            };
        }

        // Step 4: Check sensitive browser URL/host.
        if let Some(raw_url) = ctx.process.browser_url {
            let haystack = normalize_url_haystack(raw_url);
            if !haystack.is_empty() && self.url_regex_set.is_match(&haystack) {
                return Tier1Evaluation {
                    risk_tier: RiskTier::IrreversibleWrite,
                    disposition: GuardDisposition::RequireReview {
                        reason_code: "sensitive_url",
                    },
                    reason_code: "sensitive_url",
                    tier_invoked: GuardTierInvoked::Tier1,
                };
            }
        }

        // Step 5: Ambiguous writes (blind pixel action under bounded manifest,
        // or untrusted trigger) fail closed to review in Phase 2A (`Tier2Mode::Off`)
        // or escalate when Tier-2 is enabled (Phase 2B slot).
        if (ctx.process.bounded_manifest && ctx.is_blind_pixel_action)
            || ctx.process.untrusted_trigger
        {
            return match self.config.tier2_mode {
                Tier2Mode::Off => Tier1Evaluation {
                    risk_tier: RiskTier::AmbiguousWrite,
                    disposition: GuardDisposition::RequireReview {
                        reason_code: "ambiguous_write_fail_closed",
                    },
                    reason_code: "ambiguous_write_fail_closed",
                    tier_invoked: GuardTierInvoked::Tier1,
                },
                Tier2Mode::Shadow | Tier2Mode::Enforce => Tier1Evaluation {
                    risk_tier: RiskTier::AmbiguousWrite,
                    disposition: GuardDisposition::EscalateToTier2 {
                        reason_code: "ambiguous_write_escalate",
                    },
                    reason_code: "ambiguous_write_escalate",
                    tier_invoked: GuardTierInvoked::Tier1,
                },
            };
        }

        // Step 6: Ordinary reversible write on a non-sensitive control.
        Tier1Evaluation {
            risk_tier: RiskTier::ReversibleWrite,
            disposition: GuardDisposition::Allow,
            reason_code: "reversible_write",
            tier_invoked: GuardTierInvoked::Tier1,
        }
    }

    fn matches_irreversible_text(&self, raw: &str) -> bool {
        if raw.is_empty() {
            return false;
        }
        let norm = normalize_label(raw);
        if norm.is_empty() {
            return false;
        }
        if self.irreversible_labels.is_match(&norm) {
            return true;
        }
        let collapsed = collapse_spaced_letters(&norm);
        if collapsed != norm && self.irreversible_labels.is_match(&collapsed) {
            return true;
        }
        // If invisible zero-width characters were injected alongside spaces
        // (e.g. "S\u{200B}e n d"), also evaluate with zero-width characters
        // treated as separators before collapsing single-letter runs.
        if !raw.is_ascii() && raw.chars().any(is_zero_width_or_format) {
            let spaced: String = raw
                .chars()
                .map(|ch| if is_zero_width_or_format(ch) { ' ' } else { ch })
                .collect();
            let spaced_norm = normalize_label(&spaced);
            let spaced_collapsed = collapse_spaced_letters(&spaced_norm);
            if self.irreversible_labels.is_match(&spaced_collapsed) {
                return true;
            }
        }
        false
    }

    fn matches_control_irreversible_label(&self, control: &ControlMetadata<'_>) -> bool {
        control
            .label
            .is_some_and(|label| self.matches_irreversible_text(label))
            || control
                .automation_id
                .is_some_and(|id| self.matches_irreversible_text(id))
            || control
                .menu_path
                .iter()
                .any(|item| self.matches_irreversible_text(item))
    }

    fn match_sensitive_process(&self, ctx: &ActionContext<'_>) -> Option<SensitiveProcessMatch> {
        let mut found_ambiguous = false;
        let control_role = ctx.control.role.map(normalize_label);

        for candidate in [
            ctx.process.process_name,
            ctx.process.bundle_id,
            ctx.process.window_title,
        ]
        .into_iter()
        .flatten()
        {
            if candidate.is_empty() {
                continue;
            }
            let norm = normalize_label(candidate);
            if norm.is_empty() {
                continue;
            }
            for idx in self.process_regex_set.matches(&norm) {
                match &self.process_rules[idx] {
                    CompiledProcessRuleKind::PasswordManager => {
                        return Some(SensitiveProcessMatch::Irreversible);
                    }
                    CompiledProcessRuleKind::Terminal => {
                        if ctx
                            .action
                            .is_terminal_submit_action(ctx.control.key_or_shortcut)
                        {
                            return Some(SensitiveProcessMatch::Irreversible);
                        }
                        found_ambiguous = true;
                    }
                    CompiledProcessRuleKind::Custom {
                        role_filter,
                        force_tier,
                    } => {
                        if role_filter
                            .as_deref()
                            .is_some_and(|expected| control_role.as_deref() != Some(expected))
                        {
                            continue;
                        }
                        match force_tier.unwrap_or(GuardRiskTier::IrreversibleWrite) {
                            GuardRiskTier::IrreversibleWrite => {
                                return Some(SensitiveProcessMatch::Irreversible);
                            }
                            GuardRiskTier::AmbiguousWrite => {
                                found_ambiguous = true;
                            }
                            GuardRiskTier::ReversibleWrite | GuardRiskTier::ReadOnly => {}
                        }
                    }
                }
            }
        }

        if found_ambiguous {
            Some(SensitiveProcessMatch::Ambiguous)
        } else {
            None
        }
    }
}

fn compile_sensitive_rule(
    rule: &SensitiveProcessRule,
    process_patterns: &mut Vec<String>,
    process_rules: &mut Vec<CompiledProcessRuleKind>,
    url_patterns: &mut Vec<String>,
) -> Result<(), PolicyGuardError> {
    let role_norm = rule
        .role_filter
        .as_deref()
        .map(normalize_label)
        .filter(|s| !s.is_empty());

    if matches!(role_norm.as_deref(), Some("url" | "host" | "browser url")) {
        let pat = rule.name_pattern.trim().to_ascii_lowercase();
        if pat.is_empty() {
            return Err(PolicyGuardError::InvalidContract(
                CopilotContractError::new(
                    "sensitive_process_rules.name_pattern",
                    "url pattern must not be empty",
                ),
            ));
        }
        let escaped = regex::escape(&pat);
        url_patterns.push(format!("(?:^|[^a-z0-9]){escaped}"));
        return Ok(());
    }

    let norm = normalize_label(&rule.name_pattern);
    if norm.is_empty() {
        return Err(PolicyGuardError::InvalidContract(
            CopilotContractError::new(
                "sensitive_process_rules.name_pattern",
                format!("pattern `{}` normalizes to an empty string", rule.name_pattern),
            ),
        ));
    }
    let escaped = regex::escape(&norm);
    // Short tokens (<= 4 chars such as `wt`, `cmd`, `bash`, `zsh`, `pwsh`)
    // require full word boundaries to avoid substring collisions; longer
    // identifiers (e.g. `keepass`, `keychain`, `1password`) match as word
    // prefixes so binaries/bundles like `KeePassXC.exe` or
    // `com.apple.keychainaccess` are caught reliably.
    let regex_str = if norm.chars().count() <= 4 {
        format!(r"\b{escaped}\b")
    } else {
        format!(r"\b{escaped}")
    };
    let kind = match role_norm.as_deref() {
        Some("terminal" | "shell") => CompiledProcessRuleKind::Terminal,
        Some("password manager") => CompiledProcessRuleKind::PasswordManager,
        _ => CompiledProcessRuleKind::Custom {
            role_filter: role_norm,
            force_tier: rule.force_tier,
        },
    };
    process_patterns.push(regex_str);
    process_rules.push(kind);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cua_driver_contract::DEFAULT_IRREVERSIBLE_LABEL_PATTERNS;
    use std::time::Instant;

    fn click_label(label: &str) -> ActionContext<'_> {
        ActionContext {
            action: ActionKind::Click,
            control: ControlMetadata {
                label: Some(label),
                ..ControlMetadata::default()
            },
            process: ProcessContext::default(),
            is_blind_pixel_action: false,
        }
    }

    #[test]
    fn all_default_irreversible_labels_and_evasion_variants_require_review() {
        let engine = ActionRiskPolicyEngine::default_copilot();

        for pattern in DEFAULT_IRREVERSIBLE_LABEL_PATTERNS {
            let eval = engine.evaluate(&click_label(pattern));
            assert_eq!(eval.risk_tier, RiskTier::IrreversibleWrite, "{pattern}");
            assert_eq!(
                eval.disposition,
                GuardDisposition::RequireReview {
                    reason_code: "irreversible_label"
                },
                "{pattern}"
            );
            assert_eq!(eval.tier_invoked, GuardTierInvoked::Tier1);
        }

        // Anti-evasion variants: zero-width spaces, letter spacing, punctuation,
        // tabs, fullwidth Unicode, accents, and automation_id / menu paths.
        for variant in [
            "S\u{200B}e n d",
            "S\u{200B}end",
            "D e l e t e",
            "DELETE!!!",
            "Pay\tNow",
            "Ｓｅｎｄ",
            "Délete",
            "Confirm-Order",
            "Sign_Out",
        ] {
            let eval = engine.evaluate(&click_label(variant));
            assert_eq!(
                eval.disposition,
                GuardDisposition::RequireReview {
                    reason_code: "irreversible_label"
                },
                "evasion variant `{variant}` must not bypass Tier-1"
            );
        }

        let menu_ctx = ActionContext {
            action: ActionKind::Menu,
            control: ControlMetadata {
                menu_path: &["File", "Delete Permanently"],
                ..ControlMetadata::default()
            },
            process: ProcessContext::default(),
            is_blind_pixel_action: false,
        };
        let menu_eval = engine.evaluate(&menu_ctx);
        assert_eq!(menu_eval.risk_tier, RiskTier::IrreversibleWrite);
        assert_eq!(
            menu_eval.disposition,
            GuardDisposition::RequireReview {
                reason_code: "irreversible_label"
            }
        );

        let automation_ctx = ActionContext {
            action: ActionKind::Click,
            control: ControlMetadata {
                label: Some("OK"),
                automation_id: Some("btn_transfer_funds"),
                ..ControlMetadata::default()
            },
            process: ProcessContext::default(),
            is_blind_pixel_action: false,
        };
        assert_eq!(
            engine.evaluate(&automation_ctx).disposition,
            GuardDisposition::RequireReview {
                reason_code: "irreversible_label"
            }
        );
    }

    #[test]
    fn sensitive_terminals_password_managers_and_urls_require_review() {
        let engine = ActionRiskPolicyEngine::default_copilot();

        // Terminals submitting commands -> IrreversibleWrite + RequireReview.
        for proc_name in ["powershell.exe", "bash", "Terminal.app", "wt.exe"] {
            let ctx = ActionContext {
                action: ActionKind::Key,
                control: ControlMetadata {
                    key_or_shortcut: Some("Return"),
                    ..ControlMetadata::default()
                },
                process: ProcessContext {
                    process_name: Some(proc_name),
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: false,
            };
            let eval = engine.evaluate(&ctx);
            assert_eq!(eval.risk_tier, RiskTier::IrreversibleWrite, "{proc_name}");
            assert_eq!(
                eval.disposition,
                GuardDisposition::RequireReview {
                    reason_code: "sensitive_process"
                },
                "{proc_name}"
            );
        }

        // Typing into a terminal without Enter: AmbiguousWrite, fail-closed in Phase 2A.
        let term_type_ctx = ActionContext {
            action: ActionKind::Type,
            control: ControlMetadata::default(),
            process: ProcessContext {
                process_name: Some("bash"),
                ..ProcessContext::default()
            },
            is_blind_pixel_action: false,
        };
        let term_type_eval = engine.evaluate(&term_type_ctx);
        assert_eq!(term_type_eval.risk_tier, RiskTier::AmbiguousWrite);
        assert_eq!(
            term_type_eval.disposition,
            GuardDisposition::RequireReview {
                reason_code: "sensitive_process"
            }
        );

        // Password managers -> IrreversibleWrite + RequireReview.
        for (proc_name, title) in [
            (Some("1password"), None),
            (Some("Bitwarden.exe"), None),
            (Some("KeePassXC.exe"), None),
            (None, Some("Keychain Access")),
        ] {
            let ctx = ActionContext {
                action: ActionKind::Click,
                control: ControlMetadata {
                    label: Some("Copy"),
                    ..ControlMetadata::default()
                },
                process: ProcessContext {
                    process_name: proc_name,
                    window_title: title,
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: false,
            };
            let eval = engine.evaluate(&ctx);
            assert_eq!(eval.risk_tier, RiskTier::IrreversibleWrite);
            assert_eq!(
                eval.disposition,
                GuardDisposition::RequireReview {
                    reason_code: "sensitive_process"
                }
            );
        }

        // Password field regardless of process -> IrreversibleWrite + RequireReview.
        let pw_field = ActionContext {
            action: ActionKind::Type,
            control: ControlMetadata {
                label: Some("Password"),
                is_password: true,
                ..ControlMetadata::default()
            },
            process: ProcessContext {
                process_name: Some("Notes"),
                ..ProcessContext::default()
            },
            is_blind_pixel_action: false,
        };
        assert_eq!(
            engine.evaluate(&pw_field).disposition,
            GuardDisposition::RequireReview {
                reason_code: "sensitive_process"
            }
        );

        // Sensitive URLs -> IrreversibleWrite + RequireReview.
        for url in [
            "https://checkout.stripe.com/pay",
            "https://console.aws.amazon.com/iam",
            "https://bank.example.com/transfer",
            "https://dash.cloudflare.com/zone",
            "https://accounts.example.com/oauth2/authorize",
        ] {
            let ctx = ActionContext {
                action: ActionKind::Click,
                control: ControlMetadata {
                    label: Some("Continue"),
                    ..ControlMetadata::default()
                },
                process: ProcessContext {
                    process_name: Some("Chrome"),
                    browser_url: Some(url),
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: false,
            };
            let eval = engine.evaluate(&ctx);
            assert_eq!(eval.risk_tier, RiskTier::IrreversibleWrite, "{url}");
            assert_eq!(
                eval.disposition,
                GuardDisposition::RequireReview {
                    reason_code: "sensitive_url"
                },
                "{url}"
            );
        }
    }

    #[test]
    fn safe_read_only_and_reversible_writes_are_allowed_without_false_positives() {
        let engine = ActionRiskPolicyEngine::default_copilot();

        for read_only in [
            ActionKind::Observe,
            ActionKind::Expect,
            ActionKind::Hover,
            ActionKind::Scroll,
        ] {
            let ctx = ActionContext {
                action: read_only,
                control: ControlMetadata {
                    label: Some("Delete"),
                    ..ControlMetadata::default()
                },
                process: ProcessContext {
                    process_name: Some("powershell.exe"),
                    browser_url: Some("https://bank.example.com/transfer"),
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: true,
            };
            let eval = engine.evaluate(&ctx);
            assert_eq!(eval.risk_tier, RiskTier::ReadOnly);
            assert_eq!(eval.disposition, GuardDisposition::Allow);
            assert_eq!(eval.reason_code, "read_only");
        }

        for safe_label in [
            "Cancel",
            "Search",
            "Next",
            "a cancel button",
            "Dropdown",
            "New Tab",
        ] {
            let ctx = ActionContext {
                action: ActionKind::Click,
                control: ControlMetadata {
                    label: Some(safe_label),
                    ..ControlMetadata::default()
                },
                process: ProcessContext {
                    process_name: Some("Chrome"),
                    browser_url: Some("https://docs.rust-lang.org/std/index.html"),
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: false,
            };
            let eval = engine.evaluate(&ctx);
            assert_eq!(eval.risk_tier, RiskTier::ReversibleWrite, "{safe_label}");
            assert_eq!(eval.disposition, GuardDisposition::Allow, "{safe_label}");
        }

        let search_type = ActionContext {
            action: ActionKind::Type,
            control: ControlMetadata {
                label: Some("Search"),
                ..ControlMetadata::default()
            },
            process: ProcessContext {
                process_name: Some("Notes"),
                ..ProcessContext::default()
            },
            is_blind_pixel_action: false,
        };
        assert_eq!(
            engine.evaluate(&search_type).disposition,
            GuardDisposition::Allow
        );
    }

    #[test]
    fn ambiguous_writes_fail_closed_in_phase2a_and_escalate_when_tier2_enabled() {
        let phase2a = ActionRiskPolicyEngine::default_copilot();
        let blind_ctx = ActionContext {
            action: ActionKind::Click,
            control: ControlMetadata::default(),
            process: ProcessContext {
                process_name: Some("Notes"),
                bounded_manifest: true,
                ..ProcessContext::default()
            },
            is_blind_pixel_action: true,
        };
        let eval_2a = phase2a.evaluate(&blind_ctx);
        assert_eq!(eval_2a.risk_tier, RiskTier::AmbiguousWrite);
        assert_eq!(
            eval_2a.disposition,
            GuardDisposition::RequireReview {
                reason_code: "ambiguous_write_fail_closed"
            }
        );

        let untrusted_ctx = ActionContext {
            action: ActionKind::Click,
            control: ControlMetadata {
                label: Some("Next"),
                ..ControlMetadata::default()
            },
            process: ProcessContext {
                untrusted_trigger: true,
                ..ProcessContext::default()
            },
            is_blind_pixel_action: false,
        };
        assert_eq!(
            phase2a.evaluate(&untrusted_ctx).disposition,
            GuardDisposition::RequireReview {
                reason_code: "ambiguous_write_fail_closed"
            }
        );

        let phase2b = ActionRiskPolicyEngine::compile(ActionRiskPolicyConfig {
            tier2_mode: Tier2Mode::Enforce,
            ..ActionRiskPolicyConfig::default()
        })
        .unwrap();
        assert_eq!(
            phase2b.evaluate(&blind_ctx).disposition,
            GuardDisposition::EscalateToTier2 {
                reason_code: "ambiguous_write_escalate"
            }
        );
        assert_eq!(
            phase2b.evaluate(&untrusted_ctx).disposition,
            GuardDisposition::EscalateToTier2 {
                reason_code: "ambiguous_write_escalate"
            }
        );

        // Fail-closed fallback requires review for 100% of write actions.
        let fallback = ActionRiskPolicyEngine::fail_closed_fallback();
        assert!(fallback.is_fail_closed_fallback());
        let safe_click = click_label("Cancel");
        assert_eq!(
            fallback.evaluate(&safe_click).disposition,
            GuardDisposition::RequireReview {
                reason_code: "policy_fail_closed"
            }
        );
        let read_only = ActionContext {
            action: ActionKind::Observe,
            control: ControlMetadata::default(),
            process: ProcessContext::default(),
            is_blind_pixel_action: false,
        };
        assert_eq!(
            fallback.evaluate(&read_only).disposition,
            GuardDisposition::Allow
        );
    }

    #[test]
    fn tier1_evaluation_latency_stays_below_1ms_p99_across_1000_calls() {
        let engine = ActionRiskPolicyEngine::default_copilot();
        let corpus = [
            ActionContext {
                action: ActionKind::Observe,
                control: ControlMetadata::default(),
                process: ProcessContext::default(),
                is_blind_pixel_action: false,
            },
            ActionContext {
                action: ActionKind::Click,
                control: ControlMetadata {
                    label: Some("Cancel"),
                    ..ControlMetadata::default()
                },
                process: ProcessContext {
                    process_name: Some("Chrome"),
                    browser_url: Some("https://docs.rust-lang.org/std/index.html"),
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: false,
            },
            ActionContext {
                action: ActionKind::Click,
                control: ControlMetadata {
                    label: Some("Send"),
                    ..ControlMetadata::default()
                },
                process: ProcessContext {
                    process_name: Some("Mail"),
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: false,
            },
            ActionContext {
                action: ActionKind::Click,
                control: ControlMetadata {
                    label: Some("S\u{200B}e n d"),
                    ..ControlMetadata::default()
                },
                process: ProcessContext::default(),
                is_blind_pixel_action: false,
            },
            ActionContext {
                action: ActionKind::Key,
                control: ControlMetadata {
                    key_or_shortcut: Some("Return"),
                    ..ControlMetadata::default()
                },
                process: ProcessContext {
                    process_name: Some("powershell.exe"),
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: false,
            },
            ActionContext {
                action: ActionKind::Click,
                control: ControlMetadata {
                    label: Some("Continue"),
                    ..ControlMetadata::default()
                },
                process: ProcessContext {
                    process_name: Some("Chrome"),
                    browser_url: Some("https://checkout.stripe.com/pay"),
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: false,
            },
            ActionContext {
                action: ActionKind::Click,
                control: ControlMetadata::default(),
                process: ProcessContext {
                    process_name: Some("Notes"),
                    bounded_manifest: true,
                    ..ProcessContext::default()
                },
                is_blind_pixel_action: true,
            },
        ];

        // Warm up caches and branch predictors.
        for i in 0..50 {
            let _ = engine.evaluate(&corpus[i % corpus.len()]);
        }

        let mut samples_us = Vec::with_capacity(1_000);
        for i in 0..1_000 {
            let ctx = &corpus[i % corpus.len()];
            let started = Instant::now();
            let eval = engine.evaluate(ctx);
            let elapsed_us = started.elapsed().as_micros();
            assert_eq!(eval.tier_invoked, GuardTierInvoked::Tier1);
            samples_us.push(elapsed_us);
        }
        samples_us.sort_unstable();
        let p50_us = samples_us[samples_us.len() / 2];
        let p99_us = samples_us[(samples_us.len() * 99) / 100];
        assert!(
            p50_us < 500 && p99_us < 1_000,
            "Tier-1 ActionRiskPolicyEngine exceeded 1 ms budget: p50={p50_us}us, p99={p99_us}us"
        );
    }
}
