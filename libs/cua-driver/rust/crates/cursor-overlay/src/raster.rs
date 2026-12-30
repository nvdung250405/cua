// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Layer 2: one cursor drawn into one small tile.
//!
//! A tile covers the arrow, its click ripple and its label pill, never the
//! display. The hotspot sits on a whole device pixel, so a moving cursor keeps
//! the same pixels and a surface only has to move its window.

use std::sync::{Arc, OnceLock};

use cua_driver_contract::{
    OverlayShape, OverlayTone, MAX_OVERLAY_HUD_TEXT_CHARS, MAX_OVERLAY_LABEL_CHARS,
};
use fontdue::layout::{CoordinateSystem, Layout, LayoutSettings, TextStyle};
use tiny_skia::{
    Color, FillRule, LineCap, LineJoin, Paint, Path, PathBuilder, Pixmap, PremultipliedColorU8,
    Rect, Stroke, Transform,
};

use crate::SessionKey;

pub const MAX_SESSION_LABEL_CHARS: usize = 28;
pub const BADGE_MAX_WIDTH: f32 = 188.0;
pub const BADGE_HEIGHT: f32 = 24.0;
/// Horizontal centre of the label pill, right of the hotspot.
pub const BADGE_CENTER_X: f32 = 8.0;
/// Top of the label pill, below the hotspot.
pub const BADGE_TOP: f32 = 34.0;

const FONT_SIZE: f32 = 11.5;
const HUD_FONT_SIZE: f32 = 13.0;
const BADGE_PADDING: f32 = 10.0;
const ANNOTATION_PAD: f32 = 8.0;
const ANNOTATION_LABEL_GAP: f32 = 6.0;
const ANNOTATION_LABEL_HEIGHT: f32 = 22.0;
const ANNOTATION_LABEL_MAX_WIDTH: f32 = 280.0;
const MIN_ANNOTATION_SIDE: u32 = 16;
const MAX_ANNOTATION_SIDE: u32 = 2048;
const MIN_HUD_MAX_WIDTH: u32 = 120;
const MAX_HUD_MAX_WIDTH: u32 = 1200;
const MIN_REVIEW_HUD_WIDTH: u32 = 280;
const MAX_REVIEW_HUD_WIDTH: u32 = 640;
const REVIEW_BUTTON_MIN_WIDTH: f32 = 88.0;
const REVIEW_BUTTON_HEIGHT: f32 = 34.0;
const REVIEW_BUTTON_GAP: f32 = 14.0;
const MAX_TILE_PIXEL_DIM: u32 = 4096;
/// Room for the arrow and the widest ripple around the hotspot.
const REACH: f32 = 26.0;
const ARROW_BOTTOM: f32 = 32.0;
const RIPPLE_RADIUS: std::ops::Range<f32> = 6.0..24.0;
/// A display never enlarges the cursor more than this, whatever it reports.
const MAX_SCALE: f64 = 8.0;

const DEFAULT_CURSOR_FILL: [u8; 3] = [94, 192, 232];
const SESSION_CURSOR_FILLS: [[u8; 3]; 9] = [
    [178, 132, 255],
    [247, 132, 170],
    [96, 218, 174],
    [244, 178, 66],
    [76, 204, 224],
    [221, 113, 236],
    [232, 82, 98],
    [184, 220, 54],
    [80, 126, 236],
];

/// The stable colour of one session's cursor, so concurrent sessions are easy
/// to tell apart. The anonymous cursor is Cua blue.
pub fn session_fill(session: &str) -> [u8; 3] {
    if session.is_empty() || session == crate::DEFAULT_CURSOR_KEY {
        return DEFAULT_CURSOR_FILL;
    }
    // Numbered and lettered runs (`run-1`, `run-b`) take neighbouring colours.
    let suffix = session.rsplit(['-', '_', '.']).next().unwrap_or(session);
    let mut letters = suffix.chars();
    let index = match (suffix.parse::<usize>(), letters.next(), letters.next()) {
        (Ok(number), ..) if number > 0 => number - 1,
        (_, Some(letter), None) if letter.is_ascii_alphabetic() => {
            usize::from(letter.to_ascii_lowercase() as u8 - b'a')
        }
        _ => session.chars().fold(2_166_136_261_u32, |hash, letter| {
            (hash ^ letter as u32).wrapping_mul(16_777_619)
        }) as usize,
    };
    SESSION_CURSOR_FILLS[index % SESSION_CURSOR_FILLS.len()]
}

/// Everything that decides a tile's pixels. Equal looks have equal pixels.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Look {
    pub fill: [u8; 3],
    pub label: Option<String>,
    /// Ripple progress, `0..1`.
    pub ripple: Option<f32>,
    pub pressed: bool,
    pub alpha: f32,
    /// Device pixels per logical point.
    pub scale: f32,
}

/// Premultiplied RGBA pixels and where the hotspot is in them.
#[derive(Debug)]
pub(crate) struct Raster {
    pub width: u32,
    pub height: u32,
    pub hotspot: (i32, i32),
    pub pixels: Vec<u8>,
}

/// One cursor to show, in the platform's screen units.
#[derive(Debug, Clone)]
pub struct Tile {
    pub session: SessionKey,
    /// Top-left corner on the desktop.
    pub x: f64,
    pub y: f64,
    /// Size in device pixels; `scale` of them make one screen unit.
    pub width: u32,
    pub height: u32,
    pub scale: f64,
    /// Premultiplied RGBA rows, top first.
    pub pixels: Arc<Vec<u8>>,
    /// Changes exactly when `pixels` do.
    pub serial: u64,
    /// Stack directly above this window, or on top of the normal windows.
    pub pin: Option<u64>,
    /// For a compositor that draws the cursor itself.
    pub pose: Pose,
}

/// The cursor behind a [`Tile`].
#[derive(Debug, Clone, PartialEq)]
pub struct Pose {
    /// Where the hotspot is now.
    pub at: (f64, f64),
    /// Where the current glide ends.
    pub target: (f64, f64),
    pub fill: [u8; 3],
    pub label: Option<String>,
    /// Clicks so far.
    pub clicks: u64,
    /// Orders cursors by when they last acted.
    pub acted: u64,
}

impl Tile {
    /// Premultiplied BGRA, the byte order of every native surface.
    pub fn bgra(&self) -> Vec<u8> {
        let mut pixels = self.pixels.as_ref().clone();
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
        pixels
    }

    /// Top-left corner in whole device pixels, where one screen unit is one.
    pub fn origin(&self) -> (i32, i32) {
        (self.x.round() as i32, self.y.round() as i32)
    }
}

pub(crate) fn sane_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale.clamp(0.5, MAX_SCALE)
    } else {
        1.0
    }
}

/// High-contrast accent RGB for each semantic annotation tone.
pub(crate) fn tone_rgb(tone: OverlayTone) -> [u8; 3] {
    match tone {
        OverlayTone::Info => [56, 189, 248],
        OverlayTone::Focus => [129, 140, 248],
        OverlayTone::Warning => [251, 191, 36],
        OverlayTone::Danger => [248, 113, 113],
    }
}

/// Everything that decides an annotation tile's pixels. Equal looks have equal pixels.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AnnotationLook {
    pub shape: OverlayShape,
    pub tone: OverlayTone,
    pub width: u32,
    pub height: u32,
    pub label: Option<String>,
    pub scale: f32,
}

/// Everything that decides a HUD banner tile's pixels. Equal looks have equal pixels.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HudTextLook {
    pub text: String,
    pub max_width: u32,
    pub scale: f32,
}

/// Everything that decides a `ReviewPause` HUD tile's pixels.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ReviewHudLook {
    pub title: String,
    pub summary: String,
    pub remaining_secs: u64,
    pub tone: OverlayTone,
    pub confirm_label: String,
    pub reject_label: String,
    pub max_width: u32,
    pub scale: f32,
}

/// Rasterized `ReviewPause` HUD plus the logical-point button rectangles
/// relative to the tile's top-left corner.
#[derive(Debug)]
pub(crate) struct ReviewHudRaster {
    pub raster: Raster,
    pub confirm_rect_logical: [f64; 4],
    pub reject_rect_logical: [f64; 4],
}

/// Strip ANSI CSI/OSC escape sequences and non-whitespace control characters.
fn strip_ansi_and_controls(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for next in chars.by_ref() {
                        if ('@'..='~').contains(&next) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(next) = chars.next() {
                        if next == '\x07' {
                            break;
                        }
                        if next == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        if !ch.is_control() || ch.is_whitespace() {
            out.push(ch);
        }
    }
    out
}

/// Sanitize untrusted display text for overlay pills, annotation labels, and
/// HUD banners: strips ANSI escapes and control characters, collapses
/// whitespace, and truncates with `'…'` when exceeding `max_chars`.
pub fn sanitize_overlay_text(input: &str, max_chars: usize) -> Option<String> {
    if max_chars == 0 {
        return None;
    }
    let cleaned = strip_ansi_and_controls(input);
    let label = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if label.is_empty() {
        return None;
    }
    if label.chars().count() <= max_chars {
        return Some(label);
    }
    if max_chars == 1 {
        return Some("…".to_owned());
    }
    let kept: String = label.chars().take(max_chars - 1).collect();
    Some(format!("{kept}…"))
}

/// Convert an untrusted public session label into compact display text.
///
/// Only the painted text is shortened. The label and the session id that tools
/// report are never passed through here.
pub fn sanitize_session_label(input: &str) -> Option<String> {
    sanitize_overlay_text(input, MAX_SESSION_LABEL_CHARS)
}

fn font() -> Option<&'static fontdue::Font> {
    static FONT: OnceLock<Option<fontdue::Font>> = OnceLock::new();
    FONT.get_or_init(|| {
        let bytes: &[u8] = include_bytes!("../assets/Inter.ttf");
        fontdue::Font::from_bytes(bytes, fontdue::FontSettings::default()).ok()
    })
    .as_ref()
}

struct Label {
    layout: Layout,
    left: f32,
    width: f32,
}

/// Lay out `text`, shortened until it fits the widest pill.
fn lay_out(font: &fontdue::Font, text: &str, scale: f32) -> Option<Label> {
    let mut text = sanitize_session_label(text)?;
    loop {
        let mut layout = Layout::new(CoordinateSystem::PositiveYDown);
        layout.reset(&LayoutSettings::default());
        layout.append(&[font], &TextStyle::new(&text, FONT_SIZE * scale, 0));
        let (left, right) = layout
            .glyphs()
            .iter()
            .filter(|glyph| glyph.width > 0)
            .fold((f32::MAX, f32::MIN), |(left, right), glyph| {
                (left.min(glyph.x), right.max(glyph.x + glyph.width as f32))
            });
        let width = right - left;
        if width <= 0.0 {
            return None;
        }
        if width <= (BADGE_MAX_WIDTH - 2.0 * BADGE_PADDING) * scale {
            return Some(Label {
                layout,
                left,
                width,
            });
        }
        let kept: String = text.trim_end_matches('…').to_owned();
        text = format!("{}…", &kept[..kept.char_indices().next_back()?.0]);
    }
}

fn solid([r, g, b]: [u8; 3], alpha: f32) -> Paint<'static> {
    let mut paint = Paint {
        anti_alias: true,
        ..Paint::default()
    };
    paint.set_color(Color::from_rgba8(r, g, b, (alpha * 255.0).round() as u8));
    paint
}

/// The Cua dart, with its tip on the origin and its left edge upright.
fn arrow() -> Option<Path> {
    let mut path = PathBuilder::new();
    path.move_to(0.0, 0.0);
    path.cubic_to(-7.0, -2.0, -13.0, 3.0, -12.0, 11.0);
    path.line_to(9.0, 68.0);
    path.cubic_to(12.0, 76.0, 18.0, 76.0, 22.0, 69.0);
    path.line_to(31.0, 49.0);
    path.cubic_to(33.0, 45.0, 36.0, 42.0, 40.0, 40.0);
    path.line_to(53.0, 33.0);
    path.cubic_to(60.0, 29.0, 59.0, 23.0, 52.0, 20.0);
    path.close();
    path.finish()?.transform(Transform::from_rotate(20.0))
}

/// 42 points of artwork drawn on a 128 unit canvas.
const ARROW_SCALE: f32 = 42.0 / 128.0;

fn pill(rect: Rect) -> Option<Path> {
    const K: f32 = 0.552_284_8;
    let (left, top, right, bottom) = (rect.left(), rect.top(), rect.right(), rect.bottom());
    let radius = rect.height() / 2.0;
    let (near, middle) = (radius * (1.0 - K), top + radius);
    let mut path = PathBuilder::new();
    path.move_to(left + radius, top);
    path.line_to(right - radius, top);
    path.cubic_to(right - near, top, right, top + near, right, middle);
    path.cubic_to(
        right,
        bottom - near,
        right - near,
        bottom,
        right - radius,
        bottom,
    );
    path.line_to(left + radius, bottom);
    path.cubic_to(left + near, bottom, left, bottom - near, left, middle);
    path.cubic_to(left, top + near, left + near, top, left + radius, top);
    path.close();
    path.finish()
}

/// Mix `amount` of `tint` into `base`.
fn mix(base: [u8; 3], tint: [u8; 3], amount: f32) -> [u8; 3] {
    std::array::from_fn(|i| {
        (f32::from(base[i]) * (1.0 - amount) + f32::from(tint[i]) * amount).round() as u8
    })
}

pub(crate) fn rasterize(look: &Look) -> Option<Raster> {
    let scale = look.scale;
    let label = look
        .label
        .as_deref()
        .and_then(|text| Some((font()?, lay_out(font()?, text, scale)?)));
    let badge_width = label
        .as_ref()
        .map(|(_, label)| (label.width + 2.0 * BADGE_PADDING * scale).max(BADGE_HEIGHT * scale));

    let half = badge_width.map_or(0.0, |width| width / 2.0 + 2.0 * scale);
    let left = (REACH * scale).max(half - BADGE_CENTER_X * scale).ceil();
    let right = (REACH * scale).max(half + BADGE_CENTER_X * scale).ceil();
    let top = (REACH * scale).ceil();
    let bottom = if label.is_some() {
        BADGE_TOP + BADGE_HEIGHT + 2.0
    } else {
        ARROW_BOTTOM
    };
    let bottom = (bottom * scale).ceil();
    let (width, height) = ((left + right) as u32, (top + bottom) as u32);
    let mut pixmap = Pixmap::new(width, height)?;
    let points = Transform::from_scale(scale, scale).post_translate(left, top);

    if let Some(progress) = look.ripple {
        let progress = progress.clamp(0.0, 1.0);
        let radius = RIPPLE_RADIUS.start
            + (RIPPLE_RADIUS.end - RIPPLE_RADIUS.start)
                * crate::state::ease_out(progress.into()) as f32;
        let ring = PathBuilder::from_circle(0.0, 0.0, radius)?;
        let fade = 1.0 - progress;
        pixmap.fill_path(
            &ring,
            &solid(look.fill, 0.22 * fade),
            FillRule::Winding,
            points,
            None,
        );
        let stroke = Stroke {
            width: 2.0,
            ..Stroke::default()
        };
        pixmap.stroke_path(&ring, &solid(look.fill, 0.9 * fade), &stroke, points, None);
    }
    if look.pressed {
        let disc = PathBuilder::from_circle(0.0, 0.0, 12.0)?;
        pixmap.fill_path(
            &disc,
            &solid(look.fill, 0.35),
            FillRule::Winding,
            points,
            None,
        );
    }

    let arrow = arrow()?;
    let canvas = points.pre_scale(ARROW_SCALE, ARROW_SCALE);
    let mut stroke = Stroke {
        width: 8.0,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    // A faint dark edge keeps the white outline readable on white.
    pixmap.stroke_path(&arrow, &solid([0, 0, 0], 0.28), &stroke, canvas, None);
    pixmap.fill_path(
        &arrow,
        &solid(look.fill, 1.0),
        FillRule::Winding,
        canvas,
        None,
    );
    stroke.width = 5.0;
    pixmap.stroke_path(&arrow, &solid([255; 3], 1.0), &stroke, canvas, None);

    if let (Some((font, label)), Some(badge_width)) = (&label, badge_width) {
        let badge_left = left + BADGE_CENTER_X * scale - badge_width / 2.0;
        let rect = Rect::from_xywh(
            badge_left,
            top + BADGE_TOP * scale,
            badge_width,
            BADGE_HEIGHT * scale,
        )?;
        let outline = pill(rect)?;
        let body = solid(mix([20, 28, 36], look.fill, 0.38), 0.95);
        pixmap.fill_path(
            &outline,
            &body,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        let rim = Stroke {
            width: scale,
            ..Stroke::default()
        };
        let light = solid(mix([255; 3], look.fill, 0.55), 0.8);
        pixmap.stroke_path(&outline, &light, &rim, Transform::identity(), None);

        let capital = font.metrics('H', FONT_SIZE * scale);
        let baseline = rect.top() + (rect.height() + capital.height as f32) / 2.0;
        let line = label
            .layout
            .lines()
            .and_then(|lines| lines.first().map(|line| line.baseline_y));
        let text_x = badge_left + (badge_width - label.width) / 2.0 - label.left;
        let text_y = baseline - line.unwrap_or_default();
        for glyph in label.layout.glyphs() {
            let (metrics, coverage) = font.rasterize_config(glyph.key);
            let x = (text_x + glyph.x).round() as i32;
            let y = (text_y + glyph.y).round() as i32;
            blend_white(&mut pixmap, (x, y), metrics.width, &coverage);
        }
    }

    if look.alpha < 1.0 {
        let alpha = (look.alpha.max(0.0) * 256.0) as u16;
        for channel in pixmap.data_mut() {
            *channel = ((u16::from(*channel) * alpha) >> 8) as u8;
        }
    }
    Some(Raster {
        width,
        height,
        hotspot: (left as i32, top as i32),
        pixels: pixmap.take(),
    })
}

fn rounded_rect(rect: Rect, radius: f32) -> Option<Path> {
    const K: f32 = 0.552_284_8;
    let r = radius.clamp(0.0, (rect.width() / 2.0).min(rect.height() / 2.0));
    let (left, top, right, bottom) = (rect.left(), rect.top(), rect.right(), rect.bottom());
    let c = r * (1.0 - K);
    let mut path = PathBuilder::new();
    path.move_to(left + r, top);
    path.line_to(right - r, top);
    path.cubic_to(right - c, top, right, top + c, right, top + r);
    path.line_to(right, bottom - r);
    path.cubic_to(right, bottom - c, right - c, bottom, right - r, bottom);
    path.line_to(left + r, bottom);
    path.cubic_to(left + c, bottom, left, bottom - c, left, bottom - r);
    path.line_to(left, top + r);
    path.cubic_to(left, top + c, left + c, top, left + r, top);
    path.close();
    path.finish()
}

fn ellipse(rect: Rect) -> Option<Path> {
    const K: f32 = 0.552_284_8;
    let cx = (rect.left() + rect.right()) / 2.0;
    let cy = (rect.top() + rect.bottom()) / 2.0;
    let rx = rect.width() / 2.0;
    let ry = rect.height() / 2.0;
    let kx = rx * K;
    let ky = ry * K;
    let mut path = PathBuilder::new();
    path.move_to(cx, rect.top());
    path.cubic_to(cx + kx, rect.top(), rect.right(), cy - ky, rect.right(), cy);
    path.cubic_to(
        rect.right(),
        cy + ky,
        cx + kx,
        rect.bottom(),
        cx,
        rect.bottom(),
    );
    path.cubic_to(cx - kx, rect.bottom(), rect.left(), cy + ky, rect.left(), cy);
    path.cubic_to(rect.left(), cy - ky, cx - kx, rect.top(), cx, rect.top());
    path.close();
    path.finish()
}

/// Lay out a single-line annotation label shortened to fit `max_px`.
fn lay_out_annotation_label(
    font: &fontdue::Font,
    text: &str,
    scale: f32,
    max_px: f32,
) -> Option<Label> {
    let mut text = sanitize_overlay_text(text, MAX_OVERLAY_LABEL_CHARS)?;
    let font_size = FONT_SIZE * scale;
    let usable_max = max_px.max(32.0 * scale);
    loop {
        let mut layout = Layout::new(CoordinateSystem::PositiveYDown);
        layout.reset(&LayoutSettings::default());
        layout.append(&[font], &TextStyle::new(&text, font_size, 0));
        let (left, right) = layout
            .glyphs()
            .iter()
            .filter(|glyph| glyph.width > 0)
            .fold((f32::MAX, f32::MIN), |(left, right), glyph| {
                (left.min(glyph.x), right.max(glyph.x + glyph.width as f32))
            });
        let width = right - left;
        if width <= 0.0 {
            return None;
        }
        if width <= usable_max {
            return Some(Label {
                layout,
                left,
                width,
            });
        }
        let kept = text.trim_end_matches('…');
        let cut = kept.char_indices().next_back()?.0;
        if cut == 0 {
            return None;
        }
        text = format!("{}…", &kept[..cut]);
    }
}

fn clamp_tile_dim(px: f32) -> u32 {
    if !px.is_finite() || px < 1.0 {
        return 1;
    }
    (px.ceil() as u32).clamp(1, MAX_TILE_PIXEL_DIM)
}

/// Render an annotation shape (`Box`, `Circle`, `Arrow`, or `Highlight`) and
/// optional label pill into a premultiplied RGBA [`Raster`].
///
/// The raster's `hotspot` marks the target rectangle's top-left corner in
/// device pixels so the host can place the shape cleanly over the target
/// without shifting when a label pill is present. Never panics on extreme
/// sizes or invalid scales.
pub(crate) fn rasterize_annotation(look: &AnnotationLook) -> Raster {
    let scale = sane_scale(f64::from(look.scale)).min(4.0) as f32;
    let logical_w = look.width.clamp(MIN_ANNOTATION_SIDE, MAX_ANNOTATION_SIDE) as f32;
    let logical_h = look.height.clamp(MIN_ANNOTATION_SIDE, MAX_ANNOTATION_SIDE) as f32;
    let pad = (ANNOTATION_PAD * scale).ceil();
    let max_box_px = (MAX_TILE_PIXEL_DIM as f32 - 2.0 * pad).max(16.0);
    let box_w = (logical_w * scale).clamp(16.0, max_box_px);
    let box_h = (logical_h * scale).clamp(16.0, max_box_px);

    let max_label_inner = (ANNOTATION_LABEL_MAX_WIDTH.max(logical_w) - 2.0 * BADGE_PADDING) * scale;
    let label = look.label.as_deref().and_then(|raw| {
        let f = font()?;
        let laid = lay_out_annotation_label(f, raw, scale, max_label_inner)?;
        Some((f, laid))
    });
    let label_h = ANNOTATION_LABEL_HEIGHT * scale;
    let label_gap = ANNOTATION_LABEL_GAP * scale;
    let label_pill_w = label
        .as_ref()
        .map(|(_, laid)| (laid.width + 2.0 * BADGE_PADDING * scale).max(label_h));

    let extra_top = if label.is_some() {
        (label_h + label_gap).ceil()
    } else {
        0.0
    };
    let content_w = label_pill_w.map_or(box_w, |pill_w| box_w.max(pill_w));
    let width = clamp_tile_dim(content_w + 2.0 * pad);
    let height = clamp_tile_dim(box_h + 2.0 * pad + extra_top);

    let Some(mut pixmap) = Pixmap::new(width, height) else {
        return Raster {
            width: 1,
            height: 1,
            hotspot: (0, 0),
            pixels: vec![0, 0, 0, 0],
        };
    };

    let box_left = pad;
    let box_top = pad + extra_top;
    let rgb = tone_rgb(look.tone);
    let draw_w = (width as f32 - box_left - pad).clamp(1.0, box_w);
    let draw_h = (height as f32 - box_top - pad).clamp(1.0, box_h);

    if let Some(target_rect) = Rect::from_xywh(box_left, box_top, draw_w, draw_h) {
        let halo_stroke = Stroke {
            width: 4.5 * scale,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        let main_stroke = Stroke {
            width: 2.5 * scale,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        match look.shape {
            OverlayShape::Box => {
                let radius = (8.0 * scale).min(draw_w / 4.0).min(draw_h / 4.0);
                if let Some(path) = rounded_rect(target_rect, radius) {
                    pixmap.fill_path(
                        &path,
                        &solid(rgb, 0.14),
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                    pixmap.stroke_path(
                        &path,
                        &solid([0, 0, 0], 0.36),
                        &halo_stroke,
                        Transform::identity(),
                        None,
                    );
                    pixmap.stroke_path(
                        &path,
                        &solid(rgb, 0.96),
                        &main_stroke,
                        Transform::identity(),
                        None,
                    );
                }
            }
            OverlayShape::Circle => {
                if let Some(path) = ellipse(target_rect) {
                    pixmap.fill_path(
                        &path,
                        &solid(rgb, 0.14),
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                    pixmap.stroke_path(
                        &path,
                        &solid([0, 0, 0], 0.36),
                        &halo_stroke,
                        Transform::identity(),
                        None,
                    );
                    pixmap.stroke_path(
                        &path,
                        &solid(rgb, 0.96),
                        &main_stroke,
                        Transform::identity(),
                        None,
                    );
                }
            }
            OverlayShape::Highlight => {
                let radius = (6.0 * scale).min(draw_w / 4.0).min(draw_h / 4.0);
                if let Some(path) = rounded_rect(target_rect, radius) {
                    pixmap.fill_path(
                        &path,
                        &solid(rgb, 0.30),
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                    let thin = Stroke {
                        width: 1.5 * scale,
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(
                        &path,
                        &solid(rgb, 0.92),
                        &thin,
                        Transform::identity(),
                        None,
                    );
                }
            }
            OverlayShape::Arrow => {
                // Draw a crisp target dot at the target center plus an arrow pointing to it.
                let cx = box_left + draw_w / 2.0;
                let cy = box_top + draw_h / 2.0;
                let max_dot = (draw_w / 4.0).min(draw_h / 4.0).max(2.0);
                let dot_r = (5.0 * scale).clamp(2.0, max_dot);
                if let Some(dot) = PathBuilder::from_circle(cx, cy, dot_r) {
                    pixmap.fill_path(
                        &dot,
                        &solid(rgb, 0.28),
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                    pixmap.stroke_path(
                        &dot,
                        &solid(rgb, 0.95),
                        &Stroke {
                            width: 2.0 * scale,
                            ..Stroke::default()
                        },
                        Transform::identity(),
                        None,
                    );
                }
                let tail_x = (box_left + 2.0 * scale).min(cx - 4.0 * scale);
                let tail_y = (box_top + 2.0 * scale).min(cy - 4.0 * scale);
                let dx = cx - tail_x;
                let dy = cy - tail_y;
                let len = dx.hypot(dy).max(1.0);
                let ux = dx / len;
                let uy = dy / len;
                let tip_x = cx - ux * (dot_r + 1.0 * scale);
                let tip_y = cy - uy * (dot_r + 1.0 * scale);
                let max_head = (len * 0.65).max(5.0);
                let head_len = (12.0 * scale).clamp(5.0, max_head);
                let head_half = head_len * 0.52;
                let base_x = tip_x - ux * head_len;
                let base_y = tip_y - uy * head_len;
                let px = -uy;
                let py = ux;

                let mut shaft = PathBuilder::new();
                shaft.move_to(tail_x, tail_y);
                shaft.line_to(base_x, base_y);
                if let Some(shaft_path) = shaft.finish() {
                    pixmap.stroke_path(
                        &shaft_path,
                        &solid([0, 0, 0], 0.40),
                        &Stroke {
                            width: 5.5 * scale,
                            line_cap: LineCap::Round,
                            ..Stroke::default()
                        },
                        Transform::identity(),
                        None,
                    );
                    pixmap.stroke_path(
                        &shaft_path,
                        &solid(rgb, 0.98),
                        &Stroke {
                            width: 3.0 * scale,
                            line_cap: LineCap::Round,
                            ..Stroke::default()
                        },
                        Transform::identity(),
                        None,
                    );
                }

                let mut head = PathBuilder::new();
                head.move_to(tip_x, tip_y);
                head.line_to(base_x + px * head_half, base_y + py * head_half);
                head.line_to(base_x - px * head_half, base_y - py * head_half);
                head.close();
                if let Some(head_path) = head.finish() {
                    pixmap.stroke_path(
                        &head_path,
                        &solid([0, 0, 0], 0.40),
                        &Stroke {
                            width: 2.5 * scale,
                            line_join: LineJoin::Round,
                            ..Stroke::default()
                        },
                        Transform::identity(),
                        None,
                    );
                    pixmap.fill_path(
                        &head_path,
                        &solid(rgb, 0.98),
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                    pixmap.stroke_path(
                        &head_path,
                        &solid([255, 255, 255], 0.85),
                        &Stroke {
                            width: 1.0 * scale,
                            line_join: LineJoin::Round,
                            ..Stroke::default()
                        },
                        Transform::identity(),
                        None,
                    );
                }
            }
        }
    }

    if let (Some((font, laid)), Some(pill_w)) = (&label, label_pill_w) {
        let clamped_w = pill_w.min((width as f32 - 2.0 * pad).max(label_h));
        if let Some(pill_rect) = Rect::from_xywh(box_left, pad, clamped_w, label_h) {
            if let Some(outline) = pill(pill_rect) {
                let body = solid(mix([18, 24, 34], rgb, 0.30), 0.94);
                pixmap.fill_path(
                    &outline,
                    &body,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
                let rim = Stroke {
                    width: scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(
                    &outline,
                    &solid(mix([255; 3], rgb, 0.45), 0.88),
                    &rim,
                    Transform::identity(),
                    None,
                );

                let capital = font.metrics('H', FONT_SIZE * scale);
                let baseline = pill_rect.top() + (pill_rect.height() + capital.height as f32) / 2.0;
                let line = laid
                    .layout
                    .lines()
                    .and_then(|lines| lines.first().map(|line| line.baseline_y));
                let text_x = box_left + (clamped_w - laid.width) / 2.0 - laid.left;
                let text_y = baseline - line.unwrap_or_default();
                for glyph in laid.layout.glyphs() {
                    let (metrics, coverage) = font.rasterize_config(glyph.key);
                    let gx = (text_x + glyph.x).round() as i32;
                    let gy = (text_y + glyph.y).round() as i32;
                    blend_white(&mut pixmap, (gx, gy), metrics.width, &coverage);
                }
            }
        }
    }

    Raster {
        width,
        height,
        hotspot: (box_left as i32, box_top as i32),
        pixels: pixmap.take(),
    }
}

/// Render a wrapped click-through HUD banner into a premultiplied RGBA
/// [`Raster`]. Never panics on empty, long, or Unicode input.
pub(crate) fn rasterize_hud_text(look: &HudTextLook) -> Raster {
    let scale = sane_scale(f64::from(look.scale)).min(4.0) as f32;
    let max_width = look.max_width.clamp(MIN_HUD_MAX_WIDTH, MAX_HUD_MAX_WIDTH) as f32;
    let pad_x = 16.0 * scale;
    let pad_y = 11.0 * scale;
    let outer_margin = 3.0 * scale;
    let inner_max_w = ((max_width * scale) - 2.0 * (pad_x + outer_margin)).max(64.0 * scale);

    let sanitized = sanitize_overlay_text(&look.text, MAX_OVERLAY_HUD_TEXT_CHARS);
    let mut layout = Layout::new(CoordinateSystem::PositiveYDown);
    let mut text_bounds: Option<(f32, f32, f32, f32)> = None;

    if let (Some(font), Some(text)) = (font(), sanitized.as_deref()) {
        layout.reset(&LayoutSettings {
            max_width: Some(inner_max_w),
            line_height: 1.25,
            ..LayoutSettings::default()
        });
        layout.append(&[font], &TextStyle::new(text, HUD_FONT_SIZE * scale, 0));

        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;
        for glyph in layout.glyphs() {
            if glyph.width > 0 && glyph.height > 0 {
                min_x = min_x.min(glyph.x);
                min_y = min_y.min(glyph.y);
                max_x = max_x.max(glyph.x + glyph.width as f32);
                max_y = max_y.max(glyph.y + glyph.height as f32);
            }
        }
        if max_x > min_x && max_y > min_y {
            text_bounds = Some((min_x, min_y, max_x - min_x, max_y - min_y));
        }
    }

    let (content_w, content_h) = match text_bounds {
        Some((_, _, tw, th)) => (tw.min(inner_max_w), th),
        None => (64.0 * scale, HUD_FONT_SIZE * scale),
    };
    let box_w = (content_w + 2.0 * pad_x).max(80.0 * scale);
    let box_h = (content_h + 2.0 * pad_y).max(34.0 * scale);
    let width = clamp_tile_dim(box_w + 2.0 * outer_margin);
    let height = clamp_tile_dim(box_h + 2.0 * outer_margin);

    let Some(mut pixmap) = Pixmap::new(width, height) else {
        return Raster {
            width: 1,
            height: 1,
            hotspot: (0, 0),
            pixels: vec![0, 0, 0, 0],
        };
    };

    let draw_w = (width as f32 - 2.0 * outer_margin).max(1.0);
    let draw_h = (height as f32 - 2.0 * outer_margin).max(1.0);
    if let Some(banner_rect) = Rect::from_xywh(outer_margin, outer_margin, draw_w, draw_h) {
        let radius = (10.0 * scale).min(draw_h / 2.0);
        if let Some(outline) = rounded_rect(banner_rect, radius) {
            pixmap.fill_path(
                &outline,
                &solid([15, 23, 42], 0.92),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            pixmap.stroke_path(
                &outline,
                &solid([148, 163, 184], 0.85),
                &Stroke {
                    width: 1.5 * scale,
                    ..Stroke::default()
                },
                Transform::identity(),
                None,
            );
        }
    }

    if let (Some(font), Some((min_x, min_y, _, _))) = (font(), text_bounds) {
        let origin_x = outer_margin + pad_x - min_x;
        let origin_y = outer_margin + pad_y - min_y;
        for glyph in layout.glyphs() {
            if glyph.width == 0 || glyph.height == 0 {
                continue;
            }
            let (metrics, coverage) = font.rasterize_config(glyph.key);
            let gx = (origin_x + glyph.x).round() as i32;
            let gy = (origin_y + glyph.y).round() as i32;
            blend_white(&mut pixmap, (gx, gy), metrics.width, &coverage);
        }
    }

    Raster {
        width,
        height,
        hotspot: (0, 0),
        pixels: pixmap.take(),
    }
}

fn measure_layout_bounds(layout: &Layout) -> Option<(f32, f32, f32, f32)> {
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    for glyph in layout.glyphs() {
        if glyph.width > 0 && glyph.height > 0 {
            min_x = min_x.min(glyph.x);
            min_y = min_y.min(glyph.y);
            max_x = max_x.max(glyph.x + glyph.width as f32);
            max_y = max_y.max(glyph.y + glyph.height as f32);
        }
    }
    if max_x > min_x && max_y > min_y {
        Some((min_x, min_y, max_x - min_x, max_y - min_y))
    } else {
        None
    }
}

fn draw_layout_white(
    pixmap: &mut Pixmap,
    font: &fontdue::Font,
    layout: &Layout,
    origin_x: f32,
    origin_y: f32,
) {
    for glyph in layout.glyphs() {
        if glyph.width == 0 || glyph.height == 0 {
            continue;
        }
        let (metrics, coverage) = font.rasterize_config(glyph.key);
        let gx = (origin_x + glyph.x).round() as i32;
        let gy = (origin_y + glyph.y).round() as i32;
        blend_white(pixmap, (gx, gy), metrics.width, &coverage);
    }
}

fn layout_single_line(
    font: &fontdue::Font,
    text: &str,
    font_size: f32,
    max_width_px: f32,
) -> Option<(Layout, f32, f32, f32, f32)> {
    let mut candidate = text.to_owned();
    let usable = max_width_px.max(24.0);
    loop {
        let mut layout = Layout::new(CoordinateSystem::PositiveYDown);
        layout.reset(&LayoutSettings::default());
        layout.append(&[font], &TextStyle::new(&candidate, font_size, 0));
        let (min_x, min_y, w, h) = measure_layout_bounds(&layout)?;
        if w <= usable {
            return Some((layout, min_x, min_y, w, h));
        }
        let kept = candidate.trim_end_matches('…');
        let cut = kept.char_indices().next_back()?.0;
        if cut == 0 {
            return Some((layout, min_x, min_y, w.min(usable), h));
        }
        candidate = format!("{}…", &kept[..cut]);
    }
}

/// Render a high-contrast WCAG 2.2 AA `ReviewPause` confirmation card with
/// non-overlapping Confirm and Reject buttons (`>= 88 x 32` pt, gap `>= 12` pt)
/// and return exact logical-point button rectangles relative to the tile origin.
pub(crate) fn rasterize_review_hud(look: &ReviewHudLook) -> ReviewHudRaster {
    let scale = sane_scale(f64::from(look.scale)).min(4.0) as f32;
    let max_card_w = look
        .max_width
        .clamp(MIN_REVIEW_HUD_WIDTH, MAX_REVIEW_HUD_WIDTH) as f32;

    let outer_margin = 3.0_f32;
    let pad_x = 16.0_f32;
    let pad_y = 14.0_f32;
    let header_h = 24.0_f32;
    let row_gap = 10.0_f32;
    let buttons_top_gap = 14.0_f32;
    let countdown_pill_h = 22.0_f32;
    let countdown_pad_x = 8.0_f32;

    let card_w = max_card_w.clamp(MIN_REVIEW_HUD_WIDTH as f32, MAX_REVIEW_HUD_WIDTH as f32);
    let inner_w = (card_w - 2.0 * pad_x).max(2.0 * REVIEW_BUTTON_MIN_WIDTH + REVIEW_BUTTON_GAP);
    let inner_w_px = inner_w * scale;

    let countdown_text = format!("{}s", look.remaining_secs);
    let title_text = sanitize_overlay_text(&look.title, crate::review_hud::MAX_REVIEW_TITLE_CHARS)
        .unwrap_or_else(|| "Review Required".to_owned());
    let summary_text =
        sanitize_overlay_text(&look.summary, crate::review_hud::MAX_REVIEW_SUMMARY_CHARS)
            .unwrap_or_else(|| "Confirm before continuing".to_owned());
    let confirm_text = sanitize_overlay_text(
        &look.confirm_label,
        crate::review_hud::MAX_REVIEW_BUTTON_LABEL_CHARS,
    )
    .unwrap_or_else(|| crate::review_hud::DEFAULT_REVIEW_CONFIRM_LABEL.to_owned());
    let reject_text = sanitize_overlay_text(
        &look.reject_label,
        crate::review_hud::MAX_REVIEW_BUTTON_LABEL_CHARS,
    )
    .unwrap_or_else(|| crate::review_hud::DEFAULT_REVIEW_REJECT_LABEL.to_owned());

    let countdown_laid = font().and_then(|f| {
        layout_single_line(f, &countdown_text, 11.5 * scale, 72.0 * scale)
    });
    let countdown_pill_w = countdown_laid
        .as_ref()
        .map_or(40.0, |(_, _, _, w, _)| (*w / scale + 2.0 * countdown_pad_x).max(38.0));

    let title_max_px = ((inner_w - countdown_pill_w - 10.0).max(80.0)) * scale;
    let title_laid =
        font().and_then(|f| layout_single_line(f, &title_text, 13.5 * scale, title_max_px));

    let mut summary_layout = Layout::new(CoordinateSystem::PositiveYDown);
    let mut summary_bounds: Option<(f32, f32, f32, f32)> = None;
    if let Some(f) = font() {
        summary_layout.reset(&LayoutSettings {
            max_width: Some(inner_w_px),
            line_height: 1.28,
            ..LayoutSettings::default()
        });
        summary_layout.append(&[f], &TextStyle::new(&summary_text, 12.5 * scale, 0));
        summary_bounds = measure_layout_bounds(&summary_layout);
    }
    let summary_h_logical = summary_bounds
        .map_or(18.0, |(_, _, _, h)| (h / scale).max(18.0))
        .min(220.0);

    let max_btn_w = ((inner_w - REVIEW_BUTTON_GAP) / 2.0).max(REVIEW_BUTTON_MIN_WIDTH);
    let btn_text_max_px = (max_btn_w - 20.0).max(40.0) * scale;
    let confirm_laid =
        font().and_then(|f| layout_single_line(f, &confirm_text, 12.5 * scale, btn_text_max_px));
    let reject_laid =
        font().and_then(|f| layout_single_line(f, &reject_text, 12.5 * scale, btn_text_max_px));

    let confirm_w = confirm_laid
        .as_ref()
        .map_or(REVIEW_BUTTON_MIN_WIDTH, |(_, _, _, w, _)| {
            (*w / scale + 24.0).clamp(REVIEW_BUTTON_MIN_WIDTH, max_btn_w)
        });
    let reject_w = reject_laid
        .as_ref()
        .map_or(REVIEW_BUTTON_MIN_WIDTH, |(_, _, _, w, _)| {
            (*w / scale + 24.0).clamp(REVIEW_BUTTON_MIN_WIDTH, max_btn_w)
        });

    let header_y = outer_margin + pad_y;
    let summary_y = header_y + header_h + row_gap;
    let buttons_y = summary_y + summary_h_logical + buttons_top_gap;
    let card_h = (buttons_y - outer_margin) + REVIEW_BUTTON_HEIGHT + pad_y;

    let width = clamp_tile_dim((card_w + 2.0 * outer_margin) * scale);
    let height = clamp_tile_dim((card_h + 2.0 * outer_margin) * scale);

    let confirm_x = outer_margin + pad_x;
    let reject_x = confirm_x + confirm_w + REVIEW_BUTTON_GAP;

    let confirm_rect_logical = [
        f64::from(confirm_x),
        f64::from(buttons_y),
        f64::from(confirm_w),
        f64::from(REVIEW_BUTTON_HEIGHT),
    ];
    let reject_rect_logical = [
        f64::from(reject_x),
        f64::from(buttons_y),
        f64::from(reject_w),
        f64::from(REVIEW_BUTTON_HEIGHT),
    ];

    let Some(mut pixmap) = Pixmap::new(width, height) else {
        return ReviewHudRaster {
            raster: Raster {
                width: 1,
                height: 1,
                hotspot: (0, 0),
                pixels: vec![0, 0, 0, 0],
            },
            confirm_rect_logical,
            reject_rect_logical,
        };
    };

    let accent = tone_rgb(look.tone);
    let draw_w = (width as f32 - 2.0 * outer_margin * scale).max(1.0);
    let draw_h = (height as f32 - 2.0 * outer_margin * scale).max(1.0);
    if let Some(card_rect) =
        Rect::from_xywh(outer_margin * scale, outer_margin * scale, draw_w, draw_h)
    {
        if let Some(outline) = rounded_rect(card_rect, 10.0 * scale) {
            // Deep charcoal background (#141820) for WCAG 2.2 AA contrast (> 15:1 with white text).
            pixmap.fill_path(
                &outline,
                &solid([20, 24, 32], 0.96),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            pixmap.stroke_path(
                &outline,
                &solid(accent, 0.92),
                &Stroke {
                    width: 2.0 * scale,
                    ..Stroke::default()
                },
                Transform::identity(),
                None,
            );
        }
    }

    // Countdown pill at the top-right corner of the card header.
    let pill_left = (outer_margin + card_w - pad_x - countdown_pill_w) * scale;
    let pill_top = header_y * scale;
    if let Some(pill_rect) = Rect::from_xywh(
        pill_left,
        pill_top,
        countdown_pill_w * scale,
        countdown_pill_h * scale,
    ) {
        if let Some(outline) = pill(pill_rect) {
            pixmap.fill_path(
                &outline,
                &solid([36, 44, 58], 0.98),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            pixmap.stroke_path(
                &outline,
                &solid(accent, 0.85),
                &Stroke {
                    width: 1.2 * scale,
                    ..Stroke::default()
                },
                Transform::identity(),
                None,
            );
        }
    }

    // Confirm button: deep emerald (#167648, > 5.5:1 contrast against white label).
    if let Some(rect) = Rect::from_xywh(
        confirm_x * scale,
        buttons_y * scale,
        confirm_w * scale,
        REVIEW_BUTTON_HEIGHT * scale,
    ) {
        if let Some(outline) = rounded_rect(rect, 6.0 * scale) {
            pixmap.fill_path(
                &outline,
                &solid([22, 118, 72], 1.0),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            pixmap.stroke_path(
                &outline,
                &solid([74, 222, 128], 0.72),
                &Stroke {
                    width: 1.2 * scale,
                    ..Stroke::default()
                },
                Transform::identity(),
                None,
            );
        }
    }

    // Reject button: high-contrast neutral slate (#334155, > 10:1 contrast against white label).
    if let Some(rect) = Rect::from_xywh(
        reject_x * scale,
        buttons_y * scale,
        reject_w * scale,
        REVIEW_BUTTON_HEIGHT * scale,
    ) {
        if let Some(outline) = rounded_rect(rect, 6.0 * scale) {
            pixmap.fill_path(
                &outline,
                &solid([51, 65, 85], 1.0),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            pixmap.stroke_path(
                &outline,
                &solid([148, 163, 184], 0.90),
                &Stroke {
                    width: 1.2 * scale,
                    ..Stroke::default()
                },
                Transform::identity(),
                None,
            );
        }
    }

    if let Some(f) = font() {
        if let Some((ref layout, min_x, min_y, _, h)) = title_laid {
            let ox = (outer_margin + pad_x) * scale - min_x;
            let oy = header_y * scale + ((header_h * scale - h) / 2.0).max(0.0) - min_y;
            draw_layout_white(&mut pixmap, f, layout, ox, oy);
        }
        if let Some((ref layout, min_x, min_y, w, h)) = countdown_laid {
            let ox = pill_left + ((countdown_pill_w * scale - w) / 2.0).max(0.0) - min_x;
            let oy = pill_top + ((countdown_pill_h * scale - h) / 2.0).max(0.0) - min_y;
            draw_layout_white(&mut pixmap, f, layout, ox, oy);
        }
        if let Some((min_x, min_y, _, _)) = summary_bounds {
            let ox = (outer_margin + pad_x) * scale - min_x;
            let oy = summary_y * scale - min_y;
            draw_layout_white(&mut pixmap, f, &summary_layout, ox, oy);
        }
        if let Some((ref layout, min_x, min_y, w, h)) = confirm_laid {
            let ox = confirm_x * scale + ((confirm_w * scale - w) / 2.0).max(0.0) - min_x;
            let oy =
                buttons_y * scale + ((REVIEW_BUTTON_HEIGHT * scale - h) / 2.0).max(0.0) - min_y;
            draw_layout_white(&mut pixmap, f, layout, ox, oy);
        }
        if let Some((ref layout, min_x, min_y, w, h)) = reject_laid {
            let ox = reject_x * scale + ((reject_w * scale - w) / 2.0).max(0.0) - min_x;
            let oy =
                buttons_y * scale + ((REVIEW_BUTTON_HEIGHT * scale - h) / 2.0).max(0.0) - min_y;
            draw_layout_white(&mut pixmap, f, layout, ox, oy);
        }
    }

    ReviewHudRaster {
        raster: Raster {
            width,
            height,
            hotspot: (0, 0),
            pixels: pixmap.take(),
        },
        confirm_rect_logical,
        reject_rect_logical,
    }
}

/// Draw a glyph's coverage in white over the pixmap.
fn blend_white(pixmap: &mut Pixmap, (x, y): (i32, i32), width: usize, coverage: &[u8]) {
    let (across, down) = (pixmap.width() as i32, pixmap.height() as i32);
    for (index, &coverage) in coverage.iter().enumerate().filter(|(_, c)| **c > 0) {
        let (px, py) = (x + (index % width) as i32, y + (index / width) as i32);
        if !(0..across).contains(&px) || !(0..down).contains(&py) {
            continue;
        }
        let pixel = &mut pixmap.pixels_mut()[(py * across + px) as usize];
        let over =
            |under: u8| coverage + (u16::from(under) * u16::from(255 - coverage) / 255) as u8;
        let [r, g, b, a] = [pixel.red(), pixel.green(), pixel.blue(), pixel.alpha()].map(over);
        if let Some(blended) = PremultipliedColorU8::from_rgba(r.min(a), g.min(a), b.min(a), a) {
            *pixel = blended;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(scale: f32) -> Look {
        Look {
            fill: session_fill("run-1"),
            label: None,
            ripple: None,
            pressed: false,
            alpha: 1.0,
            scale,
        }
    }

    fn pixel(raster: &Raster, x: f32, y: f32, scale: f32) -> [u8; 4] {
        let x = raster.hotspot.0 + (x * scale) as i32;
        let y = raster.hotspot.1 + (y * scale) as i32;
        let start = (y * raster.width as i32 + x) as usize * 4;
        raster.pixels[start..start + 4].try_into().unwrap()
    }

    fn painted(raster: &Raster) -> usize {
        raster.pixels.chunks_exact(4).filter(|p| p[3] > 0).count()
    }

    #[test]
    fn the_arrow_scales_with_the_display_and_stays_in_a_small_tile() {
        for scale in [1.0, 1.25, 1.5, 2.0, 3.0] {
            let raster = rasterize(&look(scale)).unwrap();
            assert!(raster.width as f32 <= 2.0 * REACH * scale + 2.0, "{scale}");
            assert!(raster.height as f32 <= (REACH + ARROW_BOTTOM) * scale + 2.0);
            let [r, g, b] = session_fill("run-1");
            assert_eq!(pixel(&raster, 3.0, 9.0, scale), [r, g, b, 255], "{scale}");
            assert_eq!(pixel(&raster, -20.0, -20.0, scale), [0; 4], "{scale}");
            // Nothing reaches the tile's edge, so nothing was cut off.
            let row = raster.width as usize * 4;
            let last = raster.pixels.len() - row;
            assert!(raster.pixels[..row].iter().all(|c| *c == 0), "{scale}");
            assert!(raster.pixels[last..].iter().all(|c| *c == 0), "{scale}");
        }
    }

    #[test]
    fn the_ripple_the_pressed_disc_and_the_label_add_pixels() {
        let plain = painted(&rasterize(&look(1.0)).unwrap());
        for change in [
            Look {
                ripple: Some(0.5),
                ..look(1.0)
            },
            Look {
                pressed: true,
                ..look(1.0)
            },
            Look {
                label: Some("Research run".into()),
                ..look(1.0)
            },
        ] {
            assert!(painted(&rasterize(&change).unwrap()) > plain, "{change:?}");
        }
    }

    #[test]
    fn the_label_is_white_text_on_a_pill_tinted_for_the_session() {
        let named = |fill| {
            let look = Look {
                label: Some("Research run".into()),
                fill,
                ..look(2.0)
            };
            rasterize(&look).unwrap()
        };
        let (a, b) = (named(session_fill("run-1")), named(session_fill("run-2")));
        assert_ne!(a.pixels, b.pixels);
        let edge = pixel(&a, BADGE_CENTER_X, BADGE_TOP + 3.0, 2.0);
        assert!(
            edge[2] > edge[1],
            "a purple session tints its pill: {edge:?}"
        );
        let text = a
            .pixels
            .chunks_exact(4)
            .filter(|p| p[..] == [255; 4])
            .count();
        let none = rasterize(&look(2.0)).unwrap();
        let outline = none
            .pixels
            .chunks_exact(4)
            .filter(|p| p[..] == [255; 4])
            .count();
        assert!(
            text > outline + 50,
            "{text} white pixels, {outline} without text"
        );
    }

    #[test]
    fn the_widest_label_fits_the_widest_pill() {
        for text in ["W".repeat(200), "word ".repeat(40), "漢".repeat(60)] {
            let raster = rasterize(&Look {
                label: Some(text),
                ..look(1.0)
            })
            .unwrap();
            assert!(raster.width as f32 <= BADGE_MAX_WIDTH + 2.0 * BADGE_CENTER_X + 6.0);
        }
    }

    #[test]
    fn a_fading_cursor_stays_premultiplied_and_ends_empty() {
        let half = rasterize(&Look {
            alpha: 0.5,
            ..look(1.0)
        })
        .unwrap();
        assert!(half
            .pixels
            .chunks_exact(4)
            .all(|p| p[..3].iter().all(|c| *c <= p[3])));
        assert_eq!(pixel(&half, 3.0, 9.0, 1.0)[3], 127);
        let gone = rasterize(&Look {
            alpha: 0.0,
            ..look(1.0)
        })
        .unwrap();
        assert_eq!(painted(&gone), 0);
    }

    #[test]
    fn labels_are_cleaned_for_display_only() {
        assert_eq!(
            sanitize_session_label("  Research\n\t run \u{7} ").as_deref(),
            Some("Research run")
        );
        assert_eq!(sanitize_session_label("\n\t"), None);
        let long = sanitize_session_label(&"abc".repeat(20)).unwrap();
        assert_eq!(long.chars().count(), MAX_SESSION_LABEL_CHARS);
        assert!(long.ends_with('…'));
    }

    #[test]
    fn session_colours_are_stable_and_distinct_for_neighbouring_runs() {
        assert_eq!(session_fill("default"), DEFAULT_CURSOR_FILL);
        assert_eq!(session_fill("run-1"), session_fill("agent_1"));
        assert_ne!(session_fill("run-1"), session_fill("run-2"));
        assert_eq!(session_fill("run-a"), SESSION_CURSOR_FILLS[0]);
        assert_eq!(session_fill("a longer name"), session_fill("a longer name"));
    }

    #[test]
    fn sanitize_overlay_text_strips_ansi_and_respects_bounds() {
        assert_eq!(
            sanitize_overlay_text("\x1b[31mClick\x1b[0m \x1b]0;Win\x07Save\0 ", 120).as_deref(),
            Some("Click Save")
        );
        assert_eq!(sanitize_overlay_text("hello", 0), None);
        assert_eq!(sanitize_overlay_text("hello", 1).as_deref(), Some("…"));
        assert_eq!(sanitize_overlay_text("a", 1).as_deref(), Some("a"));
        let trimmed = sanitize_overlay_text(&"z".repeat(300), MAX_OVERLAY_HUD_TEXT_CHARS).unwrap();
        assert_eq!(trimmed.chars().count(), MAX_OVERLAY_HUD_TEXT_CHARS);
        assert!(trimmed.ends_with('…'));
    }

    #[test]
    fn rasterize_annotation_covers_all_shapes_tones_labels_and_extremes() {
        let shapes = [
            OverlayShape::Box,
            OverlayShape::Circle,
            OverlayShape::Arrow,
            OverlayShape::Highlight,
        ];
        let tones = [
            OverlayTone::Info,
            OverlayTone::Focus,
            OverlayTone::Warning,
            OverlayTone::Danger,
        ];

        for shape in shapes {
            for tone in tones {
                let look = AnnotationLook {
                    shape,
                    tone,
                    width: 120,
                    height: 44,
                    label: Some("Nhấn Lưu".to_owned()),
                    scale: 1.5,
                };
                let raster = rasterize_annotation(&look);
                assert!(raster.width > 0 && raster.height > 0);
                assert!(painted(&raster) > 0, "{shape:?} {tone:?} painted nothing");
                assert!(
                    raster
                        .pixels
                        .chunks_exact(4)
                        .all(|p| p[..3].iter().all(|c| *c <= p[3])),
                    "premultiplied alpha invariant violated for {shape:?} {tone:?}"
                );
            }
        }

        // Distinct tones produce distinct artwork.
        let info = rasterize_annotation(&AnnotationLook {
            shape: OverlayShape::Box,
            tone: OverlayTone::Info,
            width: 80,
            height: 40,
            label: None,
            scale: 1.0,
        });
        let danger = rasterize_annotation(&AnnotationLook {
            shape: OverlayShape::Box,
            tone: OverlayTone::Danger,
            width: 80,
            height: 40,
            label: None,
            scale: 1.0,
        });
        assert_ne!(info.pixels, danger.pixels);

        // Extreme dimensions and invalid scales never panic.
        for extreme in [
            AnnotationLook {
                shape: OverlayShape::Circle,
                tone: OverlayTone::Info,
                width: 0,
                height: 0,
                label: None,
                scale: f32::NAN,
            },
            AnnotationLook {
                shape: OverlayShape::Arrow,
                tone: OverlayTone::Warning,
                width: 50_000,
                height: 50_000,
                label: Some("W".repeat(200)),
                scale: 100.0,
            },
        ] {
            let raster = rasterize_annotation(&extreme);
            assert!(raster.width > 0 && raster.width <= MAX_TILE_PIXEL_DIM);
            assert!(raster.height > 0 && raster.height <= MAX_TILE_PIXEL_DIM);
            assert!(painted(&raster) > 0);
        }
    }

    #[test]
    fn rasterize_hud_text_wraps_unicode_and_never_panics() {
        let short = rasterize_hud_text(&HudTextLook {
            text: "Chế độ chỉ dẫn".to_owned(),
            max_width: 320,
            scale: 1.0,
        });
        let wrapped = rasterize_hud_text(&HudTextLook {
            text: "Hướng dẫn trực tiếp: nhấn vào nút Gửi màu xanh ở góc dưới bên phải để xác nhận biểu mẫu sau khi kiểm tra đầy đủ thông tin.".to_owned(),
            max_width: 220,
            scale: 1.0,
        });
        assert!(short.width > 0 && short.height > 0);
        assert!(painted(&short) > 0);
        assert!(wrapped.width > 0 && wrapped.height > short.height);
        assert!(painted(&wrapped) > painted(&short));
        assert!(wrapped
            .pixels
            .chunks_exact(4)
            .all(|p| p[..3].iter().all(|c| *c <= p[3])));

        // Empty or control-only input stays valid without panicking.
        let empty = rasterize_hud_text(&HudTextLook {
            text: "\x1b[31m\x1b[0m   ".to_owned(),
            max_width: 0,
            scale: -1.0,
        });
        assert!(empty.width > 0 && empty.height > 0);
        assert!(painted(&empty) > 0);
    }

    #[test]
    fn rasterize_review_hud_renders_wcag_card_with_non_overlapping_buttons() {
        for scale in [1.0_f32, 1.5, 2.0] {
            let look = ReviewHudLook {
                title: "Confirm irreversible action".to_owned(),
                summary: "Click Send button in Mail to send message to external recipient."
                    .to_owned(),
                remaining_secs: 15,
                tone: OverlayTone::Danger,
                confirm_label: "Confirm".to_owned(),
                reject_label: "Reject".to_owned(),
                max_width: 380,
                scale,
            };
            let result = rasterize_review_hud(&look);
            let tile_w = f64::from(result.raster.width) / f64::from(scale);
            let tile_h = f64::from(result.raster.height) / f64::from(scale);

            assert!(painted(&result.raster) > 0, "scale={scale}");
            assert!(result
                .raster
                .pixels
                .chunks_exact(4)
                .all(|p| p[..3].iter().all(|c| *c <= p[3])));

            let [cx, cy, cw, ch] = result.confirm_rect_logical;
            let [rx, ry, rw, rh] = result.reject_rect_logical;
            assert!(cw >= 88.0 && ch >= 32.0, "confirm button too small: {cw}x{ch}");
            assert!(rw >= 88.0 && rh >= 32.0, "reject button too small: {rw}x{rh}");
            assert!(cx >= 0.0 && cy >= 0.0 && cx + cw <= tile_w && cy + ch <= tile_h);
            assert!(rx >= 0.0 && ry >= 0.0 && rx + rw <= tile_w && ry + rh <= tile_h);
            assert!(
                cx + cw + 12.0 <= rx,
                "Confirm and Reject buttons must have >= 12 pt gap and never overlap"
            );
        }

        // Countdown tick changes the painted pixels.
        let tick15 = rasterize_review_hud(&ReviewHudLook {
            title: "Confirm".to_owned(),
            summary: "Delete file".to_owned(),
            remaining_secs: 15,
            tone: OverlayTone::Warning,
            confirm_label: "Confirm".to_owned(),
            reject_label: "Reject".to_owned(),
            max_width: 360,
            scale: 1.0,
        });
        let tick14 = rasterize_review_hud(&ReviewHudLook {
            title: "Confirm".to_owned(),
            summary: "Delete file".to_owned(),
            remaining_secs: 14,
            tone: OverlayTone::Warning,
            confirm_label: "Confirm".to_owned(),
            reject_label: "Reject".to_owned(),
            max_width: 360,
            scale: 1.0,
        });
        assert_ne!(tick15.raster.pixels, tick14.raster.pixels);
    }
}
