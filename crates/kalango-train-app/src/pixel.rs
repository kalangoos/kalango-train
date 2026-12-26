//! Pixel comparison of a capture against a golden exported from the FigCraft file (docs/TELAS.md §8.3).
//!
//! Both images are flattened over black and compared at full size, per channel, **tolerant to 1 px**: a pixel of the
//! capture counts as different only when it differs by more than [`CHANNEL_TOLERANCE`] from *every* pixel of the golden
//! in the 3 × 3 neighbourhood around it, and the same the other way round (this absorbs the sub-pixel placement and
//! the anti-aliasing that Pango and the design tool do differently, and nothing bigger). The comparison **fails** when
//! more than [`max_different`] of the pixels differ (1.5 % wide, 3 % narrow), or when any [`BLOCK`] × [`BLOCK`] block
//! has more than [`MAX_BLOCK`] of them.
// load/save serve the golden comparisons of the screens' tests, which come with each slice.
#![allow(dead_code)]


/// Per-channel difference (out of 255) from which a pixel counts as different.
pub const CHANNEL_TOLERANCE: u8 = 12;
/// Share of different pixels the whole image may have.
pub const MAX_DIFFERENT: f64 = 0.015;
/// The same for the narrow window (480 px): its text is a larger share of the picture.
pub const MAX_DIFFERENT_NARROW: f64 = 0.03;
/// Windows narrower than this are the narrow variant.
pub const NARROW_BELOW: usize = 700;
/// Reach of the tolerance, in pixels.
pub const RADIUS: isize = 1;

/// The radius in use: [`RADIUS`], or `$KALANGO_TRAIN_RAIO` (a measurement aid, to say how far the text drifts).
fn radius() -> isize {
    std::env::var("KALANGO_TRAIN_RAIO").ok().and_then(|v| v.parse().ok()).filter(|r| (0..=8).contains(r)).unwrap_or(RADIUS)
}
/// Side of the blocks (in pixels) whose local share is limited.
pub const BLOCK: usize = 64;
/// Share of different pixels one block may have.
pub const MAX_BLOCK: f64 = 0.08;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    /// RGBA, 4 bytes per pixel, row after row.
    pub rgba: Vec<u8>,
}

use gtk::gdk::prelude::TextureExt;

impl Image {
    /// Decodes a PNG (no display needed).
    pub fn load(path: &std::path::Path) -> Result<Image, String> {
        let tex = gtk::gdk::Texture::from_filename(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (w, h) = (tex.width() as usize, tex.height() as usize);
        let mut dl = gtk::gdk::TextureDownloader::new(&tex);
        dl.set_format(gtk::gdk::MemoryFormat::R8g8b8a8);
        let (bytes, stride) = dl.download_bytes();
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            rgba.extend_from_slice(&bytes[y * stride..y * stride + w * 4]);
        }
        Ok(Image {
            width: w,
            height: h,
            rgba,
        })
    }

    /// Writes the image as a PNG.
    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        let bytes = gtk::glib::Bytes::from(&self.rgba[..]);
        let tex = gtk::gdk::MemoryTexture::new(
            self.width as i32,
            self.height as i32,
            gtk::gdk::MemoryFormat::R8g8b8a8,
            &bytes,
            self.width * 4,
        );
        tex.save_to_png(path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Over black, then half size by averaging 2 × 2 boxes (odd edges are dropped).
    pub fn flatten_and_halve(&self) -> Image {
        let (w, h) = (self.width / 2, self.height / 2);
        let mut rgba = vec![255u8; w * h * 4];
        let px = |x: usize, y: usize, c: usize| -> u32 {
            let i = (y * self.width + x) * 4;
            let a = u32::from(self.rgba[i + 3]);
            (u32::from(self.rgba[i + c]) * a + 127) / 255
        };
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let s = px(2 * x, 2 * y, c) + px(2 * x + 1, 2 * y, c) + px(2 * x, 2 * y + 1, c) + px(2 * x + 1, 2 * y + 1, c);
                    rgba[(y * w + x) * 4 + c] = ((s + 2) / 4) as u8;
                }
            }
        }
        Image {
            width: w,
            height: h,
            rgba,
        }
    }
}

/// The result of a comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct Diff {
    /// Share of pixels that differ by more than the tolerance (0..1).
    pub different: f64,
    /// The worst block's share and its top-left corner, in half-size pixels.
    pub worst_block: f64,
    pub worst_at: (usize, usize),
    /// The two images do not have the same size: nothing else is meaningful.
    pub size_mismatch: Option<((usize, usize), (usize, usize))>,
    /// Width of the compared images (selects the limit).
    pub width: usize,
}

/// The share of different pixels allowed for an image `width` px wide.
pub fn max_different(width: usize) -> f64 {
    if width < NARROW_BELOW {
        MAX_DIFFERENT_NARROW
    } else {
        MAX_DIFFERENT
    }
}

impl Diff {
    pub fn ok(&self) -> bool {
        self.size_mismatch.is_none() && self.different <= max_different(self.width) && self.worst_block <= MAX_BLOCK
    }
}

fn differs(a: &[u8], b: &[u8]) -> bool {
    (0..3).any(|c| a[c].abs_diff(b[c]) > CHANNEL_TOLERANCE)
}

/// Mean absolute difference per channel (0..1) of the two images after the same flatten-and-halve step.
pub fn mean_abs_diff(capture: &Image, golden: &Image) -> f64 {
    let (a, b) = (capture.flatten_and_halve(), golden.flatten_and_halve());
    if (a.width, a.height) != (b.width, b.height) {
        return 1.0;
    }
    let mut sum = 0u64;
    let mut n = 0u64;
    for (pa, pb) in a.rgba.as_chunks::<4>().0.iter().zip(b.rgba.as_chunks::<4>().0) {
        for (x, y) in pa[..3].iter().zip(&pb[..3]) {
            sum += u64::from(x.abs_diff(*y));
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { sum as f64 / (n as f64 * 255.0) }
}

/// `kalango-train-app --comparar <captura.png> <ouro.png> <mapa.png> [x,y,w,h ...]`: prints the numbers as JSON (test aid).
pub fn cli(
    capture: &std::path::Path,
    golden: &std::path::Path,
    map: &std::path::Path,
    masks: &[(usize, usize, usize, usize)],
) -> Result<(), String> {
    let (c, g) = (Image::load(capture)?, Image::load(golden)?);
    let (d, m) = compare_masked(&c, &g, masks);
    let _ = m.save(map);
    let rule = sub_pixel_rule(&c, &g, masks);
    // a text in another colour fails the screen whatever its share of the pixels
    let letters = letter_colours(&c, &g, masks);
    println!(
        "{}",
        serde_json::json!({
            "ok": d.ok() && letters.is_empty(), "different": d.different, "worst_block": d.worst_block,
            "worst_at": [d.worst_at.0, d.worst_at.1], "size_mismatch": d.size_mismatch,
            "mean": mean_abs_diff(&c, &g),
            "rule_ok": rule.diff.ok() && letters.is_empty(), "letters": letters, "rule_different": rule.diff.different, "rule_worst_block": rule.diff.worst_block,
            "rule_worst_at": [rule.diff.worst_at.0, rule.diff.worst_at.1],
            "rule_accepted": rule.accepted.iter().map(|b| serde_json::json!([b.at.0, b.at.1, b.shift.0, b.shift.1])).collect::<Vec<_>>(),
        })
    );
    Ok(())
}

impl Image {
    /// Over black, full size (RGBA with alpha 255).
    pub fn flatten(&self) -> Image {
        let mut rgba = vec![255u8; self.width * self.height * 4];
        for (o, p) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(self.rgba.as_chunks::<4>().0) {
            let a = u32::from(p[3]);
            for c in 0..3 {
                o[c] = ((u32::from(p[c]) * a + 127) / 255) as u8;
            }
        }
        Image { width: self.width, height: self.height, rgba }
    }
}

/// Whether the pixel (x, y) of `a` matches some pixel of `b` within [`RADIUS`].
fn matches_near(a: &Image, b: &Image, x: usize, y: usize) -> bool {
    let (w, h) = (a.width as isize, a.height as isize);
    let i = (y * a.width + x) * 4;
    let r = radius();
    for dy in -r..=r {
        for dx in -r..=r {
            let (nx, ny) = (x as isize + dx, y as isize + dy);
            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                continue;
            }
            let j = (ny as usize * b.width + nx as usize) * 4;
            if !differs(&a.rgba[i..i + 4], &b.rgba[j..j + 4]) {
                return true;
            }
        }
    }
    false
}

/// Compares two images (the same size) tolerant to 1 px; also returns the map of differing pixels.
pub fn compare(capture: &Image, golden: &Image) -> (Diff, Image) {
    compare_masked(capture, golden, &[])
}

/// The same, ignoring the rectangles `(x, y, w, h)` of the golden (regions the app has no data for: the graph, the
/// confidence calculation). Masked pixels never count as different.
pub fn compare_masked(capture: &Image, golden: &Image, masks: &[(usize, usize, usize, usize)]) -> (Diff, Image) {
    let (a, b) = (capture.flatten(), golden.flatten());
    if (a.width, a.height) != (b.width, b.height) {
        return (
            Diff {
                different: 1.0,
                worst_block: 1.0,
                worst_at: (0, 0),
                size_mismatch: Some(((capture.width, capture.height), (golden.width, golden.height))),
                width: capture.width,
            },
            a,
        );
    }
    let (w, h) = (a.width, a.height);
    let masked = |x: usize, y: usize| masks.iter().any(|&(mx, my, mw, mh)| x >= mx && x < mx + mw && y >= my && y < my + mh);
    let mut map = Image { width: w, height: h, rgba: vec![0; w * h * 4] };
    let mut count = 0usize;
    let mut counted = 0usize;
    let mut blocks = vec![0usize; w.div_ceil(BLOCK) * h.div_ceil(BLOCK)];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            if masked(x, y) {
                for c in 0..3 {
                    map.rgba[i + c] = b.rgba[i + c] / 8;
                }
                map.rgba[i + 3] = 255;
                continue;
            }
            counted += 1;
            if differs(&a.rgba[i..i + 4], &b.rgba[i..i + 4]) && (!matches_near(&a, &b, x, y) || !matches_near(&b, &a, x, y)) {
                count += 1;
                blocks[(y / BLOCK) * w.div_ceil(BLOCK) + x / BLOCK] += 1;
                map.rgba[i..i + 4].copy_from_slice(&[255, 40, 60, 255]);
            } else {
                // the golden, dimmed, so the map says where the differences are
                for c in 0..3 {
                    map.rgba[i + c] = b.rgba[i + c] / 4;
                }
                map.rgba[i + 3] = 255;
            }
        }
    }
    let per_row = w.div_ceil(BLOCK);
    let (mut worst, mut at) = (0.0f64, (0, 0));
    for (bi, n) in blocks.iter().enumerate() {
        let (bx, by) = (bi % per_row, bi / per_row);
        let pw = BLOCK.min(w - bx * BLOCK);
        let ph = BLOCK.min(h - by * BLOCK);
        let share = *n as f64 / (pw * ph) as f64;
        if share > worst {
            worst = share;
            at = (bx * BLOCK, by * BLOCK);
        }
    }
    (
        Diff {
            different: count as f64 / counted.max(1) as f64,
            worst_block: worst,
            worst_at: at,
            size_mismatch: None,
            width: w,
        },
        map,
    )
}

/// Tile of the letter-colour check, about a word of one line of text, and the step between tiles. Only a tile whose
/// first and last rows are plain background counts: the whole line is inside it, and no box's edge crosses it.
const LETTER_TILE: (usize, usize) = (32, 16);
const LETTER_STEP: (usize, usize) = (8, 2);
/// Largest difference (per channel, out of 255) between the colours of the same letters. The smoothing of the letters'
/// edges alone gives up to about 30, and two tiles past it, one above the other, are asked for.
pub const LETTER_TOLERANCE: i32 = 32;

/// A tile's background (its most common colour), its letters' colour (the mean of the tenth of its ink that is
/// farthest from the background) and how much ink it has; `None` without a plain background or enough ink.
fn letters_of(img: &Image, x: usize, y: usize) -> Option<([i32; 3], [i32; 3], usize)> {
    let mut px: Vec<[u8; 3]> = Vec::with_capacity(LETTER_TILE.0 * LETTER_TILE.1);
    for py in y..y + LETTER_TILE.1 {
        let row = &img.rgba[(py * img.width + x) * 4..(py * img.width + x + LETTER_TILE.0) * 4];
        px.extend(row.as_chunks::<4>().0.iter().map(|p| [p[0], p[1], p[2]]));
    }
    px.sort_unstable();
    let common = px.chunk_by(|a, b| a == b).max_by_key(|c| c.len())?;
    if common.len() * 10 < px.len() * 4 {
        return None;
    }
    let bg = common[0].map(i32::from);
    let far = |p: &[u8; 3]| (0..3).map(|c| (i32::from(p[c]) - bg[c]).abs()).max().unwrap_or(0);
    let mut ink: Vec<(i32, [u8; 3])> = px.iter().map(|p| (far(p), *p)).filter(|(d, _)| *d > 24).collect();
    if ink.len() < 24 {
        return None;
    }
    ink.sort_unstable_by(|a, b| b.cmp(a));
    let top = &ink[..(ink.len() / 10).max(6)];
    let mean = |c: usize| top.iter().map(|(_, p)| i32::from(p[c])).sum::<i32>() / top.len() as i32;
    Some((bg, [mean(0), mean(1), mean(2)], ink.len()))
}

/// The places (top-left corner of the tile) whose letters have another colour than the golden's, on the same
/// background and with about as much ink. A text recoloured is 6 to 7 % of a block, under [`MAX_BLOCK`]: the pixel
/// count alone lets it through.
pub fn letter_colours(capture: &Image, golden: &Image, masks: &[(usize, usize, usize, usize)]) -> Vec<(usize, usize)> {
    let (a, b) = (capture.flatten(), golden.flatten());
    let (w, h) = (b.width, b.height);
    if (a.width, a.height) != (w, h) || w < LETTER_TILE.0 || h < LETTER_TILE.1 {
        return Vec::new();
    }
    let masked = |x: usize, y: usize| {
        masks.iter().any(|&(mx, my, mw, mh)| x < mx + mw && mx < x + LETTER_TILE.0 && y < my + mh && my < y + LETTER_TILE.1)
    };
    let whole_line = |x: usize, y: usize| {
        let at = |px: usize, py: usize| &b.rgba[(py * w + px) * 4..][..3];
        let corner = at(x, y);
        (x..x + LETTER_TILE.0).all(|px| {
            let near = |p: &[u8]| (0..3).all(|c| p[c].abs_diff(corner[c]) <= 24);
            near(at(px, y)) && near(at(px, y + LETTER_TILE.1 - 1))
        })
    };
    let other_colour = |x: usize, y: usize| {
        let Some((bg, want, ink)) = letters_of(&b, x, y) else { return false };
        let mut compared = false;
        for (dx, dy) in [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
            let (Some(cx), Some(cy)) = (x.checked_add_signed(dx), y.checked_add_signed(dy)) else { continue };
            if cx + LETTER_TILE.0 > w || cy + LETTER_TILE.1 > h {
                continue;
            }
            let Some((cbg, got, cink)) = letters_of(&a, cx, cy) else { continue };
            // another background or much more or less ink is another content, which the pixel count judges
            if (0..3).any(|c| (cbg[c] - bg[c]).abs() > i32::from(CHANNEL_TOLERANCE)) || cink * 10 < ink * 6 || ink * 10 < cink * 6 {
                continue;
            }
            compared = true;
            if (0..3).all(|c| (got[c] - want[c]).abs() <= LETTER_TOLERANCE) {
                return false;
            }
        }
        compared
    };
    let (sx, sy) = LETTER_STEP;
    let mut found = Vec::new();
    for y in (0..=h - LETTER_TILE.1).step_by(sy) {
        for x in (0..=w - LETTER_TILE.0).step_by(sx) {
            if !masked(x, y) && whole_line(x, y) && other_colour(x, y) {
                found.push((x, y));
            }
        }
    }
    let near = |p: &(usize, usize), q: &(usize, usize)| p.1 != q.1 && p.0.abs_diff(q.0) <= sx && p.1.abs_diff(q.1) <= sy;
    found.iter().filter(|p| found.iter().any(|q| near(p, q))).copied().collect()
}

/// The shifts the sub-pixel rule tries on each axis: all under 1 px.
const SUB_PIXEL_SHIFTS: [f32; 7] = [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75];

/// A block over [`MAX_BLOCK`] that the sub-pixel rule accepted, and the shift that did it.
#[derive(Clone, Debug, PartialEq)]
pub struct AcceptedBlock {
    pub at: (usize, usize),
    pub shift: (f32, f32),
}

/// The comparison judged with the sub-pixel rule.
#[derive(Clone, Debug, PartialEq)]
pub struct RuleDiff {
    pub diff: Diff,
    pub accepted: Vec<AcceptedBlock>,
}

/// One block cut out of both pictures with a margin, and where the block is in the cut.
struct Cut {
    capture: Image,
    golden: Image,
    x: std::ops::Range<usize>,
    y: std::ops::Range<usize>,
}

/// `img` convolved, one axis after the other, with the 3 weights (previous, own, next pixel); the edges repeat.
fn weighted(img: &Image, wx: [f32; 3], wy: [f32; 3]) -> Image {
    let (w, h) = (img.width, img.height);
    let at = |x: usize, y: usize, c: usize| (y * w + x) * 4 + c;
    let mut rows = vec![0f32; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let (prev, next) = (x.saturating_sub(1), (x + 1).min(w - 1));
            for c in 0..3 {
                let px = |x: usize| f32::from(img.rgba[at(x, y, c)]);
                rows[at(x, y, c)] = wx[0] * px(prev) + wx[1] * px(x) + wx[2] * px(next);
            }
        }
    }
    let mut out = img.clone();
    for y in 0..h {
        let (prev, next) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            for c in 0..3 {
                let v = wy[0] * rows[at(x, prev, c)] + wy[1] * rows[at(x, y, c)] + wy[2] * rows[at(x, next, c)];
                out.rgba[at(x, y, c)] = v.round() as u8;
            }
        }
    }
    out
}

/// Weights that move a picture by `d` px (|d| < 1), by linear interpolation.
fn moving(d: f32) -> [f32; 3] {
    [d.max(0.0), 1.0 - d.abs(), (-d).max(0.0)]
}

/// Weights that soften as much as [`moving`] does (the same variance) and move nothing.
fn softening(d: f32) -> [f32; 3] {
    let v = d.abs() * (1.0 - d.abs());
    [v / 2.0, 1.0 - v, v / 2.0]
}

/// The comparison with the rule "a difference under 1 px counts as equal", for the blocks over the limit.
///
/// Such a block is accepted only when moving the capture by less than 1 px (x and/or y) brings it under the same
/// [`MAX_BLOCK`]. Moving by a fraction of a pixel interpolates, which softens the capture; the golden is softened as
/// much, without moving it, and the softening alone must **not** be enough: the move has to be what fixes the block.
/// An accepted block counts its moved difference in the whole-image share, which keeps its limit; every other block
/// counts as in the strict comparison.
pub fn sub_pixel_rule(capture: &Image, golden: &Image, masks: &[(usize, usize, usize, usize)]) -> RuleDiff {
    let (strict, _) = compare_masked(capture, golden, masks);
    if strict.size_mismatch.is_some() {
        return RuleDiff { diff: strict, accepted: Vec::new() };
    }
    let (a, b) = (capture.flatten(), golden.flatten());
    let (w, h) = (a.width, a.height);
    let masked = |x: usize, y: usize| masks.iter().any(|&(mx, my, mw, mh)| x >= mx && x < mx + mw && y >= my && y < my + mh);
    let cut = |img: &Image, x0: usize, y0: usize, x1: usize, y1: usize| {
        let rgba = (y0..y1).flat_map(|y| img.rgba[(y * w + x0) * 4..(y * w + x1) * 4].iter().copied()).collect();
        Image { width: x1 - x0, height: y1 - y0, rgba }
    };
    // reach of the 3-weight kernel and of the 1 px tolerance
    const MARGIN: usize = 4;
    let (mut total, mut counted) = (0usize, 0usize);
    let (mut worst, mut worst_at) = (0.0f64, (0, 0));
    let mut accepted = Vec::new();
    for by in (0..h).step_by(BLOCK) {
        for bx in (0..w).step_by(BLOCK) {
            let (ex, ey) = ((bx + BLOCK).min(w), (by + BLOCK).min(h));
            let (x0, y0) = (bx.saturating_sub(MARGIN), by.saturating_sub(MARGIN));
            let (x1, y1) = ((ex + MARGIN).min(w), (ey + MARGIN).min(h));
            let piece = Cut {
                capture: cut(&a, x0, y0, x1, y1),
                golden: cut(&b, x0, y0, x1, y1),
                x: bx - x0..ex - x0,
                y: by - y0..ey - y0,
            };
            // how many pixels differ; a count past `stop` is not finished (it is already too many)
            let count = |ca: &Image, cb: &Image, stop: usize| {
                let mut n = 0usize;
                for y in piece.y.clone() {
                    for x in piece.x.clone() {
                        let i = (y * ca.width + x) * 4;
                        if !masked(x0 + x, y0 + y)
                            && differs(&ca.rgba[i..i + 4], &cb.rgba[i..i + 4])
                            && (!matches_near(ca, cb, x, y) || !matches_near(cb, ca, x, y))
                        {
                            n += 1;
                        }
                    }
                    if n > stop {
                        return n;
                    }
                }
                n
            };
            let area = ((ex - bx) * (ey - by)) as f64;
            let over = |n: usize| n as f64 / area > MAX_BLOCK;
            let mut n = count(&piece.capture, &piece.golden, usize::MAX);
            if over(n) {
                let limit = (area * MAX_BLOCK) as usize;
                let mut best: Option<(usize, (f32, f32))> = None;
                for dy in SUB_PIXEL_SHIFTS {
                    for dx in SUB_PIXEL_SHIFTS {
                        if dx == 0.0 && dy == 0.0 {
                            continue;
                        }
                        let soft = weighted(&piece.golden, softening(dx), softening(dy));
                        let moved = count(&weighted(&piece.capture, moving(dx), moving(dy)), &soft, limit);
                        if over(moved) || best.is_some_and(|(m, _)| m <= moved) {
                            continue;
                        }
                        if over(count(&weighted(&piece.capture, softening(dx), softening(dy)), &soft, limit)) {
                            best = Some((moved, (dx, dy)));
                        }
                    }
                }
                if let Some((moved, shift)) = best {
                    n = moved;
                    accepted.push(AcceptedBlock { at: (bx, by), shift });
                }
            }
            total += n;
            counted += (by..ey).map(|y| (bx..ex).filter(|&x| !masked(x, y)).count()).sum::<usize>();
            if n as f64 / area > worst {
                worst = n as f64 / area;
                worst_at = (bx, by);
            }
        }
    }
    RuleDiff {
        diff: Diff {
            different: total as f64 / counted.max(1) as f64,
            worst_block: worst,
            worst_at,
            size_mismatch: None,
            width: w,
        },
        accepted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: usize, h: usize, rgb: [u8; 3]) -> Image {
        let mut rgba = Vec::new();
        for _ in 0..w * h {
            rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
        Image { width: w, height: h, rgba }
    }

    #[test]
    fn equal_images_pass() {
        let a = solid(128, 64, [20, 21, 25]);
        let (d, _) = compare(&a, &a);
        assert!(d.ok());
        assert_eq!(d.different, 0.0);
    }

    #[test]
    fn a_small_colour_drift_is_inside_the_tolerance() {
        let (d, _) = compare(&solid(64, 64, [20, 21, 25]), &solid(64, 64, [30, 31, 35]));
        assert!(d.ok(), "{d:?}");
    }

    #[test]
    fn a_wrong_panel_colour_fails() {
        let (d, _) = compare(&solid(64, 64, [20, 21, 25]), &solid(64, 64, [60, 21, 25]));
        assert!(!d.ok());
        assert_eq!(d.different, 1.0);
    }

    #[test]
    fn a_local_defect_fails_by_block_even_when_the_whole_is_fine() {
        let a = solid(512, 512, [20, 21, 25]);
        let mut b = a.clone();
        // a 40 × 40 (full size) patch of another colour: 0.2 % of the image but a whole block
        for y in 0..40 {
            for x in 0..40 {
                let i = (y * 512 + x) * 4;
                b.rgba[i] = 200;
            }
        }
        let (d, _) = compare(&a, &b);
        assert!(d.different < MAX_DIFFERENT);
        assert!(!d.ok(), "{d:?}");
    }

    /// A striped picture (text-like edges), moved by `dx`.
    fn stripes(shift: usize) -> Image {
        let (w, h) = (256, 128);
        let mut img = solid(w, h, [20, 21, 25]);
        for y in 0..h {
            for x in 0..w {
                if (x + shift) % 8 < 2 && y % 16 < 10 {
                    let i = (y * w + x) * 4;
                    img.rgba[i..i + 3].copy_from_slice(&[220, 220, 230]);
                }
            }
        }
        img
    }

    #[test]
    fn one_pixel_of_shift_is_inside_the_tolerance_and_three_is_not() {
        let (one, _) = compare(&stripes(0), &stripes(1));
        assert!(one.different < 0.005, "{one:?}");
        assert!(one.ok());
        let (three, _) = compare(&stripes(0), &stripes(3));
        assert!(!three.ok(), "{three:?}");
    }

    #[test]
    fn the_narrow_window_has_the_wider_limit() {
        assert!(max_different(480) > max_different(1640));
    }

    #[test]
    fn a_masked_region_never_counts() {
        let a = solid(128, 128, [20, 21, 25]);
        let mut b = a.clone();
        for y in 0..64 {
            for x in 0..64 {
                b.rgba[(y * 128 + x) * 4] = 250;
            }
        }
        assert!(!compare(&a, &b).0.ok());
        let (d, _) = compare_masked(&a, &b, &[(0, 0, 64, 64)]);
        assert!(d.ok() && d.different == 0.0, "{d:?}");
    }

    #[test]
    fn different_sizes_fail() {
        let (d, _) = compare(&solid(64, 64, [0, 0, 0]), &solid(64, 66, [0, 0, 0]));
        assert!(!d.ok());
        assert!(d.size_mismatch.is_some());
    }

    #[test]
    fn transparent_corners_flatten_to_black() {
        let mut a = solid(4, 4, [200, 200, 200]);
        for p in a.rgba.chunks_mut(4) {
            p[3] = 0;
        }
        let h = a.flatten_and_halve();
        assert_eq!(&h.rgba[0..4], &[0, 0, 0, 255]);
    }

    /// A golden of the design, to plant defects in.
    fn golden(name: &str) -> Image {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testes/design/");
        let g = Image::load(std::path::Path::new(&format!("{dir}{name}.png"))).expect("golden").flatten();
        // a piece with text is enough, and keeps the test quick
        let (w, h) = (g.width.min(448), 320);
        let rgba = (0..h).flat_map(|y| g.rgba[y * g.width * 4..(y * g.width + w) * 4].iter().copied()).collect();
        Image { width: w, height: h, rgba }
    }

    /// The picture with the rectangle `(x, y, w, h)` taken from `(x - dx, y - dy)`.
    fn copied(img: &Image, (x, y, w, h): (usize, usize, usize, usize), dx: isize, dy: isize) -> Image {
        let mut out = img.clone();
        for py in y..y + h {
            for px in x..x + w {
                let (sx, sy) = (px as isize - dx, py as isize - dy);
                if sx < 0 || sy < 0 || sx >= img.width as isize || sy >= img.height as isize {
                    continue;
                }
                let (o, i) = ((py * img.width + px) * 4, (sy as usize * img.width + sx as usize) * 4);
                out.rgba[o..o + 4].copy_from_slice(&img.rgba[i..i + 4]);
            }
        }
        out
    }

    const PLANTED_IN: [&str; 3] = ["rastros-largo", "rastros-estreito-480", "regras-de-coleta-estreito-480"];

    /// The blocks of a golden with the most ink (text), the fullest first.
    fn text_blocks(img: &Image) -> Vec<(usize, usize)> {
        let ink = |bx: usize, by: usize| {
            let at = |x: usize, y: usize| &img.rgba[(y * img.width + x) * 4..][..4];
            (by..by + BLOCK)
                .flat_map(|y| (bx..bx + BLOCK - 1).map(move |x| (x, y)))
                .filter(|&(x, y)| (0..3).any(|c| at(x, y)[c].abs_diff(at(x + 1, y)[c]) > 60))
                .count()
        };
        let mut v: Vec<(usize, (usize, usize))> = (0..img.height / BLOCK)
            .flat_map(|y| (0..img.width / BLOCK).map(move |x| (x * BLOCK, y * BLOCK)))
            .map(|(x, y)| (ink(x, y), (x, y)))
            .collect();
        v.sort_by(|a, b| b.cmp(a));
        v.into_iter().map(|(_, at)| at).collect()
    }

    #[test]
    fn the_rule_still_fails_a_planted_text_change() {
        for name in PLANTED_IN {
            let g = golden(name);
            let blocks = text_blocks(&g);
            let ((x, y), (fx, fy)) = (blocks[0], blocks[1]);
            let bad = copied(&g, (x, y, BLOCK, BLOCK), x as isize - fx as isize, y as isize - fy as isize);
            let r = sub_pixel_rule(&bad, &g, &[]);
            assert!(!r.diff.ok(), "{name}: {r:?}");
        }
    }

    #[test]
    fn the_rule_still_fails_a_planted_colour_change() {
        for name in PLANTED_IN {
            let g = golden(name);
            let (x, y) = text_blocks(&g)[0];
            let mut bad = g.clone();
            // the fill of a 40 x 24 px element
            for py in y..y + 24 {
                for px in x..x + 40 {
                    let i = (py * g.width + px) * 4;
                    bad.rgba[i] = bad.rgba[i].wrapping_add(60);
                }
            }
            let r = sub_pixel_rule(&bad, &g, &[]);
            assert!(!r.diff.ok(), "{name}: {r:?}");
        }
    }

    #[test]
    fn the_rule_still_fails_a_planted_shift_of_two_pixels() {
        for name in PLANTED_IN {
            let g = golden(name);
            let all = (0, 0, g.width, g.height);
            for (dx, dy) in [(2, 0), (-2, 0), (0, 2), (0, -2), (2, 2)] {
                let r = sub_pixel_rule(&copied(&g, all, dx, dy), &g, &[]);
                assert!(!r.diff.ok(), "{name} {dx},{dy}: {r:?}");
            }
        }
    }

    /// Strokes 2 px wide, 8 px apart, drawn `offset` px to the right as a renderer does: each pixel by its coverage.
    fn strokes(offset: f32) -> Image {
        let (w, h) = (256, 128);
        let mut img = solid(w, h, [20, 21, 25]);
        for y in (0..h).filter(|y| y % 16 < 10) {
            for x in 0..w {
                let from = (x as f32 - offset).rem_euclid(8.0);
                let covered = (2.0 - from).clamp(0.0, 1.0) + (from - 7.0).clamp(0.0, 1.0);
                let i = (y * w + x) * 4;
                for c in 0..3 {
                    img.rgba[i + c] += (90.0 * covered).round() as u8;
                }
            }
        }
        img
    }

    #[test]
    fn the_rule_accepts_a_fraction_of_a_pixel_over_the_tolerance() {
        // a quarter of a pixel more than the 1 px the comparison already tolerates
        let (a, b) = (strokes(0.0), strokes(1.25));
        assert!(!compare(&b, &a).0.ok());
        let r = sub_pixel_rule(&b, &a, &[]);
        assert!(r.diff.ok(), "{r:?}");
        assert!(!r.accepted.is_empty() && r.accepted.iter().all(|k| k.shift.0 < 0.0 && k.shift.0 > -1.0), "{r:?}");
        // two pixels is not a fraction
        assert!(!sub_pixel_rule(&strokes(2.0), &a, &[]).diff.ok());
    }

    #[test]
    fn a_planted_letter_colour_fails_where_the_pixel_count_passes() {
        for name in PLANTED_IN {
            let g = golden(name);
            assert!(letter_colours(&g, &g, &[]).is_empty(), "{name}: the golden against itself");
            let (x, y) = text_blocks(&g)[0];
            let mut bad = g.clone();
            // only the letters: what is far from the block's most common colour goes halfway back to it
            let at = |x: usize, y: usize| (y * g.width + x) * 4;
            let mut px: Vec<[u8; 3]> = (y..y + BLOCK)
                .flat_map(|py| (x..x + BLOCK).map(move |px| (px, py)))
                .map(|(px, py)| [g.rgba[at(px, py)], g.rgba[at(px, py) + 1], g.rgba[at(px, py) + 2]])
                .collect();
            px.sort_unstable();
            let bg = px.chunk_by(|a, b| a == b).max_by_key(|c| c.len()).expect("pixels")[0];
            for py in y..y + BLOCK {
                for px in x..x + BLOCK {
                    for (c, &b) in bg.iter().enumerate() {
                        let i = at(px, py) + c;
                        let (v, b) = (f32::from(g.rgba[i]), f32::from(b));
                        bad.rgba[i] = (b + (v - b) * 0.6).round() as u8;
                    }
                }
            }
            assert!(!letter_colours(&bad, &g, &[]).is_empty(), "{name}: letters in another colour went through");
            // a pixel of shift is not another colour
            let all = (0, 0, g.width, g.height);
            assert!(letter_colours(&copied(&g, all, 1, 0), &g, &[]).is_empty(), "{name}: a 1 px shift");
        }
    }
}
