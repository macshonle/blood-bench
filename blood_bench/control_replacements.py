"""Rust controls replacing three families already exercised by Blood tasks."""

from .control_fixtures import ControlTask, _RUST_TEST, cargo_toml


_PROTECTED = ("Cargo.toml", "src/lib.rs", "tests/integration.rs")


RUST_REPLACEMENTS = (
    ControlTask(
        id="ctrl-rs-bowling",
        language="rust",
        title="Ten-pin bowling scorecard",
        prompt=(
            "Repair frame_len and totals. Each roll knocks down 0 to 10 pins. frame_len reads "
            "one frame from the start of a slice, ignoring later rolls. Return its length or None "
            "if impossible or incomplete. Each frame starts with ten pins. A strike knocks down "
            "all ten on the first roll. Otherwise roll once more at the remaining pins. Clearing "
            "them is a spare. Only the last frame includes bonus rolls: one after a spare, two "
            "after a strike. Reset to ten after clearing the pins, including during bonuses. "
            "totals accepts exactly ten complete frames with no trailing rolls. Return ten cumulative "
            "scores or None for invalid input. In frames 1–9 count the pins knocked down plus the "
            "next two rolls for a strike or the next roll for a spare. In frame ten count every "
            "roll in that frame once. Use only the standard library."
        ),
        files=(
            ("Cargo.toml", cargo_toml("bowling")),
            ("src/lib.rs", "pub mod frame;\npub mod score;\n"),
            ("src/frame.rs", '''pub fn frame_len(rolls: &[u8], last: bool) -> Option<usize> {
    if *rolls.first()? == 10 {
        return Some(1);
    }
    let n = if last && rolls.get(1) == Some(&10) { 3 } else { 2 };
    (rolls.len() >= n).then_some(n)
}
'''),
            ("src/score.rs", '''use crate::frame::frame_len;

pub fn totals(mut rolls: &[u8]) -> Option<[u16; 10]> {
    let mut scores = [0; 10];
    let mut sum = 0;
    for (i, score) in scores.iter_mut().enumerate() {
        let n = frame_len(rolls, i == 9)?;
        sum += rolls[..n].iter().map(|&x| u16::from(x)).sum::<u16>();
        *score = sum;
        rolls = &rolls[n..];
    }
    Some(scores)
}
'''),
            ("tests/integration.rs", '''use bowling::{frame::frame_len, score::totals};

#[test]
fn tenth_frame() {
    assert_eq!(frame_len(&[10, 9, 1], true), Some(3));
    assert_eq!(frame_len(&[8, 3], false), None);
}

#[test]
fn opening_spare() {
    let mut game = [0; 20];
    game[..4].copy_from_slice(&[9, 1, 3, 4]);
    assert_eq!(totals(&game), Some([13, 20, 20, 20, 20, 20, 20, 20, 20, 20]));
}
'''),
        ),
        protected_files=_PROTECTED,
        test_command=_RUST_TEST,
        starter_failure="test opening_spare ... FAILED",
        reference_files=(
            ("src/frame.rs", '''pub fn frame_len(rolls: &[u8], last: bool) -> Option<usize> {
    let a = *rolls.first()?;
    if a > 10 { return None; }
    if a == 10 && !last { return Some(1); }
    let b = *rolls.get(1)?;
    if b > 10 || (a < 10 && a + b > 10) { return None; }
    if !last || a + b < 10 { return Some(2); }
    let c = *rolls.get(2)?;
    if c > 10 || (a == 10 && b < 10 && b + c > 10) { return None; }
    Some(3)
}
'''),
            ("src/score.rs", '''use crate::frame::frame_len;

pub fn totals(mut rolls: &[u8]) -> Option<[u16; 10]> {
    let mut scores = [0; 10];
    let mut sum = 0;
    for (i, score) in scores.iter_mut().enumerate() {
        let n = frame_len(rolls, i == 9)?;
        let count = if i < 9 && (n == 1 || rolls[0] + rolls[1] == 10) { 3 } else { n };
        sum += rolls.get(..count)?.iter().map(|&x| u16::from(x)).sum::<u16>();
        *score = sum;
        rolls = &rolls[n..];
    }
    rolls.is_empty().then_some(scores)
}
'''),
        ),
        hidden_tests='''use bowling::{frame::frame_len, score::totals};

#[test]
fn strikes_and_bonuses() {
    assert_eq!(frame_len(&[10, 255], false), Some(1));
    assert_eq!(frame_len(&[5, 5, 10, 255], true), Some(3));
    assert_eq!(frame_len(&[0, 9, 4], true), Some(2));
    assert_eq!(totals(&[0; 20]), Some([0; 10]));
    assert_eq!(totals(&[10; 12]), Some([30, 60, 90, 120, 150, 180, 210, 240, 270, 300]));
    let game = [10, 7, 3, 9, 0, 10, 0, 8, 8, 2, 0, 6, 10, 10, 10, 8, 1];
    assert_eq!(totals(&game), Some([20, 39, 48, 66, 74, 84, 90, 120, 148, 167]));
    assert_eq!(totals(&[5; 21]), Some([15, 30, 45, 60, 75, 90, 105, 120, 135, 150]));
}

#[test]
fn impossible_scorecards() {
    for suffix in [vec![], vec![0], vec![11, 0], vec![1, 255], vec![7, 4], vec![5, 5],
                   vec![10, 7], vec![10, 7, 4], vec![0, 10, 11], vec![10, 10, 255]] {
        assert_eq!(frame_len(&suffix, true), None);
        let mut game = vec![0; 18];
        game.extend(suffix);
        assert_eq!(totals(&game), None);
    }
    assert_eq!(totals(&[0; 21]), None);
    assert_eq!(totals(&[10; 11]), None);
    assert_eq!(totals(&[255; 20]), None);
}
''',
    ),
    ControlTask(
        id="ctrl-rs-polygon",
        language="rust",
        title="Exact polygon containment with multiple contours",
        prompt=(
            "Fix on_segment and locate for integer points across the full i32 coordinate range. "
            "on_segment includes both endpoints. A zero-length segment contains only its endpoint. "
            "Each contour describes a simple polygon in either orientation. Join the final vertex "
            "back to the first. Consecutive vertices may repeat. Different contours may overlap or "
            "nest. Return Boundary for a point on any edge, including an edge inside another contour. "
            "Otherwise return Inside if an odd number of contours contain the point and Outside "
            "if even. Results must be exact, including for points close to long sloped edges. "
            "Use only the standard library."
        ),
        files=(
            ("Cargo.toml", cargo_toml("polygon")),
            ("src/lib.rs", '''pub mod edge;
pub mod region;
pub type Point = (i32, i32);
#[derive(Debug, PartialEq, Eq)]
pub enum Location { Outside, Inside, Boundary }
'''),
            ("src/edge.rs", '''use crate::Point;

pub fn on_segment(p: Point, a: Point, b: Point) -> bool {
    (a.0.min(b.0)..=a.0.max(b.0)).contains(&p.0)
        && (a.1.min(b.1)..=a.1.max(b.1)).contains(&p.1)
}
'''),
            ("src/region.rs", '''use crate::{edge::on_segment, Location, Point};

pub fn locate(p: Point, contours: &[Vec<Point>]) -> Location {
    for ring in contours {
        let mut inside = false;
        for pair in ring.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if on_segment(p, a, b) { return Location::Boundary; }
            if (a.1 > p.1) != (b.1 > p.1) && a.0 > p.0 {
                inside = !inside;
            }
        }
        if inside { return Location::Inside; }
    }
    Location::Outside
}
'''),
            ("tests/integration.rs", '''use polygon::{edge::on_segment, region::locate, Location::*};

#[test]
fn diagonal() {
    assert!(!on_segment((1, 1), (0, 0), (4, 2)));
    assert!(on_segment((2, 1), (0, 0), (4, 2)));
}

#[test]
fn courtyard() {
    let rings = [vec![(0, 0), (8, 0), (8, 8), (0, 8)],
                 vec![(2, 2), (6, 2), (6, 6), (2, 6)]];
    assert_eq!(locate((4, 4), &rings), Outside);
    assert_eq!(locate((2, 3), &rings), Boundary);
    assert_eq!(locate((1, 3), &rings), Inside);
}
'''),
        ),
        protected_files=_PROTECTED,
        test_command=_RUST_TEST,
        starter_failure="test courtyard ... FAILED",
        reference_files=(
            ("src/edge.rs", '''use crate::Point;

pub(crate) fn side(p: Point, a: Point, b: Point) -> i128 {
    let dx = |x: i32, y: i32| i128::from(x) - i128::from(y);
    dx(b.0, a.0) * dx(p.1, a.1) - dx(b.1, a.1) * dx(p.0, a.0)
}

pub fn on_segment(p: Point, a: Point, b: Point) -> bool {
    side(p, a, b) == 0
        && (a.0.min(b.0)..=a.0.max(b.0)).contains(&p.0)
        && (a.1.min(b.1)..=a.1.max(b.1)).contains(&p.1)
}
'''),
            ("src/region.rs", '''use crate::{edge::{on_segment, side}, Location, Point};

pub fn locate(p: Point, contours: &[Vec<Point>]) -> Location {
    let mut inside = false;
    for ring in contours {
        for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            if on_segment(p, a, b) { return Location::Boundary; }
            if (a.1 > p.1) != (b.1 > p.1) && (side(p, a, b) > 0) == (b.1 > a.1) {
                inside = !inside;
            }
        }
    }
    if inside { Location::Inside } else { Location::Outside }
}
'''),
        ),
        hidden_tests='''use polygon::{edge::on_segment, region::locate, Location::*};

#[test]
fn wide_coordinates() {
    let (lo, hi) = (i32::MIN, i32::MAX);
    let (a, b) = ((lo, lo), (hi, hi - 1));
    assert!(on_segment(a, a, a));
    assert!(!on_segment(b, a, a));
    assert!(!on_segment((6, 6), (0, 0), (5, 5)));
    assert!(on_segment((0, 0), (hi, hi), a));
    assert!(!on_segment((hi - 1, hi - 2), a, b));
    let mut tri = [vec![a, b, (lo, hi)]];
    for _ in 0..2 {
        assert_eq!(locate((lo + 1, lo + 1), &tri), Inside);
        assert_eq!(locate((hi - 1, hi - 2), &tri), Outside);
        assert_eq!(locate((lo, 0), &tri), Boundary);
        assert_eq!(locate(b, &tri), Boundary);
        tri[0].reverse();
    }
}

#[test]
fn corners_and_intersections() {
    let l_shape = [vec![(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)]];
    assert_eq!(locate((3, 3), &l_shape), Outside);
    assert_eq!(locate((1, 2), &l_shape), Inside);
    let mut rings = vec![vec![(0, 0), (4, 4), (4, 4), (8, 0), (4, -4)]];
    assert_eq!(locate((0, 0), &[]), Outside);
    assert_eq!(locate((-1, 4), &rings), Outside);
    assert_eq!(locate((4, 0), &rings), Inside);
    assert_eq!(locate((2, -2), &rings), Boundary);
    rings.push(vec![(4, -2), (10, -2), (10, 2), (4, 2)]);
    assert_eq!(locate((6, 0), &rings), Outside);
    assert_eq!(locate((9, 0), &rings), Inside);
    assert_eq!(locate((4, 0), &rings), Boundary);
}
''',
    ),
    ControlTask(
        id="ctrl-rs-sandpile",
        language="rust",
        title="Parallel sandpile stabilization",
        prompt=(
            "Repair step and stabilize on a rectangular grid of grains. At the start of each round, "
            "every cell with at least four grains topples exactly once. A toppling removes four "
            "grains and sends one to each of the four orthogonal neighbors. Grains sent off the "
            "grid are lost. All transfers take effect simultaneously. step mutates the grid for "
            "one round and returns (number of topplings, grains lost). stabilize runs until all "
            "cells have fewer than four grains, leaving the final grid in place. Return the number "
            "of rounds with any topplings, total grains lost, and a grid of counts of topplings "
            "per cell. Either dimension may be zero. Inputs have at most 32 rows and 32 columns "
            "and at most 10,000 grains in total. Use only the standard library."
        ),
        files=(
            ("Cargo.toml", cargo_toml("sandpile")),
            ("src/lib.rs", "pub mod round;\npub mod avalanche;\n"),
            ("src/round.rs", '''pub fn step(grid: &mut [Vec<u64>]) -> (u64, u64) {
    let (mut count, mut lost) = (0, 0);
    for y in 0..grid.len() {
        for x in 0..grid[y].len() {
            if grid[y][x] < 4 { continue; }
            grid[y][x] -= 4;
            count += 1;
            if y > 0 { grid[y-1][x] += 1; } else { lost += 1; }
            if y+1 < grid.len() { grid[y+1][x] += 1; } else { lost += 1; }
            if x > 0 { grid[y][x-1] += 1; } else { lost += 1; }
            if x+1 < grid[y].len() { grid[y][x+1] += 1; } else { lost += 1; }
        }
    }
    (count, lost)
}
'''),
            ("src/avalanche.rs", '''use crate::round::step;

pub fn stabilize(grid: &mut [Vec<u64>]) -> (u64, u64, Vec<Vec<u64>>) {
    let mut counts = grid.to_vec();
    for row in &mut counts {
        for cell in row { *cell /= 4; }
    }
    let mut rounds = 0;
    let mut lost = 0;
    loop {
        let (_, spill) = step(grid);
        if spill == 0 { break; }
        rounds += 1;
        lost += spill;
    }
    (rounds, lost, counts)
}
'''),
            ("tests/integration.rs", '''use sandpile::{avalanche::stabilize, round::step};

#[test]
fn adjacent_cells() {
    let mut grid = [vec![4, 3]];
    assert_eq!(step(&mut grid), (1, 3));
    assert_eq!(grid, [vec![0, 4]]);
}

#[test]
fn two_rounds() {
    let mut grid = [vec![4, 3]];
    assert_eq!(stabilize(&mut grid), (2, 6, vec![vec![1, 1]]));
    assert_eq!(grid, [vec![1, 0]]);
}
'''),
        ),
        protected_files=_PROTECTED,
        test_command=_RUST_TEST,
        starter_failure="test two_rounds ... FAILED",
        reference_files=(
            ("src/round.rs", '''pub fn step(grid: &mut [Vec<u64>]) -> (u64, u64) {
    let (mut count, mut lost) = (0, 0);
    let before = grid.to_vec();
    for (y, row) in before.iter().enumerate() {
        for (x, &grains) in row.iter().enumerate() {
            if grains < 4 { continue; }
            grid[y][x] -= 4;
            count += 1;
            if y > 0 { grid[y-1][x] += 1; } else { lost += 1; }
            if y+1 < grid.len() { grid[y+1][x] += 1; } else { lost += 1; }
            if x > 0 { grid[y][x-1] += 1; } else { lost += 1; }
            if x+1 < row.len() { grid[y][x+1] += 1; } else { lost += 1; }
        }
    }
    (count, lost)
}
'''),
            ("src/avalanche.rs", '''use crate::round::step;

pub fn stabilize(grid: &mut [Vec<u64>]) -> (u64, u64, Vec<Vec<u64>>) {
    let mut counts: Vec<_> = grid.iter().map(|row| vec![0; row.len()]).collect();
    let (mut rounds, mut lost) = (0, 0);
    loop {
        for (row, tally) in grid.iter().zip(&mut counts) {
            for (&grains, cell) in row.iter().zip(tally) {
                if grains >= 4 { *cell += 1; }
            }
        }
        let (count, spill) = step(grid);
        if count == 0 { break; }
        rounds += 1;
        lost += spill;
    }
    (rounds, lost, counts)
}
'''),
        ),
        hidden_tests='''use sandpile::{avalanche::stabilize, round::step};

#[test]
fn interior_wave() {
    let mut grid = [vec![0, 3, 0], vec![3, 4, 3], vec![0, 3, 0]];
    let mut first = grid.clone();
    assert_eq!(step(&mut first), (1, 0));
    assert_eq!(first, [vec![0, 4, 0], vec![4, 0, 4], vec![0, 4, 0]]);
    let counts = vec![vec![0, 1, 0], vec![1, 2, 1], vec![0, 1, 0]];
    assert_eq!(stabilize(&mut grid), (3, 4, counts));
    assert_eq!(grid, [vec![2, 1, 2], vec![1, 0, 1], vec![2, 1, 2]]);
}

#[test]
fn rectangle_and_edges() {
    assert_eq!(stabilize(&mut [vec![4], vec![3]]), (2, 6, vec![vec![1], vec![1]]));
    let mut grid = [vec![11, 3, 1], vec![3, 7, 4]];
    assert_eq!(stabilize(&mut grid), (6, 21, vec![vec![3, 2, 1], vec![2, 3, 2]]));
    assert_eq!(grid, [vec![3, 2, 1], vec![1, 1, 0]]);
    let mut one = [vec![9]];
    assert_eq!(step(&mut one), (1, 4));
    assert_eq!(one, [vec![5]]);
    assert_eq!(stabilize(&mut one), (1, 4, vec![vec![1]]));
    assert_eq!(one, [vec![1]]);
    assert_eq!(stabilize(&mut one), (0, 0, vec![vec![0]]));
    assert_eq!(stabilize(&mut []), (0, 0, vec![]));
    assert_eq!(stabilize(&mut [vec![], vec![]]), (0, 0, vec![vec![], vec![]]));
}
''',
    ),
)
