// Eight Schools hierarchical model (centered parameterization)
//   Column 1: directed graphical model (Bayesian network, plate notation)
//   Column 2: Markov network G (moralized, undirected graph)
//   Column 3: model specification
// Requires CeTZ (fetched automatically by Typst / Typst web app).
//
// Usage:
//   #import "eight-schools-figure.typ": eight-schools-model
//   #figure(eight-schools-model, caption: [...]) <fig:eight-schools>
#import "@preview/cetz:0.3.4"

// ---------- Shared drawing helpers ----------
#let _r = 0.5        // node radius
#let _dot-r = 0.08   // radius for fixed/known quantities

// Random-variable node (shaded if observed)
#let _node(pos, label, observed: false) = {
  import cetz.draw: *
  circle(pos, radius: _r, stroke: 0.8pt,
    fill: if observed { luma(200) } else { white })
  content(pos, label)
}

// Edge from a to b, trimmed to the node borders (arrow unless undirected)
#let _edge(a, b, ra: _r, rb: _r, directed: true) = {
  import cetz.draw: *
  let (ax, ay) = a
  let (bx, by) = b
  let dx = bx - ax
  let dy = by - ay
  let d = calc.sqrt(dx * dx + dy * dy)
  let ux = dx / d
  let uy = dy / d
  line(
    (ax + ux * ra, ay + uy * ra),
    (bx - ux * rb, by - uy * rb),
    stroke: 0.8pt,
    mark: if directed { (end: "stealth", fill: black) } else { none },
  )
}

// Plate over schools j = 1..8
#let _plate(lo, hi) = {
  import cetz.draw: *
  rect(lo, hi, stroke: 0.8pt, radius: 0.1)
  content((hi.at(0) - 0.1, lo.at(1) + 0.1),
    text(size: 0.85em)[$j = 1, dots, 8$], anchor: "south-east")
}

// Positions (named p-* so they don't shadow the math symbols mu, tau, ...)
#let _p-mu    = (-1.2, 3.0)
#let _p-tau   = ( 1.2, 3.0)
#let _p-theta = ( 0.0, 1.5)
#let _p-y     = ( 0.0, 0.0)
#let _p-sigma = ( 1.6, 0.0)

// ---------- Column 1: Bayesian network (DAG) ----------
#let _dag = cetz.canvas(length: 1cm, {
  import cetz.draw: *

  _plate((-0.9, -0.85), (2.45, 2.25))

  _node(_p-mu, $mu$)
  _node(_p-tau, $tau$)
  _node(_p-theta, $theta_j$)
  _node(_p-y, $y_j$, observed: true)

  // Known standard error sigma_j (fixed constant)
  circle(_p-sigma, radius: _dot-r, fill: black, stroke: none)
  content((_p-sigma.at(0), _p-sigma.at(1) + 0.35), $sigma_j$)

  _edge(_p-mu, _p-theta)
  _edge(_p-tau, _p-theta)
  _edge(_p-theta, _p-y)
  _edge(_p-sigma, _p-y, ra: _dot-r)
})

// ---------- Column 2: Markov network G (moral graph) ----------
// Undirected edges: mu - theta_j, tau - theta_j, theta_j - y_j, and the
// moralizing edge mu - tau (co-parents of theta_j). sigma_j is a known
// constant, not a random variable, so it is not a node of G.
#let _markov = cetz.canvas(length: 1cm, {
  import cetz.draw: *

  _plate((-0.9, -0.85), (2.45, 2.25))

  _node(_p-mu, $mu$)
  _node(_p-tau, $tau$)
  _node(_p-theta, $theta_j$)
  _node(_p-y, $y_j$, observed: true)

  _edge(_p-mu, _p-tau, directed: false)
  _edge(_p-mu, _p-theta, directed: false)
  _edge(_p-tau, _p-theta, directed: false)
  _edge(_p-theta, _p-y, directed: false)
})

// ---------- Column 3: model specification ----------
// Inline math in a small grid (a display equation would stretch to full
// page width and pick up an equation number).
#let _spec = grid(
  columns: (auto, auto, auto),
  column-gutter: 0.4em,
  row-gutter: 0.8em,
  align: (right, center, left),
  $mu$,      $tilde.op$, $cal(N)(0, 5)$,
  $tau$,     $tilde.op$, $"Half-Cauchy"(0, 5)$,
  $theta_j$, $tilde.op$, $cal(N)(mu, tau)$,
  $y_j$,     $tilde.op$, $cal(N)(theta_j, sigma_j)$,
)

// ---------- Exported figure body ----------
#let eight-schools-model = grid(
  columns: (auto, auto, auto),
  column-gutter: 1.5em,
  align: horizon,
  _dag, _markov, _spec,
)