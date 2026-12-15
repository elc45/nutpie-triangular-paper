//   #import "eight-schools-markov-expanded.typ": eight-schools-markov
//   #figure(eight-schools-markov, caption: [...]) <fig:eight-schools-markov>
#import "@preview/cetz:0.3.4"

#let _r = 0.42      // node radius
#let _J = 8         // number of schools
#let _dx = 1.25     // horizontal spacing between schools

// Random-variable node (shaded if observed)
#let _node(pos, label, observed: false) = {
  import cetz.draw: *
  circle(pos, radius: _r, stroke: 0.8pt,
    fill: if observed { luma(200) } else { white })
  content(pos, label)
}

// Undirected edge from a to b, trimmed to the node borders
#let _uedge(a, b) = {
  import cetz.draw: *
  let (ax, ay) = a
  let (bx, by) = b
  let dx = bx - ax
  let dy = by - ay
  let d = calc.sqrt(dx * dx + dy * dy)
  let ux = dx / d
  let uy = dy / d
  line((ax + ux * _r, ay + uy * _r), (bx - ux * _r, by - uy * _r),
    stroke: 0.7pt)
}

#let eight-schools-markov = cetz.canvas(length: 1cm, {
  import cetz.draw: *

  // Positions (named p-* so they don't shadow the math symbols mu, tau, ...)
  let p-mu  = (-2.0, 3.6)
  let p-tau = ( 2.0, 3.6)
  let p-theta(j) = ((j - (_J + 1) / 2) * _dx, 1.6)
  let p-y(j)     = ((j - (_J + 1) / 2) * _dx, 0.0)

  // Edges first, so nodes are drawn on top of them
  _uedge(p-mu, p-tau)
  for j in range(1, _J + 1) {
    _uedge(p-mu, p-theta(j))
    _uedge(p-tau, p-theta(j))
    _uedge(p-theta(j), p-y(j))
  }

  // Nodes
  _node(p-mu, $mu$)
  _node(p-tau, $tau$)
  for j in range(1, _J + 1) {
    _node(p-theta(j), $theta_#j$)
    _node(p-y(j), $y_#j$, observed: true)
  }
})