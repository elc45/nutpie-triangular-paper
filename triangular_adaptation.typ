#set document(title: "Triangular transport adaptation in nutpie", author: "Adrian Seyboldt")

#set page(
  paper: "a4",
  numbering: "1",
)
#set par(justify: true)

#set text(
  font: "Libertinus Serif",
  size: 11pt,
)

#set math.equation(numbering: "(1)")

#set par(first-line-indent: (amount: 1em, all: true))

#show ref: it => {
  let eq = math.equation
  let el = it.element
  // Only modify references to equations
  if el != none and el.func() == eq {
    link(el.location(), numbering(
      el.numbering,
      ..counter(eq).at(el.location())
    ))
  } else {
    it
  }
}

#show heading: set block(above: 1.6em, below: 1em)

#import "split_figure.typ": split-figure
#import "transformer_figure.typ": slice-figure, conditioner-diagram
#import "fill_figure.typ": fill-figure
#import "bench_figure.typ": bench-figure
#import "eight-schools.typ": eight-schools-model

#let inner(x, y) = $lr(angle.l #x, #y angle.r)$

#show: body => {
  if not body.has("children") { return body }
  let out = ()
  let after-eq = false
  for c in body.children {
    if after-eq {
      if c.func() == parbreak {
        after-eq = false
      } else if c.func() != label and c.func() != metadata and c != [ ] {
        out.push(h(-1em)) // must match first-line-indent amount
        after-eq = false
      }
    }
    out.push(c)
    if c.func() == math.equation and c.block { after-eq = true }
  }
  out.join()
}

#align(center)[
  #title[Triangular transport adaptation in #text(size: 1em)[`nutpie`]]
]

= Introduction

Previous work @seyboldt2026 showed how minimizing a Fisher divergence can lead to improved linear preconditioners for Hamiltonian Monte Carlo (HMC) sampling. That work developed three classes of affine preconditioners targeting the Fisher objective, varying in complexity: diagonal, dense, and "low-rank plus diagonal". Generalizations to nonlinear preconditioners are straightforward in principle: we simply replace the linear transformation by any function with a traceable Jacobian determinant. For instance, _normalizing flows_ are neural networks whose architecture is restricted so that every layer is a bijection with a closed-form inverse and the Jacobian determinants are easily calculable. While arbitrarily dropping in a normalizing flow can work to some extent, as the flow becomes more flexible --- i.e., complex in its parametrization ---, more warmup draws are needed to fit it reasonably. It also becomes more expensive to use. An ideal flow is thus one which is flexible enough to capture the geometries of the target distribution which cause HMC to struggle, while also being as structurally simple as possible. 

It turns out that the curvature in a model's posterior often arises from the dependence structure of a small subset of its constituent parameters. And, what's more, this structure is deducible from the Hessian of the model's log density function. Specifically, the structural sparsity of the Hessian encodes which model parameters are conditionally independent. If an entry of the Hessian $H_(i j) := (partial^2U) / (partial y_i partial y_j)$ of a negative log density $U(y):=-log p(y)$ is equal to 0, then this means that $U(y)=f(y_i, y_(-i j)) + g(y_j, y_(-i j))$ for some $f$ and $g$. $p(y)$ then factorizes as 
$
  p(y) prop e^(-f(y_i,...)) dot e^(-g(y_j,...))
$ 
which is the definition of conditional independence.

In many models, the vast majority of entries in the Hessian are everywhere zero. Viewing our ideal preconditioner as a function which disentangles dependencies, this fact dramatically reduces the minimum number of flow parameters required for a successful preconditioning flow for a large class of models. We will develop this framework first in the context of linear maps and then generalize it to nonlinear transformations.

= Triangular linear maps
Let's start by assuming a $d$-dimensional Gaussian distribution, with mean
$mu$ and precision $Q := Sigma^(-1)$, over a vector of parameters $y = (y_1,...,y_d)^top$. The Gaussian precision matrix has a nice property that $Q_(i j) = 0$ when $y_i perp y_j | y_(-(i,j))$ (conditional independence). It will be useful shortly to also represent our Gaussian as a graph $G$ with a set of nodes $y_i$ and a set of edges $E(G)$ where $(y_i,y_j) in E(G)$ when $Q_(i j) != 0$.

The standard target of preconditioning is a linear map $F^(-1)$ that transforms the posterior into a standard normal distribution.#footnote[We write our desired map as an inverse following the framework in @seyboldt2026, where the target density $p_cal(T)$ is considered as the pushforward measure of a standard normal, $p_cal(A)$. We can then speak about the map between the eponymous spaces $F: cal(A) -> cal(T)$. HMC with the identity metric on $p_cal(A)$ is equivalent to HMC on $cal(T)$ with the metric pushed forward by $F$ (@seyboldt2026, Appendix B).] Any factorization $L^top L = Q$ gives a linear map $F(x) = L^(-1) x + mu$ whose inverse does this. By restricting $L$ to be lower triangular with a positive diagonal, the choice becomes unique, and $L^top L = Q$ is the (reversed) Cholesky factorization of $Q$. 

We can write $L = D (I - B)$, with $D$ positive diagonal and $B$ strictly lower triangular, and read off our preconditioner $F^(-1)(y) = D (I - B) (y - mu)$ row by row: letting $"Affine"(sigma, nu)(y) := sigma y + nu$, we can evaluate $F^(-1)$ at each entry of $y$ as
$
  F^(-1)(y)_i = "Affine"(sigma_i, nu_i)^(-1)(y_i), quad
  sigma_i = D_i^(-1), quad
  nu_i = mu_i + sum_(j < i) B_(i j) (y_j - mu_j).
$<eq:affine-map>
Note that the transformation of each successive entry is a linear combination of previous entries. Recall $F^(-1)$ transforms $y$ such that $F^(-1)(y)_i tilde cal(N) (0, 1)$. Thus $B_(i j)$ can be interpreted as a coefficient in the regression
$
y_i = mu_i + sum_(j<i) B_(i j) y_j + epsilon, quad epsilon tilde cal(N)(0,D_i^(-2))
$
This interpretation plainly shows that $B_(i j)$ is zero exactly when $y_i perp y_j | (y_(< i) backslash y_j)$. If $B_(i j) != 0$, then we say that the parameter $y_j$ is a _parent_ of parameter $y_i$. We denote the set of parents of $y_i$ by
$
  P(i) := {j < i : B_(i j) != 0}.
$<def:parents> 
Equivalently, this process calculates each marginal conditional density in the factorization
$
p(y_1,y_2,dots,y_d) = p(y_1)p(y_2|y_1)p(y_3|y_2,y_1)...p(y_d|y_(-d)).
$<eq:factorization>
$P(i)$ is the set of entries which must be conditioned on at $p(y_i|dot)$.
Note that $Q_(i j) = 0$ implies $y_i perp y_j | y_(-(i,j))$, but it does _not_
imply that $y_i perp y_j | (y_(< i) backslash y_j)$. This means
that entries $B_(i j)$ can be nonzero even when $Q_(i j) = 0$. To understand where
these extra nonzero entries of $B_(i j)$ appear, we can look under the hood of the successive marginalization process.

To get from the joint distribution of $y$ to the marginal distribution of $y_(-d)$, we integrate out the last parameter
$y_d$. The precision of this marginal distribution is the $d-1 times d-1$ Schur complement of $y_d$ in $Q$:
$
  Q' := Q_(< d, < d) - Q_(< d, d) Q_(d, < d) \/ Q_(d d).
$
For two variables $y_z, y_w$, their marginal precision entry is 
$
 Q'_(z w) = Q_(z w) - Q_(z d) Q_(w d) \/ Q_(d d).
$
If either of $Q_(z d)$ or $Q_(w d)$ was zero, then the correction term $Q_(z d) Q_(w d) \/ Q_(d d)$ is zero and $Q'_(z w)=Q_(z w)$. 
But if both are connected to $y_d$ in $G$, then $Q'_(z w)$ is nonzero and 
thus $G'$ has an edge between $y_z$ and $y_w$.
If we keep going and integrate out $y_d, y_(d-1),
dots, y_(i+1)$, we get the graph of the marginal of $y_1, dots, y_i$, and the nonzero
edges from $y_i$ to $y_(< i)$ in its associated graph connect its parents:
$
  P(i) = {j < i : (y_i, y_j) in E(G) union "fill"},
$
where _fill_ is the set of new edges introduced during the successive marginalization process. 
This process is exactly what is known as the _symbolic_ phase of a
sparse Cholesky factorisation: $L$ is the Cholesky factor of $Q$ with the
parameters eliminated from last to first, and the extra nonzeros at $B_(i j)$ where 
$Q_(i j) = 0$ correspond to the fill.

= Choosing the order

If $Q$ is dense, then $L$ will have $d (d+1) \/ 2$ nonzero values, which, for sufficiently large models, is too many entries for it to be computationally efficient to use at each MCMC draw. But let us consider the case in which $Q$ is sparse. We showed that a fixed $Q$ has a unique $L$. But the joint distribution of $y$ is invariant to the ordering of its constituent entries and, in fact, the number of nonzero values in $L$ is heavily dependent upon the choice of ordering of this factorization @eq:factorization. A Gaussian whose precision is represented by a star-shaped graph is the simplest illustration of this phenomenon. This graph consists of a "hub" node $h$ that is connected to "leaf" nodes $ell_1, dots, ell_k$, which are not connected to each other. If we factorize the joint distribution as 
$
p(h)p(ell_1 | h) dots p(ell_k | h),
$
each consecutive multiplicand must be conditioned on only one element, $h$. If $h$ comes last, on the other hand, it is integrated out first. This connects all the leaves with each other and we get
$
p(ell_1)p(ell_2 | ell_1) dots p(ell_k | ell_(1 : k-1))p(h | ell_(1:k)).
$
Here, a leaf $ell_j$ has all earlier leaves as parents,
and we have $k (k-1) \/ 2$ extra non-zero entries in $L$.

#[
#show figure.caption: set text(size: 8pt)
#figure(
  fill-figure,
  caption: [
    Sparsity pattern of the triangular factor for a star with $k = 6$ leaves. Row $i$ shows the
    parents of parameter $i$. Black: diagonal and edges of $G$, gray: fill. With the hub first
    there is no fill. With the hub last, integrating it out first connects all leaves, and every
    leaf gets all earlier leaves as parents.
  ],
  placement: auto,
) <fig:fill>
]

Since the joint distribution of $y$ is invariant to the ordering of its constituent entries, this permits us to seek an assignment of $(y_i, y_j, ...)$ to $(0,...,d)$ such that the factorization
$
p(y_1,dots,y_d) = p(y_i)p(y_j|y_i)p(y_k|y_j,y_i)...p(y_l|y_(-l))
$<eq:anyfactorization>
has the sparsest corresponding $L$. This is the problem treated by a well-developed theory of sparse Cholesky factorizations. Algorithms computing standard "fill-reducing" orderings are provided in software libraries such as METIS and AMD (@metis, @amd).

= Nonlinear triangular maps

We showed that the reverse-order Cholesky factor of the precision matrix of a Gaussian is a lower-triangular 
linear function which preconditions it to have covariance $I$. Triangular 
transport maps @ramgraber2026 generalize this
construction to arbitrary (within reason) posteriors and nonlinear maps. A triangular
map is one of the form
$
  F^(-1)(y) = (S_1 (y_1, y_P(1)), dots, S_d (y_d, y_P(d))),
$
where $P(i)$ are a set of indices $j < i$. The reverse Cholesky factor is the map 
where $y_(P(i))$ are the parents $P(i)$ as defined in @def:parents, and $S_i$ is the map in @eq:affine-map.
For any absolutely continuous density with a given variable order, imposing the constraint that $S_i$ be monotone in its first argument yields exactly one such transformation which maps that density to a standard normal distribution.#footnote[See @ramgraber2026 for a proof. The argument begins by observing that the CDF is the unique monotone function mapping a density of a scalar-valued random variable to the uniform distribution on [0,1]. A map from $pi$ to $eta$ is then the composition $F^(-1)_(eta) circle F_(pi)$, which is also monotone. Uniqueness follows from observing that using any other density besides the uniform does not change the resulting map.] Clearly, the number of parameters in the map is a function of $sum_i |P(i)|$.

Similarly, the graph $G$ we used to represent multivariate Gaussian distributions in the previous section also has a generalization to any probabilistic graphical model, in what is known as the _Markov network_ of the model. The nodes of this graph are the model parameters, and edges represent pairwise conditional dependence. The sparsity pattern of the Hessian corresponds exactly to the Markov network; if an entry $(i, j)$ in the Hessian of $log p_cal(T)$ has a nonzero entry anywhere in parameter space, then variables $y_i$ and $y_j$ in the Markov network must be connected. The concept of fill also transfers directly: these are the edges that are added to the Markov network  during the process of successive marginalization. (@3291125.3309628)

Motivated by the sparse Cholesky factorization literature, `nutpie`'s triangular transport feature learns a triangular map $F^(-1): cal(T) -> cal(A)$ from the target measure to a standard normal. It uses the structural sparsity of the Hessian to derive a parameter ordering for $F^(-1)$ which requires a small number of map parameters. The sparsity pattern is determined from the Hessians at four randomly sampled points before any sampling.

Our star-graph example above motivates the principle that parameters that interact with 
many others should come early in the factorization. Hierarchical scale parameters are a 
typical example. In the Markov network of the famous "centered Eight Schools" model, 
each $theta_j$ is connected to $mu$ and $log tau$, and $mu$ to
$log tau$ (@fig:eight-schools). Thus with the order $log tau, mu, theta_1, dots, theta_8$ 
there is no fill at all: $P(mu) = {log tau}$ and $P(theta_j) = {log tau, mu}$.

We will later see that the order has further consequences in the non-linear
case, where it can also influence how complex the non-linear maps are. For this
reason, `nutpie` supports overrides, that allow users to force important
hyperparameters to come first in the elimination order, even if it increases
fill-in.

The parameter order also determines how sequential the forward map $F$ is. The inverse $F^(-1)$ is always fully parallelizable across variables; the entire vector $y$ is the input, so all its entries are available. But in evaluating $F$ itself, the computation of $y_i=F(x)_i$ requires $y_P(i)$. The _level_ of a parameter is 0 if it has no parents, and otherwise one more than the largest level among its parents. The number of levels a model has is the parallel depth of evaluating $F$. The Eight Schools model has three.

#[
#show figure.caption: set text(size: 8pt)
#figure(
  eight-schools-model,
  caption: [
    The Directed Acyclic Graph (DAG, left), undirected Markov network (middle), and 
    generative process (right) of the centered "Eight Schools" model. The edge between
    $mu$ and $tau$, present in the Markov network but absent from the DAG, indicates that there is at least one variable in the model that,
    when conditioned on, introduces a dependency between $mu$ and $tau$. For instance,
    $p(mu | y, theta) != p(mu | y, theta, tau)$.
  ],
  placement: auto,
) <fig:eight-schools>
]

We split $S_i$ into two parts: a
scalar monotone function $T_i$, which we call the _transformer_, and a conditioner
$C$ that computes the coefficients of $T$ from the parents of $y_i$:
$
  S_i (y_i, y_P(i)) = T(y_i; C_i (y_P(i)).
$
In `nutpie`'s flow architecture, $C$ is in fact the sum of several components $C_k$ whose outputs add
together to give the transformer coefficients:
$C (i, y_P(i)) = sum_k C_k (i, y_P(i))$. See @fig:slices.

#[
#show figure.caption: set text(size: 8pt)
#figure(
  slice-figure,
  caption: [
    One row of a triangular map, with parent $y_1$ and child $y_2$. Each slice $y_1 = c$ of the
    target (left; ridges are the conditional densities $p(y_2 | y_1 = c)$) gets its own monotone
    transformer (middle, same colour), with coefficients $pi(c)$ chosen by the conditioner. Here the location
    is quadratic in $y_1$, the log-scale linear (a scale skip) and the skewness constant. Every
    slice is mapped to the same standard normal (right).
  ],
  placement: auto,
) <fig:slices>
]

= Choosing the transformer and conditioner

We can control the expressivity of the preconditioner by making choices about the transformer and the conditioner. `nutpie` supports four transformer types: `affine`, and three extensions from the sinh-arcsinh family: (`sas`, `asymmetric_sas`, `tangent_sas`). Since these are parametrized differently, we will use $pi_i$ to refer to the parameters of the transformer acting on $y_i$. Each transformer keeps a location parameter $m$ and a scale parameter, $s$. 

With a conditioner that is expressive enough, `affine` can already capture a lot of structure, but long or asymmetric tails in the marginals of $y_i$ are often a problem. The sinh-arcsinh family adds skewness and tail-weight coefficients to alleviate this.  In the affine case, the transformer is an inverse affine map, and the conditioner is a linear function of the parents:
$
  T_"aff" (y; m, s) = "Affine"(e^s, m)^(-1)(y) = e^(-s) (y - m), \
  C_i (y_P(i)) = (m_i, s_i) = (mu_i + sum_(j in P(i)) B_(i j) (y_j - mu_j), -log d_i).
$

The coefficients $B$ of an optimal $T_"aff"$ would be the off-diagonal entries of the reversed-order Cholesky factor of the empirical precision.

A single `sas` layer is a smooth, monotone map built by applying `asinh`, affinely changing its output, and applying `sinh` again. In the generative direction --- from an adapted value $x$ to a target value $y$ --- it is
$
  T_"sas" (x; pi) := T(x; m, s, alpha, beta, nu) = m + 2 s / gamma sinh(gamma "asinh"((x - nu) / 2) + 2 log delta), \
  gamma = exp("asinh"(alpha)), quad delta = exp("asinh"(beta)), quad
  s = exp(kappa "asinh"(sigma / kappa)).
$
Here $m$ and $nu$ are output and input shifts, $s$ is a positive scale, $gamma$ controls tail weight, and $delta$ controls skewness. $kappa$ is a fixed hyperparameter that prevents exponential blowup of the scale for large inputs. By default, $kappa = 3$. $T_"sas"^(-1)$ is monotone in $y$, and setting all parameters to zero gives $T_"sas"^(-1)(y) = y$. Stacking `sas` layers composes these monotone shape changes. 

Using `asymmetric_sas` allows the tail weight parameter $gamma$ to differ on either side of a center, while `tangent_sas` uses an alternative centered parameterization of the skew and tail weight.

The conditioner $C$ computes $pi_i$ as a function of $y_P(i)$. $C$ is a sum of three terms: a constant, a linear function of $y_P(i)$, and a small Multi-Layer Perceptron (MLP). The linear function can be split into location and scale "skip" layers, which bypass the MLP to directly add linear functions of $P(i)$ to $m_i$ and $s_i$, respectively. See @fig:conditioner. 

#[
#show figure.caption: set text(size: 8pt)
#figure(
  conditioner-diagram,
  caption: [
    A conditioner computing the parameters of a `sas` transformer as the sum of the outputs of a location skip (only affecting $m_i$), a scale skip (only affecting $s_i$) and an MLP. The transformer then maps $y_i$ to $x_i$.
  ],
  placement: auto,
) <fig:conditioner>
]

All learned parameters of the conditioners are regularized towards zero via their own ridge penalties added to the loss function, which we describe in the following section.

@seyboldt2026 discusses the so-called "Chicken-and-Egg" problem of preconditioning MCMC: a good preconditioner requires good draws, but good draws require a good preconditioner. Similarly, the number of draws required to fit a preconditioner scales with the complexity of the preconditioner. We deal with this problem in a similar "bootstrapping" method as in @seyboldt2026. We begin with a simple preconditioner, use this to get some reasonable draws, and gradually increase the complexity of the flow. The MLPs start with outputs close to zero. The first fits of a new flow fit only the sparse linear components of the conditioner, and later fits add the rest, starting from the identity in those directions.

= Optimization

Finding a stable way to optimize the parameters $theta$ of these maps was the main challenge of this method. At a given iteration of the warmup phase, we have a set of draws $y^((k))$ and corresponding scores $beta^((k))$, and we want to fit the map $F_theta$ to minimize the estimate of the Fisher divergence from $q ~ cal(N)(0,I)$:
$
  hat(D)_F (p_cal(A) \| q) =
  1 / N sum_k norm(r^((k)))^2
  := 1 / N sum_k norm(alpha^((k)) + x^((k)))^2,
  quad
  x^((k)) = F^(-1)(y^((k)))
$<eq:resids>
where
$
  alpha^((k)) = partial_x log p_cal(A)(x^((k)))
  = J_F (x^((k)))^top (beta^((k)) - g^((k))),
  quad
  g^((k)) = partial_y log abs(det J_(F^(-1))(y^((k))))
$ <scores>

The conditioner parameters of $F^(-1)$ can be optimized with first-order methods like Adam or L-BFGS, but these tend to stall long before attaining a good minimum. But we can make more use of the problem structure. Our loss function is the norm of the residual vector $r$, as measured in the Euclidean metric. (We use this metric since $p_(cal(A)) ~ cal(N)(0,I)$, and the standard normal defines the Hamiltonian on $cal(A)$.) By pulling this metric back along the map $phi.alt: theta -> r$, we obtain a natural metric $cal(J)^top cal(J)$ on $theta$-space, with $cal(J) = partial phi.alt = (partial r) / (partial theta)$. This defines a natural gradient on $theta$-space. One step in the direction of this gradient is one iteration of the Gauss-Newton algorithm. We use the Levenberg-Marquardt (LM) algorithm, a Gauss-Newton variant. At each step, LM solves the linear system 
$
(cal(J)^T cal(J) + lambda D) delta = -cal(J)^T r
$
for $delta$, and sets $theta <- theta + delta$. The damping term $lambda$ is initialized to 0.1 and updated. $D$ is set to the diagonal of $cal(J)^T cal(J)$. Even for moderate problem sizes, $cal(J)^T cal(J)$ is too large to store, so we use the conjugate gradients method to solve this system. It also has a natural block structure, where all entries corresponding to conditioner parameters for one model variable form a block. These blocks are small enough to store, and we use them as block-Jacobi preconditioners for the conjugate gradient solve.

= Implementation

The loss function itself already contains the Jacobian of $F$, so the gradients of the loss with respect to the parameters of $F$ use second order information. As the loss function also makes heavy use of ragged arrays, it is not well-suited to current autodiff frameworks like JAX. We used a combination of hand-written JAX code as reference and partially LLM-generated code for the derivatives in Rust.

=== Residual evaluation
As mentioned earlier, the cost and parallelizability of $F$ depends heavily on the direction of evaluation: $F^(-1)$ can be evaluated fully in parallel, but $F$ is at least partially sequential in nature. A naive evaluation of the residuals @eq:resids involves both directions: to evaluate @scores we need to map the posterior draws from $cal(T)$ to $cal(A)$, and we also need to apply the transposed Jacobian of $F$ to the target scores $beta$ to get the scores $alpha$ on $cal(A)$. To avoid a pass through $F$ for $J_F$, we instead compute the sparse Jacobian $J_(F^(-1))$ during the pass through $F^(-1)$ that is done to compute $x^((k))$. Since $J_F = J_(F^(-1))^(-1)$, we can compute $alpha$ in @scores as the solution to the sparse triangular system 
$
J_(F^(-1))^(top) alpha = beta - g.
$

=== Gauss-Newton evaluation
In addition, we need diagonal blocks of the full
Gauss-Newton matrix. Let $theta_i$ represent the parameters of the conditioner for $y_i$. The Gauss-Newton block for $theta_i$ is 
$
cal(J)(theta_i)^top cal(J)(theta_i) = (1 / N) sum_(k=1)^N (B^((k)))^top Sigma^((k))_[S(i), S(i)] B^((k)),
$<eq:blockgn> where 
$
Sigma^((k)) := (J_(F^(-1))^top J_(F^(-1)))^(-1), quad B^((k)) := (J_(F^(-1))^top (partial r^((k))) / (partial theta_i))_(S(i))
$ where $S(i)$ are the indices ${i union P(i)}$. Note that $J_(F^(-1))$ depends on $theta$, and therefore cannot be reused across LM iterations.

Takahashi's equations (@takahashi1973formation, @erisman1975computing) provide a method of computing the "selected inverse" $Sigma^((k))_[S(i), S(i)]$ while avoiding inverting anything other than the diagonal of $J_(F^(-1))$. Let $delta_i$ be the $i$th diagonal entry of $J_(F^(-1))$. We have the matrix identity $J_(F^(-1)) Sigma = J_(F^(-1))^(-top)$. Since $J_(F^(-1))$ is lower triangular, $J_(F^(-1))^(-top)$ must be upper triangular, implying $(J_(F^(-1))^(-top))_(i j)= 1 / delta_i  (bb(1)[i = j])$ for $j <= i.$ Therefore
$
(J_(F^(-1)) Sigma)_(i j) = delta_i Sigma_(i j) + sum_(p in P(i))(J_(F^(-1)))_(i p) Sigma_(p j) = 1 / delta_i  (bb(1)[i = j])
$<eq:takahashi>
The first equality holds by the rules of matrix multiplication. Solving the second equality for $Sigma_(i j)$ gives the recurrence
$
  Sigma_(i q) = -1 / delta_i sum_(p in P(i)) (J_(F^(-1)))_(i p) Sigma_(p q) quad (q in P(i))\
  Sigma_(i i) = 1 / delta_i (1 / delta_i - sum_(p in P(i)) (J_(F^(-1)))_(i p) Sigma_(i p)),
$
beginning with $i=1$. This trick makes the LM steps tractable.

= Determining Hessian sparsity

For models with log density functions written in JAX (e.g., PyMC models compiled with `backend='jax'`), sparse Hessian computation is provided by the `asdex` library (@asdex) which detects sparsity using the `jaxpr` intermediate representation of the function. For Stan models, no such computational graph exists, therefore computing the Hessian directly requires $d$ Hessian-vector products (HVPs) for a model with $d$ parameters. This is prohibitively expensive when $d$ is large. We instead implement Bloom filter scheme of @hovland2026 by hand. The default number of HVPs is $m = 32 ceil log_2 d ceil.r$. They are done stochastically by generating vectors $v_i$ for $i in 1:m$ and computing $H v$. This returns a set of $m$ rows. Each resulting row $i$ has a set of candidate columns $J$, where $H_(i j)$ might be nonzero if $j in J$. Candidates $H_(i j)$ are discounted when $H_(j i)$ is not a candidate. The columns of $H$ are then colored such that no row contains candidates of the same color. (This is equivalent to a coloring of the column intersection graph.) Once each column is colored, we run one more HVP for each color, where $v$ is the vector where $v_j = 1$ if column $j$ is of that color, else 0. Since by construction each Hessian row has at most one candidate, each entry of the outputs of the second-round HVPs is a Hessian entry. Those which are zero can be identified explicitly.

== Typical sparsity patterns

todo: what if the posterior is not sparse? We are allowed to lie about
the sparsity. This is a common method in spatial models, but here it doesn't
affect the posterior draws, only the efficiency of the sampler.

We need model specific information about the model, for instance
the spatial distance between points that correspond to parameters.

= Evaluation (llm written)

We compare the triangular flow adaptation (`flow`) with `nutpie`'s default
diagonal mass matrix adaptation (`diag`) on 24 models with 3 to 2907
parameters: 23 from posteriordb and a stochastic volatility model written in
PyMC. Most of them are the models we excluded from the evaluation of the linear
preconditioners in @seyboldt2026, because
none of the samplers we compared there converged on them. We did not pick the
models by how well the flow does on them, to avoid cherry-picking, and the set
contains several models that no adaptation of a single map can fix, like
multimodal mixtures.

Each model is sampled with 4 chains and 3000 warmup draws, once with NUTS
(maximum tree depth 10) and once with WALNUTS (maximum tree depth 6, up to 8
step size halvings), all with the exact normal trajectory from @fig:split, and
a single seed per configuration. All runs are on a 12 core AMD EPYC (Zen 5)
machine (Scaleway STANDARD3-X12C-48G). We report the minimum bulk ESS over all
parameters, divided either by the total number of gradient evaluations
including warmup, or by the total wall time of sampling including the flow fits
(@fig:bench). We count a run as converged if the maximum $hat(R)$ over all
parameters is at most 1.01.

#figure(
  bench-figure,
  caption: [
    Minimum bulk ESS per 1000 gradient evaluations (left) and per second of wall
    time (right), both including warmup. Each model has a row for WALNUTS with
    maximum tree depth 6 (upper) and NUTS with maximum tree depth 10 (lower), and
    the number in brackets is its dimension. Hollow markers are runs with
    $hat(R) > 1.01$, whose ESS is not trustworthy.
  ],
  placement: auto,
) <fig:bench>

*Reliability.* With diagonal adaptation 12 of the 48 runs converge, with the
flow 29. Every run that converges with the diagonal mass matrix also converges
with the flow. Of the 19 runs where the flow fails, 10 are on models it cannot
be expected to fix: the three mixture models, which are multimodal, the
motorcycle splines model, and the Poisson GLMM, where both adaptations diverge
on every draw with WALNUTS. Eight of the other nine miss the threshold narrowly,
with $hat(R)$ between 1.010 and 1.035, and only the motorcycle GP with WALNUTS
is clearly not converged ($hat(R) = 1.13$). On several models the flow turns a
sampler that does not mix at all into a usable one: on pilots, the UK drivers
state space model, diamonds, election88 and stochastic volatility the diagonal
mass matrix ends with an ESS between 5 and 25 in at least one configuration,
while the flow converges in at least one configuration with an ESS between 700
and 4700.

*Cost per gradient.* In the 29 converged flow runs the flow gives between 2 and
almost 3000 times the ESS per gradient of the diagonal mass matrix, with a
median of 34. After adaptation a draw costs 3 to 11 gradient evaluations with
the flow, compared to up to 745 with the diagonal mass matrix, and because
trajectories become short early in warmup, the flow also uses fewer gradient
evaluations during warmup in 43 of the 48 runs, despite the additional draws
the fits need.

*Wall time.* The gain per gradient is paid for with the time it takes to fit the
flow. In the converged flow runs the median gain in ESS per second is a factor
of 5.7, but in 8 of the 29 the flow is slower. On small models with cheap
gradients the fits dominate: on non-centred eight schools and surgical the
flow runs take under a second, but diagonal adaptation is done in about 0.1
seconds. The most expensive case is the hierarchical 2PL model on the SAT data,
whose 669 parameters have about 39000 edges in $G$. Diagonal adaptation already
converges there with NUTS in 36 seconds, while the flow takes about 20 minutes.
On the harder models the flow is far ahead: up to 490 times the ESS per second
on diamonds, 30 to 290 times on election88, where the flow is also faster in
absolute terms, and 45 to 160 times on stochastic volatility.

*Centring.* With the flow, the centred eight schools parametrization is sampled
reliably, with an ESS per gradient within a factor of 1.6 of the non-centred
one. The sparse parents of each $theta_j$ (only $mu$ and $log tau$) are enough
for the conditioner to capture the funnel. The same holds for the centred radon
model with varying slopes, which converges with the flow in both
configurations, but not with the diagonal mass matrix.

*Divergences.* With WALNUTS the flow runs only diverge on the Poisson GLMM, the
motorcycle splines and the collapsing Gaussian mixture, none of which converge.
With NUTS the flow runs diverge on 19 of the 24 models, also in 12 of the
converged runs, for instance 287 times on election88 and 132 times on pilots.
WALNUTS, which adapts the step size within a trajectory, seems to be the better
match for the flow.

*Variability.* The diagonal adaptation is reproducible, but the flow fits are
not: diamonds with NUTS gives an ESS of 2218 in an earlier run with the same
settings and 1102 here, and the UK drivers model with NUTS 58 and 737. With a
single seed per configuration the numbers above should be read as orders of
magnitude.

todo: which models differ from the excluded set of the previous paper; number of posterior draws; does wall time include Jax compilation for the stochastic volatility model?

= A modified Hamiltonian
Instead of sampling the posterior $p_cal(T)$ on the target space $cal(T) =
bb(R)^d$ directly, we pick a diffeomorphism $F: cal(A) -> cal(T)$ and run HMC on the adapted space $cal(A) = RR^d$, where the density is
$
  p_cal(A)(x; F) = p_cal(T)(F(x)) abs(det J_F (x)).
$

Running HMC with the identity metric on $p_cal(A)$ is the same thing as running HMC on $cal(T)$ with the metric pushed forward by $F$ 
(@seyboldt2026, Appendix B),
so choosing $F$ is choosing a position-independent mass matrix -- a flat
Riemannian metric.

If the adapted distribution $p_cal(A)$ is close to a standard normal $q =
cal(N)(0, I)$, it makes sense to modify the leapfrog step to take advantage of this. Instead of splitting the Hamiltonian $H = K(p) + V(q)$, we split it into the Hamiltonian $H = H_q + H_(q p)$, where $H_q$ is the Hamiltonian of the standard normal distribution $q$, and $H_(q p)$ is a correction to recover $H$:
$
  H_q (x, rho) = 1/2 norm(x)^2 + 1/2 norm(rho)^2, quad
  H_(q p) (x, rho) = -log ((p_cal(A)(x)) / q(x)).
$

A leapfrog scheme with this split makes a half-step in the exact flow of $H_q$,
which is just a rotation, then a momentum kick along $nabla log (p_cal(A) / q)$, 
and then another half-step in the exact flow of $H_q$:
$
  Phi_epsilon = Phi^(H_q)_(epsilon \/ 2) compose Phi^(H_(q p))_epsilon compose Phi^(H_q)_(epsilon \/ 2).
$
The closer the adapted distribution is to a standard normal, the
smaller the gradient step $Phi^(H_(q p))_epsilon$ becomes, and the more accurate the integrator is. The
Fisher divergence
$
  D_F (p_cal(A) \| q) = integral norm(partial_x log((p_cal(A)(x)) / q(x)))^2 p_cal(A)(x) dif x  = integral norm(partial_x log p_cal(A)(x) + x)^2 p_cal(A)(x) dif x
$
is exactly the expected squared norm of the momentum kick $nabla log (p_cal(A) / q)$. This makes it a natural
measure of how close the adapted distribution is to a standard normal. As $D_F (p_cal(A) \| q)$
approaches zero, the integration error vanishes and the leapfrog step
becomes exact, irrespective of the step size or the dimension of the space. At
that point one leapfrog with step size $pi / 2$ gives us an independent posterior
draw.

We use this objective during warmup of the sampler: we start with a simple
preconditioning function $F$, and use it to produce a couple of posterior draws.
We then fit $F$ to minimize the Fisher divergence of the adapted distribution,
with those draws and their scores. We then use the new $F$ to produce more
draws, and repeat the process. After warmup the preconditioner is fixed.

Compared to minimizing KL divergence, which is the usual approach in mass matrix
adaptation and variational inference, this has several advantages: it keeps the
adapted distribution smoother, because it uses derivative information. We can also estimate it directly, without a missing constant, so that the estimated values are interpretable. Since we use the forward Fisher divergence, and compare to a standard normal, it also dominates the KL divergence: $D_F (p_cal(A) \| q) \/ 2 >= "KL"(p_(cal(A)) \| q)$ under mild regularity conditions on $p$. And last, we can use more information per draw. With the KL divergence we only use the draw in isolation, while the Fisher divergence also uses the score, which is available for free in HMC. With it, we are not bound by the Cramér-Rao lower bound, and can even get exact estimates in special cases, as we show in our previous paper @seyboldt2026.

#[
#show figure.caption: set text(size: 8pt)
#figure(
  split-figure,
  caption: [
    Four leapfrog steps ($epsilon = 0.9$) on a slightly non-normal 2d density
    $p_cal(A)$ (solid contours; dashed: $q = cal(N)(0, I)$), from the same start
    ($bullet$) and initial momentum. Coloured lines are the position updates,
    arrows the momentum kicks (drawn at half scale), and the dotted line the
    exact trajectory, ending at $times$. Left: the usual split, with straight
    drifts and kicks along the full score. Right: exact rotations under $q$ and
    kicks along $partial_x log (p_cal(A) \/ q)$ only, which are much smaller and
    stay close to the exact trajectory.
  ],
  placement: auto,
) <fig:split>
]

#pagebreak()

#bibliography("references.bib")
