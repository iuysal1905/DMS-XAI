"""
Binary wrapper optimizers compared under an identical protocol.

Shared by every optimizer
-------------------------
* objective  : the same SubsetFitness (manuscript Eq. 2, LightGBM proxy)
* budget     : n_particles * max_iter objective calls (25 x 40 = 1000)
* population : n_particles candidates per iteration / generation
* start      : the same initial population for a given seed,
               X0 = default_rng(seed).random((n_particles, D)), decoded as
               X0 > 0.5 (common random numbers -> paired comparisons)
* constraint : none beyond the objective (subsets with < 6 features get 0)

Algorithms
----------
QBPSO   quantum-behaved binary PSO, delta-potential-well update (manuscript;
        identical to the submitted implementation, including RNG call order)
BPSO    binary PSO with sigmoid transfer (Kennedy & Eberhart, 1997)
GA      binary GA: tournament selection, uniform crossover, bit-flip
        mutation, elitism
GWO     grey wolf optimizer (Mirjalili et al., 2014), continuous positions in
        [0, 1] decoded with the same 0.5 threshold as QBPSO
WOA     whale optimization algorithm (Mirjalili & Lewis, 2016), same decoding
DE      differential evolution DE/rand/1/bin, same decoding
RandomSearch  uniform random subsets (each feature kept with p = 0.5)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np

from .config import SearchConfig


@dataclass
class SearchResult:
    optimizer: str
    seed: int
    best_mask: np.ndarray
    best_fitness: float
    history: List[float] = field(default_factory=list)       # best-so-far per iteration
    size_history: List[int] = field(default_factory=list)    # |best subset| per iteration
    n_calls: int = 0
    n_trained: int = 0
    elapsed_s: float = 0.0


def _init(seed: int, n: int, dim: int):
    rng = np.random.default_rng(seed)
    X0 = rng.random((n, dim))
    return rng, X0


# ----------------------------------------------------------------------------
# QBPSO (manuscript)
# ----------------------------------------------------------------------------
def run_qbpso(fitness: Callable, dim: int, seed: int, cfg: SearchConfig) -> SearchResult:
    rng, positions = _init(seed, cfg.n_particles, dim)
    n, T = cfg.n_particles, cfg.max_iter
    pbest_pos = positions.copy()
    pbest_score = np.full(n, -np.inf)
    gbest_pos, gbest_score = None, -np.inf
    history, sizes = [], []

    for t in range(T):
        alpha = cfg.qbpso_alpha_start - (cfg.qbpso_alpha_start - cfg.qbpso_alpha_end) * (t / max(1, T - 1))
        for i in range(n):
            score = fitness((positions[i] > 0.5).astype(int))
            if score > pbest_score[i]:
                pbest_score[i] = score
                pbest_pos[i] = positions[i].copy()
            if score > gbest_score:
                gbest_score = score
                gbest_pos = positions[i].copy()
        mbest = np.mean(pbest_pos, axis=0)
        for i in range(n):
            phi = rng.random(dim)
            p = phi * pbest_pos[i] + (1.0 - phi) * gbest_pos
            u = np.clip(rng.random(dim), 1e-12, 1.0)
            sign = np.where(rng.random(dim) > 0.5, 1.0, -1.0)
            L = alpha * np.abs(mbest - positions[i])
            positions[i] = np.clip(p + sign * L * np.log(1.0 / u), 0.0, 1.0)
        history.append(float(gbest_score))
        sizes.append(int((gbest_pos > 0.5).sum()))

    return SearchResult("QBPSO", seed, gbest_pos > 0.5, float(gbest_score), history, sizes)


# ----------------------------------------------------------------------------
# Binary PSO
# ----------------------------------------------------------------------------
def run_bpso(fitness: Callable, dim: int, seed: int, cfg: SearchConfig) -> SearchResult:
    rng, X0 = _init(seed, cfg.n_particles, dim)
    n, T = cfg.n_particles, cfg.max_iter
    x = X0 > 0.5
    v = np.zeros((n, dim))
    pbest = x.copy()
    pbest_score = np.full(n, -np.inf)
    gbest, gbest_score = None, -np.inf
    history, sizes = [], []

    for t in range(T):
        w = cfg.bpso_w_start - (cfg.bpso_w_start - cfg.bpso_w_end) * (t / max(1, T - 1))
        for i in range(n):
            score = fitness(x[i])
            if score > pbest_score[i]:
                pbest_score[i] = score
                pbest[i] = x[i].copy()
            if score > gbest_score:
                gbest_score = score
                gbest = x[i].copy()
        for i in range(n):
            r1, r2 = rng.random(dim), rng.random(dim)
            xi = x[i].astype(float)
            v[i] = (w * v[i] + cfg.bpso_c1 * r1 * (pbest[i] - xi)
                    + cfg.bpso_c2 * r2 * (gbest - xi))
            v[i] = np.clip(v[i], -cfg.bpso_vmax, cfg.bpso_vmax)
            x[i] = rng.random(dim) < 1.0 / (1.0 + np.exp(-v[i]))
        history.append(float(gbest_score))
        sizes.append(int(gbest.sum()))

    return SearchResult("BPSO", seed, gbest.copy(), float(gbest_score), history, sizes)


# ----------------------------------------------------------------------------
# Genetic algorithm
# ----------------------------------------------------------------------------
def run_ga(fitness: Callable, dim: int, seed: int, cfg: SearchConfig) -> SearchResult:
    rng, X0 = _init(seed, cfg.n_particles, dim)
    n, T = cfg.n_particles, cfg.max_iter
    pm = cfg.ga_mutation_rate if cfg.ga_mutation_rate is not None else 1.0 / dim
    pop = X0 > 0.5
    best, best_score = None, -np.inf
    history, sizes = [], []

    for g in range(T):
        scores = np.array([fitness(ind) for ind in pop])
        j = int(np.argmax(scores))
        if scores[j] > best_score:
            best_score = float(scores[j])
            best = pop[j].copy()
        history.append(best_score)
        sizes.append(int(best.sum()))
        if g == T - 1:
            break

        def tournament():
            cand = rng.choice(n, size=cfg.ga_tournament_k, replace=False)
            return pop[cand[int(np.argmax(scores[cand]))]]

        order = np.argsort(-scores, kind="stable")
        children = [pop[k].copy() for k in order[:cfg.ga_elite]]
        while len(children) < n:
            p1, p2 = tournament(), tournament()
            if rng.random() < cfg.ga_crossover_rate:
                cmask = rng.random(dim) < 0.5
                c1, c2 = np.where(cmask, p1, p2), np.where(cmask, p2, p1)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                c ^= rng.random(dim) < pm
                if len(children) < n:
                    children.append(c)
        pop = np.array(children)

    return SearchResult("GA", seed, best, best_score, history, sizes)


# ----------------------------------------------------------------------------
# Grey wolf optimizer
# ----------------------------------------------------------------------------
def run_gwo(fitness: Callable, dim: int, seed: int, cfg: SearchConfig) -> SearchResult:
    rng, X = _init(seed, cfg.n_particles, dim)
    n, T = cfg.n_particles, cfg.max_iter
    leaders = [(-np.inf, None), (-np.inf, None), (-np.inf, None)]  # alpha, beta, delta
    history, sizes = [], []

    for t in range(T):
        for i in range(n):
            s = fitness(X[i] > 0.5)
            if s > leaders[0][0]:
                leaders = [(s, X[i].copy()), leaders[0], leaders[1]]
            elif s > leaders[1][0]:
                leaders = [leaders[0], (s, X[i].copy()), leaders[1]]
            elif s > leaders[2][0]:
                leaders = [leaders[0], leaders[1], (s, X[i].copy())]
        pos = [lp if lp is not None else leaders[0][1] for _, lp in leaders]
        a = 2.0 - 2.0 * t / T
        for i in range(n):
            parts = []
            for lp in pos:
                A = 2 * a * rng.random(dim) - a
                C = 2 * rng.random(dim)
                parts.append(lp - A * np.abs(C * lp - X[i]))
            X[i] = np.clip(np.mean(parts, axis=0), 0.0, 1.0)
        history.append(float(leaders[0][0]))
        sizes.append(int((leaders[0][1] > 0.5).sum()))

    return SearchResult("GWO", seed, leaders[0][1] > 0.5, float(leaders[0][0]), history, sizes)


# ----------------------------------------------------------------------------
# Whale optimization algorithm
# ----------------------------------------------------------------------------
def run_woa(fitness: Callable, dim: int, seed: int, cfg: SearchConfig) -> SearchResult:
    rng, X = _init(seed, cfg.n_particles, dim)
    n, T = cfg.n_particles, cfg.max_iter
    leader, leader_score = None, -np.inf
    history, sizes = [], []

    for t in range(T):
        for i in range(n):
            s = fitness(X[i] > 0.5)
            if s > leader_score:
                leader_score, leader = s, X[i].copy()
        a = 2.0 - 2.0 * t / T
        a2 = -1.0 - t / T
        for i in range(n):
            A = 2 * a * rng.random() - a
            C = 2 * rng.random()
            l = (a2 - 1) * rng.random() + 1
            p = rng.random()
            if p < 0.5:
                if abs(A) >= 1:
                    ref = X[rng.integers(n)].copy()
                else:
                    ref = leader
                new = ref - A * np.abs(C * ref - X[i])
            else:
                new = np.abs(leader - X[i]) * np.exp(l) * np.cos(2 * np.pi * l) + leader
            X[i] = np.clip(new, 0.0, 1.0)
        history.append(float(leader_score))
        sizes.append(int((leader > 0.5).sum()))

    return SearchResult("WOA", seed, leader > 0.5, float(leader_score), history, sizes)


# ----------------------------------------------------------------------------
# Differential evolution
# ----------------------------------------------------------------------------
def run_de(fitness: Callable, dim: int, seed: int, cfg: SearchConfig) -> SearchResult:
    rng, X = _init(seed, cfg.n_particles, dim)
    n, T = cfg.n_particles, cfg.max_iter
    scores = np.array([fitness(x > 0.5) for x in X])
    j = int(np.argmax(scores))
    best_score, best = float(scores[j]), X[j].copy()
    history, sizes = [best_score], [int((best > 0.5).sum())]

    for g in range(1, T):
        for i in range(n):
            others = np.array([k for k in range(n) if k != i])
            r1, r2, r3 = rng.choice(others, size=3, replace=False)
            v = np.clip(X[r1] + cfg.de_f * (X[r2] - X[r3]), 0.0, 1.0)
            cross = rng.random(dim) < cfg.de_cr
            cross[rng.integers(dim)] = True
            u = np.where(cross, v, X[i])
            su = fitness(u > 0.5)
            if su >= scores[i]:
                X[i], scores[i] = u, su
            if su > best_score:
                best_score, best = float(su), u.copy()
        history.append(best_score)
        sizes.append(int((best > 0.5).sum()))

    return SearchResult("DE", seed, best > 0.5, best_score, history, sizes)


# ----------------------------------------------------------------------------
# Random search
# ----------------------------------------------------------------------------
def run_random_search(fitness: Callable, dim: int, seed: int, cfg: SearchConfig) -> SearchResult:
    rng, X = _init(seed, cfg.n_particles, dim)
    best, best_score = None, -np.inf
    history, sizes = [], []
    for t in range(cfg.max_iter):
        if t > 0:
            X = rng.random((cfg.n_particles, dim))
        for x in X:
            s = fitness(x > 0.5)
            if s > best_score:
                best_score, best = float(s), (x > 0.5).copy()
        history.append(best_score)
        sizes.append(int(best.sum()))
    return SearchResult("RandomSearch", seed, best, best_score, history, sizes)


REGISTRY: Dict[str, Callable] = {
    "QBPSO": run_qbpso,
    "BPSO": run_bpso,
    "GA": run_ga,
    "GWO": run_gwo,
    "WOA": run_woa,
    "DE": run_de,
    "RandomSearch": run_random_search,
}


def run_optimizer(name: str, fitness, dim: int, seed: int, cfg: SearchConfig) -> SearchResult:
    t0 = time.perf_counter()
    calls0, trained0 = fitness.n_calls, fitness.n_trained
    res = REGISTRY[name](fitness, dim, seed, cfg)
    res.elapsed_s = time.perf_counter() - t0
    res.n_calls = fitness.n_calls - calls0
    res.n_trained = fitness.n_trained - trained0
    if res.n_calls != cfg.budget:
        raise RuntimeError(f"{name} used {res.n_calls} calls, expected {cfg.budget}")
    res.best_mask = np.asarray(res.best_mask, dtype=bool)
    return res
