import numpy as np
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

class FastMamdaniFIS:
    """Pure-NumPy / scalar Mamdani FIS matching skfuzzy semantics identically."""

    __slots__ = (
        "_in_specs",
        "_out_specs",
        "_total_in_terms",
        "_out_n_terms",
        "_conj_rules",
        "_general_rules",
        "_n_out",
    )

    def __init__(
        self,
        compiled_rules: Tuple[Any, ...],
        in_specs: Sequence[Tuple[float, int, float, Tuple[Tuple[float, ...], ...]]],
        out_specs: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, ...]]],
    ):
        total_in, out_n_terms, conj_rules, general_rules = compiled_rules
        self._total_in_terms = total_in
        self._out_n_terms = out_n_terms
        self._conj_rules = conj_rules
        self._general_rules = general_rules
        self._in_specs = tuple(in_specs)
        self._out_specs = tuple(out_specs)
        self._n_out = len(out_specs)

    def compute(self, inputs: Sequence[float]) -> Tuple[float, ...]:
        # 1. Fuzzify all inputs via exact O(1) uniform-grid linear interpolation
        mu = [0.0] * self._total_in_terms
        m_idx = 0
        for x, (u0, n_last, inv_step, rows) in zip(inputs, self._in_specs):
            pos = (x - u0) * inv_step
            if pos <= 0.0:
                for row in rows:
                    mu[m_idx] = row[0]
                    m_idx += 1
            elif pos >= n_last:
                for row in rows:
                    mu[m_idx] = row[n_last]
                    m_idx += 1
            else:
                i = int(pos)
                frac = pos - i
                if frac == 0.0:
                    for row in rows:
                        mu[m_idx] = row[i]
                        m_idx += 1
                else:
                    i1 = i + 1
                    for row in rows:
                        v0 = row[i]
                        mu[m_idx] = v0 + frac * (row[i1] - v0)
                        m_idx += 1

        # 2. Evaluate rules & accumulate max firing strength per consequent term
        out_acts = [[0.0] * n for n in self._out_n_terms]

        for idxs, conseqs in self._conj_rules:
            n_terms = len(idxs)
            s = mu[idxs[0]]
            if s <= 0.0:
                continue
            if n_terms == 2:
                v = mu[idxs[1]]
                if v <= 0.0:
                    continue
                if v < s:
                    s = v
            elif n_terms == 3:
                v = mu[idxs[1]]
                if v <= 0.0:
                    continue
                if v < s:
                    s = v
                v = mu[idxs[2]]
                if v <= 0.0:
                    continue
                if v < s:
                    s = v
            elif n_terms > 3:
                for k in range(1, n_terms):
                    v = mu[idxs[k]]
                    if v <= 0.0:
                        s = 0.0
                        break
                    if v < s:
                        s = v
                if s <= 0.0:
                    continue

            for o_idx, t_idx, w in conseqs:
                act = s if w == 1.0 else s * w
                acts_o = out_acts[o_idx]
                if act > acts_o[t_idx]:
                    acts_o[t_idx] = act

        if self._general_rules:
            for ast, conseqs in self._general_rules:
                s = _eval_ast(ast, mu)
                if s <= 0.0:
                    continue
                for o_idx, t_idx, w in conseqs:
                    act = s if w == 1.0 else s * w
                    acts_o = out_acts[o_idx]
                    if act > acts_o[t_idx]:
                        acts_o[t_idx] = act

        # 3. Clip, max-aggregate, and exact trapezoidal centroid defuzzify
        results = [0.0] * self._n_out
        for o_idx in range(self._n_out):
            acts_o = out_acts[o_idx]
            mf_arr, w_a, w_m, term_centroids = self._out_specs[o_idx]

            active_k: List[int] = []
            active_b: List[float] = []
            for k, b in enumerate(acts_o):
                if b > 0.0:
                    active_k.append(k)
                    active_b.append(b)

            n_act = len(active_k)
            if n_act == 0:
                results[o_idx] = 0.0
                continue
            if n_act == 1:
                k0 = active_k[0]
                b0 = active_b[0]
                if b0 >= 1.0:
                    results[o_idx] = term_centroids[k0]
                    continue
                agg = np.minimum(mf_arr[k0], b0)
            elif n_act == 2:
                k0, k1 = active_k[0], active_k[1]
                b0, b1 = active_b[0], active_b[1]
                m0 = mf_arr[k0] if b0 >= 1.0 else np.minimum(mf_arr[k0], b0)
                m1 = mf_arr[k1] if b1 >= 1.0 else np.minimum(mf_arr[k1], b1)
                agg = np.maximum(m0, m1)
            else:
                k0 = active_k[0]
                b0 = active_b[0]
                agg = mf_arr[k0].copy() if b0 >= 1.0 else np.minimum(mf_arr[k0], b0)
                for j in range(1, n_act):
                    kj = active_k[j]
                    bj = active_b[j]
                    mj = mf_arr[kj] if bj >= 1.0 else np.minimum(mf_arr[kj], bj)
                    np.maximum(agg, mj, out=agg)

            area = float(np.dot(agg, w_a))
            if area > 1e-30:
                results[o_idx] = float(np.dot(agg, w_m)) / area

        return tuple(results)

def _eval_ast(node: Any, mu: List[float]) -> float:
    op = node[0]
    if op == "term":
        return mu[node[1]]
    if op == "and":
        a = _eval_ast(node[1], mu)
        if a <= 0.0:
            return 0.0
        b = _eval_ast(node[2], mu)
        return a if a < b else b
    if op == "or":
        a = _eval_ast(node[1], mu)
        if a >= 1.0:
            return 1.0
        b = _eval_ast(node[2], mu)
        return a if a > b else b
    if op == "not":
        return 1.0 - _eval_ast(node[1], mu)
    raise ValueError(f"Unsupported AST op: {op!r}")
