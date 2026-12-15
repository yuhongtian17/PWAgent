"""Exact fixed-line-shape phiss likelihood, using tf-pwa's own helicity tensors."""
from itertools import product

import numpy as np
import tensorflow as tf


def basis(data):
    # (event, LS product, spin...) -> (event * spin, LS product)
    pieces = [tf.transpose(tf.reshape(a, (a.shape[0], a.shape[1], -1)), [0, 2, 1])
              for a in data["cached_amp"]]
    a = tf.concat(pieces, axis=2)
    if a.dtype != tf.complex128 or a.shape[1] != 6:
        raise ValueError("Expected six complex128 helicity amplitudes per event")
    return tf.reshape(a, (-1, a.shape[2]))


def gram(a, weight=None):
    b = a if weight is None else a * tf.cast(tf.repeat(weight, 6)[:, None], a.dtype)
    return tf.matmul(a, b, adjoint_a=True).numpy()


class Couplings:
    """Represent every chain coefficient as a product of polar TF variables.

    Variable identity (not the printed charge suffix) resolves tied parameters.
    Identical products can share a column in the likelihood, but NOT fractions.
    """
    def __init__(self, cfg):
        from tf_pwa.experimental.opt_int import build_params_vector
        amp = cfg.get_amplitude()
        group, vm = amp.decay_group, amp.vm
        if cfg.bound_dic or cfg.gauss_constr_dic or len(amp.get_cached_shape_idx()) != len(list(group)):
            raise ValueError("fast_tf_pwa requires unconstrained fixed line shapes")
        self.names = list(vm.trainable_vars)
        slots = {id(vm.variables[k]): i for i, k in enumerate(self.names)}
        constants = {}

        def slot(name):
            v = vm.variables[name]
            if id(v) in slots:
                return slots[id(v)]
            return len(slots) + constants.setdefault(float(v.numpy()), len(constants))

        def pairs(g):
            names = g.all_name_list
            if not all(vm.complex_vars[k[:-1]] for k in names[::2]):
                raise ValueError("Expected polar couplings")
            return [(slot(r), slot(i)) for r, i in zip(names[::2], names[1::2])]

        terms, self.blocks = [], {}
        for chain in group:
            (name,) = map(str, chain.inner)
            first = len(terms)
            terms.extend(product(pairs(chain.total), *(pairs(d.g_ls) for d in chain)))
            self.blocks[name] = np.arange(first, len(terms))
        self.constants = np.array(list(constants))
        self.terms = np.array(terms)
        self.unique, self.index = np.unique(self.terms, axis=0, return_inverse=True)
        self.index = self.index.reshape(-1)
        if not set(range(len(slots))).issubset(self.terms.flat):
            raise ValueError("Non-coupling free parameters are unsupported")
        x = np.array(vm.get_all_val(True))
        np.testing.assert_allclose(self.evaluate(x)[0], build_params_vector(group).numpy(),
                                   rtol=1e-11, atol=1e-12)

    def evaluate(self, x, compact=False):
        terms = self.unique if compact else self.terms
        r, phi = np.concatenate((x, self.constants))[terms].transpose(2, 0, 1)
        phase = np.exp(1j * phi.sum(axis=1))
        c = phase * r.prod(axis=1)
        # Use products excluding the differentiated radius, valid even at zero.
        dc = np.zeros((len(c), len(x) + len(self.constants)), dtype=complex)
        rows = np.arange(len(c))
        for j in range(3):
            dc[rows, terms[:, j, 0]] += phase * r[:, (j+1)%3] * r[:, (j+2)%3]
            dc[rows, terms[:, j, 1]] += 1j * c
        return c, dc[:, :len(x)]

    def curvature(self, x, q):
        """Contract d²c/dx² with the gradient in coefficient space."""
        r, phi = np.concatenate((x, self.constants))[self.unique].transpose(2, 0, 1)
        z = q.conj() * np.exp(1j * phi.sum(axis=1))
        h = np.zeros((len(x)+len(self.constants),)*2)
        for j in range(3):
            rj, pj = self.unique[:, j].T
            for k in range(3):
                rk, pk = self.unique[:, k].T
                if j != k:
                    np.add.at(h, (rj, rk), (z * r[:, 3-j-k]).real)
                np.add.at(h, (pj, pk), -(z * r.prod(axis=1)).real)
                cross = -z.imag * r[:, (j+1)%3] * r[:, (j+2)%3]
                np.add.at(h, (rj, pk), cross)
                np.add.at(h, (pk, rj), cross)
        return 2 * h[:len(x), :len(x)]


class Likelihood:
    def __init__(self, cfg):
        self.fcn = fcn = cfg.get_fcn()
        self.coef = Couplings(cfg)
        merge = tf.constant(np.eye(len(self.coef.unique), dtype=complex)[self.coef.index])
        self.design = tf.matmul(basis(fcn.data), merge)
        self.w = np.asarray(fcn.weight, dtype=float)
        self.mc = gram(tf.matmul(basis(fcn.mcdata), merge), fcn.mc_weight)
        self.weight = tf.constant(self.w)
        self.norm = tf.constant(self.mc)

    @tf.function(autograph=False)
    def project(self, c):
        a = tf.linalg.matvec(self.design, c)
        density = tf.reduce_sum(tf.reshape(tf.math.real(a * tf.math.conj(a)), (-1, 6)), 1)
        eps = tf.constant(1.e-6, tf.float64)
        u = tf.minimum(density / eps - 1, 0.)
        safe = tf.maximum(density, eps)
        logs = tf.math.log(safe) + u - 0.5 * u * u
        g = self.weight * (1. - u) / safe
        v = tf.linalg.matvec(self.norm, c)
        integral = tf.math.real(tf.reduce_sum(tf.math.conj(c) * v))
        sw = tf.reduce_sum(self.weight)
        nll = sw * tf.math.log(integral) - tf.reduce_sum(self.weight * logs)
        q = tf.cast(sw / integral, c.dtype) * v - tf.linalg.matvec(
            self.design, a * tf.cast(tf.repeat(g, 6), c.dtype), adjoint_a=True)
        return tf.concat([tf.cast([nll], c.dtype), q], 0)

    def __call__(self, x):
        c, jac = self.coef.evaluate(x, compact=True)
        y = self.project(tf.constant(c)).numpy()
        return y[0].real, 2 * (y[1:].conj() @ jac).real

    def hessian(self, x):
        c, jac = self.coef.evaluate(x, compact=True)
        q = self.project(tf.constant(c)).numpy()[1:]
        a = self.design.numpy()
        amp, damp = a @ c, a @ jac
        d = (abs(amp)**2).reshape(-1, 6).sum(1)
        dr = 2 * (amp.conj()[:, None] * damp).real.reshape(len(d), 6, -1).sum(1)
        safe = np.maximum(d, 1.e-6)
        first = self.w * (1 - np.minimum(d/1.e-6-1, 0)) / safe
        v = self.mc @ c
        integral = np.vdot(c, v).real
        di = 2 * (v.conj() @ jac).real
        h = 2 * (jac.conj().T @ self.mc @ jac).real / integral
        h -= np.outer(di, di) / integral**2
        h *= self.w.sum()
        h += dr.T @ ((self.w / safe**2)[:, None] * dr)
        h -= 2 * (damp.conj().T @ (np.repeat(first, 6)[:, None] * damp)).real
        h += self.coef.curvature(x, q)
        return (h + h.T) / 2


def fractions(coef, x, matrix, covariance):
    """Integrate single waves and pair interference, propagate the full covariance."""
    c, jac = coef.evaluate(x)
    total = np.vdot(c, matrix @ c).real
    dt = 2 * ((matrix @ c).conj() @ jac).real
    values, errors = {}, {}
    for i, name in enumerate(sorted(coef.blocks)):
        a = coef.blocks[name]
        for other in sorted(coef.blocks)[:i+1]:
            b = coef.blocks[other]
            block = matrix[np.ix_(a, b)]
            key = name if name == other else (name, other)
            scale = (1 if name == other else 2) / total
            val = scale * np.vdot(c[a], block @ c[b]).real
            grad = ((block @ c[b]).conj() @ jac[a] + c[a].conj() @ block @ jac[b]).real
            grad = grad * scale - val * dt / total
            values[key] = val
            errors[key] = np.sqrt(abs(grad @ covariance @ grad))
    return values, errors
