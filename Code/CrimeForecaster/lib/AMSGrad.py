from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import tensorflow as tf


class AMSGrad(tf.compat.v1.train.Optimizer):
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8,
                 use_locking=False, name='AMSGrad'):
        super(AMSGrad, self).__init__(use_locking, name)
        self._lr = learning_rate
        self._beta1 = beta1
        self._beta2 = beta2
        self._epsilon = epsilon

    def _create_slots(self, var_list):
        for v in var_list:
            self._zeros_slot(v, 'm', self._name)
            self._zeros_slot(v, 'v', self._name)
            self._zeros_slot(v, 'v_hat', self._name)

    def _apply_dense(self, grad, var):
        lr = tf.cast(self._lr, var.dtype.base_dtype)
        beta1 = tf.cast(self._beta1, var.dtype.base_dtype)
        beta2 = tf.cast(self._beta2, var.dtype.base_dtype)
        epsilon = tf.cast(self._epsilon, var.dtype.base_dtype)

        m = self.get_slot(var, 'm')
        v = self.get_slot(var, 'v')
        v_hat = self.get_slot(var, 'v_hat')

        m_t = tf.compat.v1.assign(m, beta1 * m + (1.0 - beta1) * grad)
        v_t = tf.compat.v1.assign(v, beta2 * v + (1.0 - beta2) * tf.square(grad))
        v_hat_t = tf.compat.v1.assign(v_hat, tf.maximum(v_hat, v_t))
        var_update = tf.compat.v1.assign_sub(var, lr * m_t / (tf.sqrt(v_hat_t) + epsilon))

        return tf.group(*[var_update, m_t, v_t, v_hat_t])

    def _apply_sparse(self, grad, var):
        raise NotImplementedError('AMSGrad does not support sparse gradients')
