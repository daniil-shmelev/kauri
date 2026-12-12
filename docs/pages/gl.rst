Grossman--Larson Hopf Algebra
==============================

``kauri.gl`` is the Grossman--Larson (GL) :cite:`grossman1989hopf` Hopf
algebra :math:`(H, \Delta_{GL}, \cdot_{GL}, \varepsilon_{GL}, \bullet, S_{GL})`,
defined as follows:

- :math:`H` is spanned by non-planar rooted trees
  (:class:`~kauri.core.basis.Tree`).
- The unit is the single-vertex tree :math:`\bullet` (``Tree([])``).
- The counit satisfies :math:`\varepsilon_{GL}(\bullet) = 1` and
  :math:`\varepsilon_{GL}(t) = 0` for all :math:`|t| > 1`.
- The cocommutative coproduct splits the root's children into all subsets:
  for :math:`t = B_+(t_1, \ldots, t_k)`,

  .. math::

      \Delta_{GL}(t) = \sum_{S \subseteq \{1,\ldots,k\}}
          B_+(t_i : i \in S) \otimes B_+(t_j : j \notin S).

- The non-commutative grafting product :math:`\cdot_{GL}` sums over all ways
  of attaching the children of the right tree to vertices of the left tree.
- The antipode satisfies :math:`S_{GL}(\bullet) = \bullet` and

  .. math::

      S_{GL}(t) = -t - \sum_{\substack{S \subset \{1,\ldots,k\}
          \\ S \neq \emptyset,\, S \neq \{1,\ldots,k\}}}
          S_{GL}(B_+(t_i : i \in S)) \cdot_{GL} B_+(t_j : j \notin S).

.. rubric:: Example: GL coproduct

.. kauri-exec::

   import kauri as kr
   from kauri import gl

   t = kr.Tree([[], [[]]])
   kr.display(gl.coproduct(t))

.. rubric:: Example: GL grafting product

.. kauri-exec::

   import kauri as kr
   from kauri import gl

   t1 = kr.Tree([[], []])
   t2 = kr.Tree([[]])
   kr.display(gl.product(t1, t2))

API Reference
-------------

.. autodata:: kauri.hopf.gl.gl
   :no-value:

.. autoclass:: kauri.hopf.gl.GLHopfAlgebra
   :members:
   :inherited-members:
