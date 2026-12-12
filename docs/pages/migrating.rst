Migrating from v2 to v3
========================

Kauri v3.0 is a clean architectural redesign organized into three layers:

1. **Canonical basis elements** (:mod:`kauri.core.basis`): immutable, slotted
   ``Tree``, ``PlanarTree``, ``Forest``, ``OrderedForest``, and :math:`n`-fold
   associative ``Tensor``, plus unit singletons ``EMPTY_FOREST`` and
   ``EMPTY_ORDERED_FOREST``.
2. **Generic linear combinations** (:mod:`kauri.core.linear`): a single
   dict-backed :class:`~kauri.core.linear.LinearCombination` (and ``ZERO``)
   replacing ``ForestSum``, ``PlanarForestSum``, ``TensorProduct``, and
   ``TensorProductSum``.
3. **Extensible Hopf framework** (:mod:`kauri.hopf`): abstract base classes
   ``Algebra``, ``Coalgebra``, ``HopfAlgebra``, and ``Coaction``, with all six
   built-in algebras (``bck``, ``cem``, ``gl``, ``nck``, ``pgl``, ``mkw``) and
   ``lb_substitution`` exposed as first-class instances.

Summary of breaking changes
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - v2.x API
     - v3.0 API
   * - ``EMPTY_TREE`` / ``Tree(None)``
     - ``EMPTY_FOREST`` (``Tree([])`` is always the 1-node bullet)
   * - ``EMPTY_PLANAR_TREE`` / ``PlanarTree(None)``
     - ``EMPTY_ORDERED_FOREST``
   * - ``CommutativeForest``
     - ``Forest``
   * - ``NoncommutativeForest`` / ``PlanarForest``
     - ``OrderedForest``
   * - ``ForestSum`` / ``PlanarForestSum``
     - ``LinearCombination`` (and ``ZERO``)
   * - ``TensorProduct`` / ``TensorProductSum``
     - ``Tensor`` / ``LinearCombination`` of ``Tensor``
   * - ``a ^ b`` (binary tensor product)
     - ``a @ b`` (associative :math:`n`-fold tensor product on elements and maps)
   * - ``import kauri.bck as bck``
     - ``from kauri import bck`` (also ``cem``, ``gl``, ``nck``, ``pgl``, ``mkw``, ``lb_substitution``)
   * - ``bck.map_product(f, g)``
     - ``bck.convolve(f, g)`` or ``f * g`` (for maps bound to ``bck``)
   * - ``bck.map_power(f, n)``
     - ``bck.map_power(f, n)`` or ``f ** n`` (including ``n < 0``)
   * - ``Map(fn)`` with implicit BCK ``*``
     - ``bck.character(fn)`` / ``Map(fn, algebra=bck)``
   * - ``phi.modified_equation()`` / ``phi.preprocessed_integrator()``
     - ``cem.modified_equation(phi)`` / ``cem.preprocessed_integrator(phi)``
   * - ``phi.exp()`` / ``phi.log()``
     - ``cem.exp(phi)`` / ``cem.log(phi)`` (or ``alg.conv_exp(f)`` / ``alg.conv_log(f)``)
   * - ``mkw.forest_coproduct_impl(f)``
     - ``mkw.coproduct(f)`` (handles both ``PlanarTree`` and ``OrderedForest``)
   * - ``t.as_nonplanar()``
     - ``t.to_nonplanar_tree()``
   * - ``f.term_list``
     - ``expr.items()``, ``expr.support()``, ``expr[basis]``

Before and after examples
--------------------------

**Hopf algebra operations and tensor maps**

.. code-block:: python

   # v2
   import kauri as kr
   import kauri.bck as bck
   t = kr.Tree([[], [[]]])
   cp = bck.coproduct(t)
   lhs = (bck.coproduct @ kr.ident)(cp)  # required workarounds for nested tensors

   # v3
   import kauri as kr
   from kauri import bck, ident
   t = kr.Tree([[], [[]]])
   cp = bck.coproduct(t)
   lhs = (bck.coproduct @ ident)(cp)     # flat rank-3 Tensor LinearCombination
   rhs = (ident @ bck.coproduct)(cp)
   assert lhs == rhs

**Characters, convolution, and modified equations**

.. code-block:: python

   # v2
   phi = kr.rk4.elementary_weights_map()
   mod_eq = phi.modified_equation()
   inv = phi ** -1

   # v3
   from kauri import cem, rk4
   phi = rk4.elementary_weights_map()    # already bound to bck
   mod_eq = cem.modified_equation(phi)
   inv = phi ** -1                       # BCK convolution inverse
   pre = cem.preprocessed_integrator(phi)

**Linear combination inspection**

.. code-block:: python

   # v3
   import kauri as kr
   t1, t2 = kr.Tree([]), kr.Tree([[]])
   expr = 3 * t1 - 2 * t2
   coeff = expr[t1]                      # O(1) lookup -> 3
   pairs = expr.items()                  # ((Tree([]), 3), (Tree([[]]), -2))
   scaled = expr.map_coeffs(lambda c: c / 2)
