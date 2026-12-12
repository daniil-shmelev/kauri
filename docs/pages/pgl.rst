Planar Grossman--Larson Hopf Algebra
======================================

``kauri.pgl`` is the planar (ordered) Grossman--Larson Hopf algebra
:math:`(H, \Delta_{PGL}, \cdot_{PGL}, \varepsilon_{PGL}, \bullet, S_{PGL})`,
defined as follows:

- :math:`H` is spanned by planar (ordered) rooted trees
  (:class:`~kauri.core.basis.PlanarTree`).
- The unit is the single-vertex planar tree :math:`\bullet`
  (``PlanarTree([])``).
- The counit satisfies :math:`\varepsilon_{PGL}(\bullet) = 1` and
  :math:`\varepsilon_{PGL}(t) = 0` for all :math:`|t| > 1`.
- The cocommutative coproduct splits the root's children into all subsets
  while preserving left-to-right sibling order on both sides:

  .. math::

      \Delta_{PGL}(t) = \sum_{S \subseteq \{1,\ldots,k\}}
          B_+(t_i : i \in S) \otimes B_+(t_j : j \notin S).

- The non-commutative planar grafting product :math:`\cdot_{PGL}` sums over
  all monotone assignments of the children of the right tree to vertices of
  the left tree, interleaving assigned branches at all positions among
  existing children.
- The antipode satisfies :math:`S_{PGL}(\bullet) = \bullet` and

  .. math::

      S_{PGL}(t) = -t - \sum_{\substack{S \subset \{1,\ldots,k\}
          \\ S \neq \emptyset,\, S \neq \{1,\ldots,k\}}}
          S_{PGL}(B_+(t_i : i \in S)) \cdot_{PGL} B_+(t_j : j \notin S).

.. rubric:: Example: Planar GL coproduct

.. kauri-exec::

   import kauri as kr
   from kauri import pgl

   t = kr.PlanarTree([[], [[]]])
   kr.display(pgl.coproduct(t))

.. rubric:: Example: Planar GL grafting product

.. kauri-exec::

   import kauri as kr
   from kauri import pgl

   t1 = kr.PlanarTree([[], []])
   t2 = kr.PlanarTree([[]])
   kr.display(pgl.product(t1, t2))

API Reference
-------------

.. autodata:: kauri.hopf.pgl.pgl
   :no-value:

.. autoclass:: kauri.hopf.pgl.PGLHopfAlgebra
   :members:
   :inherited-members:
