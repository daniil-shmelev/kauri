MKW Hopf Algebra
========================

``kauri.mkw`` is the Munthe-Kaas--Wright (MKW) Hopf algebra
:cite:`munthe2008hopf`
:math:`(H, \Delta_{MKW}, \shuffle, \varepsilon_{MKW}, \emptyset, S_{MKW})`,
defined as follows:

- :math:`H` is spanned by planar (ordered) forests
  (:class:`~kauri.core.basis.PlanarTree` and
  :class:`~kauri.core.basis.OrderedForest`).
- The unit :math:`\emptyset` is ``EMPTY_ORDERED_FOREST``.
- The counit satisfies :math:`\varepsilon_{MKW}(\emptyset) = 1` and
  :math:`\varepsilon_{MKW}(w) = 0` for all non-empty :math:`w \in H`.
- Multiplication :math:`\shuffle : H \otimes H \to H` is the commutative
  shuffle product of ordered forests (``mkw.product`` / ``mkw.shuffle_product``).
- Comultiplication :math:`\Delta_{MKW} : H \to H \otimes H` is defined
  recursively on trees by
  :math:`\Delta_{MKW}(B_+(t_1, \ldots, t_k)) = B_+(t_1, \ldots, t_k)
  \otimes \emptyset + (\mathrm{id} \otimes B_+)(\tilde{\Delta}(t_1) \bar{\shuffle}
  \cdots \bar{\shuffle} \tilde{\Delta}(t_k))`
  (where :math:`\tilde{\Delta} = \Delta - \mathrm{id} \otimes \emptyset` and
  :math:`\bar{\shuffle}` shuffles left tensor factors while concatenating
  right factors), and extended to ordered forests via
  :math:`\Delta_{MKW}(w) = (\mathrm{id} \otimes B_-)(\Delta_{MKW}(B_+(w)) - B_+(w) \otimes \emptyset)`.
- The antipode :math:`S_{MKW}` is a **homomorphism** (since the shuffle
  product is commutative), unlike the NCK antipode which is an
  anti-homomorphism.

.. note::

   MKW is **commutative** and **non-cocommutative**, making it the canonical
   Hopf algebra for Lie--Butcher series and Lie group integrators
   :cite:`munthe2008hopf`. In v3, ``mkw.coproduct(x)`` natively handles both
   :class:`~kauri.core.basis.PlanarTree` and
   :class:`~kauri.core.basis.OrderedForest` inputs.

.. rubric:: Example: MKW coproduct

.. kauri-exec::

   import kauri as kr
   from kauri import mkw

   t = kr.PlanarTree([[], []])
   kr.display(mkw.coproduct(t))

.. rubric:: Example: Shuffle product

.. kauri-exec::

   import kauri as kr
   from kauri import mkw

   t1 = kr.PlanarTree([])
   t2 = kr.PlanarTree([[]])
   kr.display(mkw.shuffle_product(t1, t2))

API Reference
-------------

.. autodata:: kauri.hopf.mkw.mkw
   :no-value:

.. autoclass:: kauri.hopf.mkw.MKWHopfAlgebra
   :members:
   :inherited-members:
