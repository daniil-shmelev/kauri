Hopf Algebras & Coactions
=========================

Kauri v3 exposes every Hopf algebra as a first-class instance of
:class:`~kauri.hopf.algebra.HopfAlgebra` (and coactions as instances of
:class:`~kauri.hopf.algebra.Coaction`). The six built-in Hopf algebras are:

- **Non-planar**: Butcher--Connes--Kreimer (:doc:`bck`),
  Calaque--Ebrahimi-Fard--Manchon extraction--contraction (:doc:`cem`), and
  Grossman--Larson (:doc:`gl`).
- **Planar (ordered)**: Non-commutative Connes--Kreimer (:doc:`nck`),
  Planar Grossman--Larson (:doc:`pgl`), and Munthe-Kaas--Wright (:doc:`mkw`).

Every instance exposes a uniform API -- ``product``, ``coproduct``,
``reduced_coproduct``, ``iterated_coproduct``, ``counit``, ``antipode``,
``character``, ``bind``, ``convolve``, ``map_power``, ``conv_exp``, and
``conv_log`` -- and you can define custom Hopf algebras or coactions by
subclassing :class:`~kauri.hopf.algebra.HopfAlgebra` or
:class:`~kauri.hopf.algebra.Coaction` (:doc:`hopf_framework`).

.. toctree::
   :titlesonly:

   hopf_framework
   bck
   cem
   gl
   mkw
   nck
   pgl
