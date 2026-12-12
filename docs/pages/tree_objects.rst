Core Algebra Objects
========================

Kauri's core algebraic representation is split cleanly into two layers:

- **Layer 1 (:mod:`kauri.core.basis`)**: immutable, slotted, canonical basis
  elements -- :class:`~kauri.core.basis.Tree`,
  :class:`~kauri.core.basis.PlanarTree`, :class:`~kauri.core.basis.Forest`,
  :class:`~kauri.core.basis.OrderedForest`, and associative :math:`n`-fold
  :class:`~kauri.core.basis.Tensor` -- together with the unit singletons
  ``EMPTY_FOREST`` and ``EMPTY_ORDERED_FOREST``.
- **Layer 2 (:mod:`kauri.core.linear`)**: a single sparse dict-backed
  :class:`~kauri.core.linear.LinearCombination` (and universal ``ZERO``)
  representing formal linear combinations over any basis domain.

Non-Planar Basis Types
----------------------

.. toctree::
   :titlesonly:

   tree_objects/tree
   tree_objects/forest

Planar Basis Types
------------------

.. toctree::
   :titlesonly:

   tree_objects/ptree
   tree_objects/pforest

Linear Combinations & Tensors
-----------------------------

.. toctree::
   :titlesonly:

   tree_objects/linear
   tree_objects/tensor
