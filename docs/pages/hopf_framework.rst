Extensible Hopf Framework
=========================

.. automodule:: kauri.hopf.algebra

Defining a new graded connected Hopf algebra in kauri requires implementing
just three primitive operations on canonical basis elements:
``_product_basis``, ``_counit_basis``, and ``_coproduct_basis`` (together with
``name`` and ``unit``). From these, :class:`HopfAlgebra` automatically
provides:

- linear extension of ``product``, ``coproduct``, ``counit``,
  ``reduced_coproduct``, and ``iterated_coproduct``;
- a cached generic Takeuchi ``antipode`` (override ``_antipode_basis`` for a
  specialized recurrence);
- convolution ``convolve`` / ``*``, integer powers and inverses
  ``map_power`` / ``**``, and ``conv_exp`` / ``conv_log`` on algebra-bound
  :class:`~kauri.hopf.maps.Map` instances.

Example: defining a custom Hopf algebra
----------------------------------------

The example below defines the cocommutative polynomial Hopf algebra on
commutative forests (where every tree is primitive,
:math:`\Delta(t) = t \otimes \emptyset + \emptyset \otimes t`) in ~15 lines
and verifies the antipode axiom automatically.

.. kauri-exec::

   import kauri as kr
   from kauri import EMPTY_FOREST, Forest, HopfAlgebra, LinearCombination, Tensor, Tree, ident

   class PrimForestHopf(HopfAlgebra):
       name = "prim"
       unit = EMPTY_FOREST

       def _product_basis(self, a, b):
           return a * b

       def _counit_basis(self, b):
           return 1 if b is EMPTY_FOREST else 0

       def _coproduct_basis(self, b):
           if b is EMPTY_FOREST:
               return LinearCombination({Tensor((EMPTY_FOREST, EMPTY_FOREST)): 1})
           if isinstance(b, Tree):
               return b @ EMPTY_FOREST + EMPTY_FOREST @ b
           # Multiplicative extension over forest factors
           acc = self._coproduct_basis(b.trees[0])
           for t in b.trees[1:]:
               acc = acc * self._coproduct_basis(t)
           return acc

   prim = PrimForestHopf()
   t1, t2 = Tree([]), Tree([[]])
   f = t1 * t2
   print("S(t1 * t2)           :", prim.antipode(f))
   print("(S * id)(t1 * t2)    :", prim.convolve(prim.antipode, ident)(f))
   print("counit(t1 * t2)      :", prim.counit(f))

API Reference
-------------

.. autoclass:: kauri.hopf.algebra.Algebra
   :members:

.. autoclass:: kauri.hopf.algebra.Coalgebra
   :members:

.. autoclass:: kauri.hopf.algebra.HopfAlgebra
   :members:
   :inherited-members:

.. autoclass:: kauri.hopf.algebra.Coaction
   :members:
