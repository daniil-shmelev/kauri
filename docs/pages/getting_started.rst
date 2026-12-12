Getting Started
========================

This page walks through the essentials of kauri v3: building canonical trees
and forests, combining them linearly and in tensor products, working with
Hopf algebras and algebra-bound maps, and checking Runge--Kutta order
conditions.

Creating and displaying a tree
-------------------------------

A rooted tree is constructed from nested lists. The empty list ``[]``
represents a single-vertex leaf (bullet), and nesting adds child subtrees.
Non-planar trees canonicalize their children automatically.

.. kauri-exec::

   import kauri as kr

   t = kr.Tree([[], [[]]])
   kr.display(t)

Tree properties
-------------------------------

Every tree carries combinatorial invariants used in B-series and order
condition theory.

.. kauri-exec::

   import kauri as kr

   t = kr.Tree([[], [[]]])
   print("nodes    :", t.nodes())
   print("factorial:", t.factorial())
   print("sigma    :", t.sigma())
   print("density  :", t.density())
   print("alpha    :", t.alpha())

BCK coproduct and antipode
-------------------------------

Hopf algebras in kauri are first-class objects exported at top level
(``bck``, ``cem``, ``gl``, ``nck``, ``pgl``, ``mkw``). The
Butcher--Connes--Kreimer coproduct decomposes a tree into admissible cuts.

.. kauri-exec::

   import kauri as kr
   from kauri import bck

   t = kr.Tree([[], [[]]])
   kr.display(bck.coproduct(t))
   kr.display(bck.antipode(t))

Algebra-bound maps and tensor operators
----------------------------------------

Use ``@`` to form :math:`n`-fold associative tensor products of elements or maps.
Maps bound to a Hopf algebra support ``*`` (convolution), ``**`` (integer
convolution powers, including ``-1`` for convolution inverse), ``+``/``-``,
and ``&`` (function composition).

.. kauri-exec::

   import kauri as kr
   from kauri import bck, ident

   t = kr.Tree([[], [[]]])
   # Verify coassociativity: (Delta @ id) o Delta == (id @ Delta) o Delta
   lhs = (bck.coproduct @ ident)(bck.coproduct(t))
   rhs = (ident @ bck.coproduct)(bck.coproduct(t))
   print("coassociative:", lhs == rhs)
   kr.display(lhs)

Runge--Kutta methods
-------------------------------

Kauri ships with 15+ predefined Runge--Kutta methods. You can inspect their
order and elementary weights directly.

.. kauri-exec::

   import kauri as kr

   print("RK4 order:", kr.rk4.order())
   ew = kr.rk4.elementary_weights_map()
   for t in kr.trees_of_order(4):
       print(repr(t), "weight:", ew(t))

Enumerating trees
-------------------------------

Kauri enumerates unlabelled, coloured, planar, and ordered forest bases.

.. kauri-exec::

   import kauri as kr

   kr.display(*kr.trees_of_order(4))

Forest and linear combination arithmetic
-----------------------------------------

Multiplying trees produces canonical forests (``Forest`` for non-planar trees,
``OrderedForest`` for planar trees), and adding them produces sparse
:class:`~kauri.core.linear.LinearCombination` expressions with O(1)
coefficient lookup.

.. kauri-exec::

   import kauri as kr

   t1 = kr.Tree([])
   t2 = kr.Tree([[]])
   forest = t1 * t2
   print("Forest:", repr(forest))

   expr = t1 + t2 - 2 * kr.Tree([[], []])
   print("LinearCombination:", repr(expr))
   print("Coefficient of [[]]:", expr[t2])

Planar trees
-------------------------------

Planar trees preserve sibling order. Two trees that are identical as
non-planar :class:`~kauri.core.basis.Tree` objects remain distinct as
:class:`~kauri.core.basis.PlanarTree` objects.

.. kauri-exec::

   import kauri as kr

   t1 = kr.PlanarTree([[], [[]]])
   t2 = kr.PlanarTree([[[]], []])
   print("t1 == t2:", t1 == t2)
   print("same non-planar shape:", t1.to_nonplanar_tree() == t2.to_nonplanar_tree())
   kr.display(t1, t2)
