Display
========================

.. automodule:: kauri.display

Kauri renders trees, forests, linear combinations, and :math:`n`-fold tensors
as crisp inline SVGs in Jupyter notebooks and Sphinx documentation (falling
back to matplotlib in scripts). Use :func:`to_svg` to obtain raw SVG markup
programmatically, or :func:`register_formatter` to attach custom renderers
for user-defined basis types.

.. rubric:: Displaying a tree

.. kauri-exec::

   import kauri as kr
   t = kr.Tree([[], [[]]])
   kr.display(t)

.. rubric:: Displaying a coloured tree

.. kauri-exec::

   import kauri as kr
   t = kr.Tree([[[3], 2], [1], 0])
   kr.display(t)

.. rubric:: Displaying a forest

.. kauri-exec::

   import kauri as kr
   f = kr.Forest((kr.Tree([]), kr.Tree([[]]), kr.Tree([])))
   kr.display(f)

.. rubric:: Displaying a LinearCombination

.. kauri-exec::

   import kauri as kr
   from kauri import bck
   t = kr.Tree([[], []])
   kr.display(bck.antipode(t))

.. rubric:: Displaying a tensor expression (binary and 3-fold)

.. kauri-exec::

   import kauri as kr
   from kauri import bck, ident
   t = kr.Tree([[], []])
   kr.display(bck.coproduct(t))
   kr.display((bck.coproduct @ ident)(bck.coproduct(t)))

.. rubric:: Displaying a planar tree and ordered forest

.. kauri-exec::

   import kauri as kr
   t = kr.PlanarTree([[], [[]]])
   f = kr.OrderedForest((kr.PlanarTree([[]]), kr.PlanarTree([])))
   kr.display(t, f)

.. rubric:: Displaying multiple objects side by side

Multiple arguments are rendered in a single image, analogous to
``print(a, b, c)``. Strings are rendered as text labels:

.. kauri-exec::

   import kauri as kr
   t = kr.Tree([[], [[]]])
   kr.display(t, "\u2192", t.unjoin())

API Reference
-------------

.. autofunction:: kauri.display.display
.. autofunction:: kauri.display.to_svg
.. autofunction:: kauri.display.register_formatter
.. autofunction:: kauri.display.format_expr
