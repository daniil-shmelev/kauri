Odd-Even Decomposition
========================

Kauri provides the Aguiar--Bergeron--Sottile odd--even decomposition
:cite:`aguiar2006combinatorial` for both non-planar (BCK) and planar (NCK)
rooted trees. All maps are pre-bound to their respective Hopf algebras so
``*`` and ``**`` compute convolution directly.

.. kauri-exec::

   import kauri as kr
   import kauri.oddeven as oddeven

   t = kr.Tree([[], []])
   print("id_sqrt * id_sqrt == id:", (oddeven.id_sqrt * oddeven.id_sqrt)(t) == t)
   kr.display(oddeven.plus(t))

Non-Planar (BCK)
----------------

.. automodule:: kauri.oddeven

.. autodata:: kauri.oddeven.id_sqrt
   :no-value:
.. autodata:: kauri.oddeven.minus
   :no-value:
.. autodata:: kauri.oddeven.plus
   :no-value:

Planar (NCK)
------------

.. automodule:: kauri.planar_oddeven

.. autodata:: kauri.planar_oddeven.id_sqrt
   :no-value:
.. autodata:: kauri.planar_oddeven.minus
   :no-value:
.. autodata:: kauri.planar_oddeven.plus
   :no-value:
