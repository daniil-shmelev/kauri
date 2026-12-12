.. image:: _static/logo_light.png
  :width: 400
  :align: center

Kauri Documentation
====================

Kauri is a Python package for symbolic and algebraic manipulation of rooted
trees, Hopf algebras, B-series, and Runge--Kutta methods. Install it with
``pip install kauri`` (or ``pip install kauri[full]`` for numerical and
symbolic analysis tools).

- **Getting started:** :doc:`/pages/getting_started` -- create trees, compute coproducts, compose characters, and check RK order conditions
- **Fundamentals:** :doc:`/pages/fundamentals` -- ``Tree``, ``PlanarTree``, ``Forest``, ``OrderedForest``, ``Tensor``, ``LinearCombination``, ``Map``, enumeration, and display
- **Hopf algebras:** :doc:`/pages/hopf_algebras` -- the extensible ``HopfAlgebra`` / ``Coaction`` framework and built-in BCK, CEM, GL, NCK, PGL, and MKW algebras
- **Analysis:** :doc:`/pages/analysis` -- B-series, Runge--Kutta schemes, odd-even decompositions, commutator-free methods, and manifold EES order conditions
- **Migrating from v2 to v3:** :doc:`/pages/migrating` -- summary of v3.0 API changes and before/after examples

.. toctree::
   :hidden:
   :maxdepth: 2

   /pages/getting_started
   /pages/fundamentals
   /pages/hopf_algebras
   /pages/analysis
   /pages/migrating
   /refs
