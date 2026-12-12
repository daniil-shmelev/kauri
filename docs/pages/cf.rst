Commutator-Free Methods
========================

.. automodule:: kauri.cf

Lie--Butcher substitution
-------------------------

Kauri represents Lie--Butcher (LB) composition and substitution through
MKW-bound :class:`~kauri.hopf.maps.Map` objects and the
:data:`~kauri.hopf.lb_substitution.lb_substitution` coaction. A
commutator-free method with exponentials applied right-to-left has

.. math::

   \alpha = \alpha_J *_\mathrm{MKW} \cdots *_\mathrm{MKW} \alpha_1,

where each :math:`\alpha_\ell` is the elementary-weight character of the
Runge--Kutta method ``(A, beta_l)``.

Use :meth:`CFMethod.lb_character` for the numerical LB character and
:meth:`CFMethod.symbolic_lb_character` for an exact symbolic character. Both
return :class:`~kauri.hopf.maps.Map` instances bound to ``mkw`` with the
``extension="shuffle"`` convention.

.. autoclass:: kauri.cf.CFMethod
   :members:

.. autoclass:: kauri.cf.ReusedStageCFMethod
   :members:

Named methods
-------------

The :mod:`kauri.cf_methods` module provides named commutator-free
methods as ready-to-use :class:`CFMethod` instances.

.. automodule:: kauri.cf_methods

.. autodata:: kauri.cf_methods.lie_euler
   :no-value:

.. autodata:: kauri.cf_methods.lie_midpoint
   :no-value:

.. autodata:: kauri.cf_methods.cfree_rk3
   :no-value:

.. autodata:: kauri.cf_methods.cfree_rk4
   :no-value:

Lie--Butcher substitution coaction
----------------------------------

.. automodule:: kauri.hopf.lb_substitution

.. autodata:: kauri.hopf.lb_substitution.lb_substitution
   :no-value:

.. autoclass:: kauri.hopf.lb_substitution.LBSubstitutionCoaction
   :members:
   :inherited-members:

.. autofunction:: kauri.hopf.lb_substitution.delta_w_terms
.. autofunction:: kauri.hopf.lb_substitution.substitute
.. autofunction:: kauri.hopf.lb_substitution.frozen_exponential_character
