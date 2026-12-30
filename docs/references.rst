References
==========

.. _reference-fortran-code:

The reference Fortran code
--------------------------

SPHIROS's formulation, its dissipation, its equations of state and parameter sets, and the 1D
validation cases 01–07 come from the reference Fortran code of Messahel and Zisis, which is not
distributed with SPHIROS. Its introduction [MZ2020-introduction]_, method [MZ2020-methodology]_,
validation [MZ2020-validation]_ and conclusion [MZ2020-conclusion]_ are published as four chapters
of *Multiphysics Modelling of Fluid-Particulate Systems*. SPHIROS does not aim to reproduce its
results: it is validated against exact solutions (:doc:`validation/index`), and where it departs
from the reference Fortran code, the theory pages say so.

.. [MZ2020-introduction] R. Messahel, I. Zisis, "Introduction: smoothed particle hydrodynamics
   modeling of shocks", chapter 10 in H. Khawaja, M. Moatamedi (eds.), *Multiphysics Modelling of
   Fluid-Particulate Systems*, Multiphysics: Advances and Applications, Academic Press, 2020,
   pp. 285–292, ISBN 9780128183458. https://doi.org/10.1016/B978-0-12-818345-8.00010-X

.. [MZ2020-methodology] R. Messahel, I. Zisis, "Methodology: smoothed particle hydrodynamics
   modeling of shocks", chapter 11 in H. Khawaja, M. Moatamedi (eds.), *Multiphysics Modelling of
   Fluid-Particulate Systems*, Multiphysics: Advances and Applications, Academic Press, 2020,
   pp. 293–315, ISBN 9780128183458. https://doi.org/10.1016/B978-0-12-818345-8.00011-1

.. [MZ2020-validation] R. Messahel, I. Zisis, "Validation: smoothed particle hydrodynamics modeling
   of shocks", chapter 12 in H. Khawaja, M. Moatamedi (eds.), *Multiphysics Modelling of
   Fluid-Particulate Systems*, Multiphysics: Advances and Applications, Academic Press, 2020,
   pp. 317–353, ISBN 9780128183458. https://doi.org/10.1016/B978-0-12-818345-8.00012-3

.. [MZ2020-conclusion] R. Messahel, I. Zisis, "Conclusion: smoothed particle hydrodynamics modeling
   of shocks", chapter 13 in H. Khawaja, M. Moatamedi (eds.), *Multiphysics Modelling of
   Fluid-Particulate Systems*, Multiphysics: Advances and Applications, Academic Press, 2020,
   pp. 355–356, ISBN 9780128183458. https://doi.org/10.1016/B978-0-12-818345-8.00013-5

The SPH literature
------------------

The works the theory manual (:doc:`theory/index`) and the ``WaterPhaseChange`` EOS cite.

.. [Cabezon2008] R. M. Cabezón, D. García-Senz, A. Relaño, "A one-parameter family of interpolating
   kernels for smoothed particle hydrodynamics studies", *Journal of Computational Physics* 227(19),
   8523–8540, 2008.

.. [Dehnen2012] W. Dehnen, H. Aly, "Improving convergence in smoothed particle hydrodynamics
   simulations without pairing instability", *Monthly Notices of the Royal Astronomical Society*
   425(2), 1068–1082, 2012.

.. [Haas1987] J.-F. Haas, B. Sturtevant, "Interaction of weak shock waves with cylindrical and
   spherical gas inhomogeneities", *Journal of Fluid Mechanics* 181, 41–76, 1987.

.. [Hu2006] X. Y. Hu, N. A. Adams, "A multi-phase SPH method for macroscopic and mesoscopic flows",
   *Journal of Computational Physics* 213, 844–861, 2006.

.. [Liu2003] G. R. Liu, M. B. Liu, *Smoothed Particle Hydrodynamics: A Meshfree Particle Method*,
   World Scientific, 2003.

.. [Messahel2018] R. Messahel, C. Regan, M. Souli, C. Ruiu, "Numerical investigation of homogeneous
   equilibrium model and fluid-structure interaction for multiphase water flows in pipes",
   *International Journal of Multiphase Flow* 98, 56–66, 2018.
   https://doi.org/10.1016/j.ijmultiphaseflow.2017.08.016

.. [Monaghan1983] J. J. Monaghan, R. A. Gingold, "Shock simulation by the particle method SPH",
   *Journal of Computational Physics* 52, 374–389, 1983.

.. [Monaghan1992] J. J. Monaghan, "Smoothed particle hydrodynamics", *Annual Review of Astronomy and
   Astrophysics* 30, 543–574, 1992.

.. [Monaghan1997] J. J. Monaghan, "SPH and Riemann solvers", *Journal of Computational Physics*
   136(2), 298–307, 1997.

.. [Monaghan2005] J. J. Monaghan, "Smoothed particle hydrodynamics", *Reports on Progress in Physics*
   68(8), 1703–1759, 2005.

.. [Price2008] D. J. Price, "Modelling discontinuities and Kelvin–Helmholtz instabilities in SPH",
   *Journal of Computational Physics* 227(24), 10040–10057, 2008.

.. [Price2012] D. J. Price, "Smoothed particle hydrodynamics and magnetohydrodynamics", *Journal of
   Computational Physics* 231(3), 759–794, 2012. https://doi.org/10.1016/j.jcp.2010.12.011

.. [Quirk1996] J. J. Quirk, S. Karni, "On the dynamics of a shock–bubble interaction", *Journal of
   Fluid Mechanics* 318, 129–163, 1996. ICASE Report 94-75:
   https://ntrs.nasa.gov/citations/19950015908

.. [Randles1996] P. W. Randles, L. D. Libersky, "Smoothed particle hydrodynamics: some recent
   improvements and applications", *Computer Methods in Applied Mechanics and Engineering* 139,
   375–408, 1996.

.. [Saurel1999] R. Saurel, J. P. Cocchi, P. B. Butler, "Numerical study of cavitation in the wake
   of a hypervelocity underwater projectile", *Journal of Propulsion and Power* 15(4), 513–522, 1999.
   https://doi.org/10.2514/2.5473

.. [Schmidt1989] E. Schmidt, U. Grigull, *Properties of Water and Steam in SI-Units*, 4th edition,
   Springer-Verlag and R. Oldenbourg, 1989.

.. [Wallis1969] G. B. Wallis, *One-dimensional Two-phase Flow*, McGraw-Hill, 1969.

.. [Wendland1995] H. Wendland, "Piecewise polynomial, positive definite and compactly supported
   radial functions of minimal degree", *Advances in Computational Mathematics* 4, 389–396, 1995.

.. [Zisis2015] I. Zisis, B. van der Linden, C. Giannopapa, B. Koren, "On the derivation of SPH
   schemes for shocks through inhomogeneous media", *International Journal of Multiphysics* 9(2),
   83–99, 2015.
