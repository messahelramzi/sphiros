# CRTP dispatch granularity

Type: prototype
Status: open
Blocked by: 03

## Question

At what granularity should CRTP extension points dispatch? Option A: each extension point launches its own kernel over whole Views (as `EOSCRTP::PressureSoSImpl` does now). Option B: each extension point exposes a per-Particle `KOKKOS_INLINE_FUNCTION` that the solver calls inside one fused kernel. Prototype both on the EOS and multi-Part case and compare readability, flexibility and kernel count.

Questions this must settle (from *Polymorphism on device*):
- Can Particles always be grouped by Part/EOS, or must one kernel ever evaluate mixed EOS types per Particle (via a tag + `switch`)?
- Will EOS and material-model evaluation be fused into larger SPH kernels? If so, the per-point `eval()` split is needed now.
- Are EOS parameters captured by value in the kernel, or stored in a `View` indexed by EOS id?

Input from *Time-step pipeline and module boundaries*: the EOS and the material model are **per-Particle stages that run before** the pair callbacks. Pass B only *reads* p_j, c_j and σ_j. So the pair functors that run inside ArborX callbacks (passes A and B) are the fused kernels. The prototype should check whether the EOS stage stays one kernel per Part or becomes a per-point `eval()` inside one per-Particle kernel.
