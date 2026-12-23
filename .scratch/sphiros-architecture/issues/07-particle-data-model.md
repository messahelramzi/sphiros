# Particle data model

Type: grilling
Status: open
Blocked by: 01, 06

## Question

How are Particle fields stored? Cover: SoA Kokkos Views vs. AoS vs. hybrid; one global particle set vs. per-Part storage (and how Part membership is recorded); how optional solid fields (stress tensor, plastic strain, history variables) are carried without burdening fluid runs; memory spaces and layouts.

Input from *CRTP dispatch granularity* (ADR 0002): the EOS stage dispatches per Particle by EOS id, so the data model does **not** need Particles grouped or sorted by Part. A per-Particle EOS id, or a Part id plus a Part → EOS map, must be readable on the device.
