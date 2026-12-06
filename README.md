# Swirl-FEM: Differentiable Finite & Spectral Element Simulations in JAX

*This is not an officially supported Google product.*

Swirl-FEM is a lightweight, end-to-end differentiable library for high-order
finite element and spectral element simulations on unstructured quadrilateral
(2D) and hexahedral (3D) meshes in modern JAX. It provides matrix-free elliptic
and fractional-step incompressible Navier-Stokes solvers (`StokesSEM`) with
native `jax.sharding.Mesh`, `NamedSharding`, and `jax.shard_map` support across
CPU, GPU, and TPU meshes.

## Installation

Requires Python `>=3.11` and JAX `>=0.9.0`.

```bash
pip install "swirl_fem @ git+https://github.com/google-research/swirl-fem.git"
```

Optional extras install Gmsh I/O (`[io]`), METIS graph partitioning
(`[partition]`), Flax-lifted SDE integration (`[sde]` / `[flax]`), and the full
test/lint toolchain (`[dev]`):

```bash
git clone https://github.com/google-research/swirl-fem.git
cd swirl-fem
pip install -e ".[dev]"
```

## Distributed Sharding Quickstart

```python
import jax
import numpy as np
from swirl_fem.common import premesh_commons
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.navier_stokes import navier_stokes

jax.config.update('jax_enable_x64', True)

jax_mesh = make_mesh((4,), ('domain',))
premesh = premesh_commons.unit_cube_mesh(
    num_elements_per_dim=16,
    ndim=2,
    periodic_dims=(0, 1),
    partitions=np.array([[0, 1], [2, 3]], dtype=np.int32),
)
sem = navier_stokes.StokesSEM.create(
    premesh,
    boundary_conditions={},
    order=4,
    axis_name='domain',
    jax_mesh=jax_mesh,
)
```

All dynamic fields of `Mesh`, `FiniteElementSpace`, and `StokesSEM` are JAX
PyTrees placed on `NamedSharding(jax_mesh, PartitionSpec('domain'))` (supporting
both `AxisType.Auto` and `AxisType.Explicit`, 1D and multi-axis meshes, uneven
partition padding, and combined intra-/inter-partition periodicity), and
differentiate through `sem.jit(...)` / `jax.shard_map(..., check_vma=True)`.

## Package Structure

- `swirl_fem.core`: Reference-element barycentric interpolation and quadrature
  (`interpolation`), direct-stiffness `gather`/`scatter`/`exchange`
  (`gather_scatter`), `p`-refinement (`mesh_refiner`), host `Premesh` and
  sharded `Mesh` PyTrees (`premesh`, `mesh`), and `FiniteElementSpace` +
  variational q-functions + shared `BCType` (`fespace`).
- `swirl_fem.common`: Hypercube facet utilities (`facet_util`), structured mesh
  builders (`premesh_commons`), Gmsh I/O (`mesh_reader`), and METIS partitioning
  (`mesh_partitioner`).
- `swirl_fem.communication`: `make_mesh`, `device_put_sharded`, and
  `jit_distributed` (`jit_distributed`), explicit VMA helpers (`vma`),
  `SemiTracedScalar` (`semi_traced_scalar`), parallel prefix scan/all-reduce
  (`pscan`), and dynamic sparse all-to-all crystal routing (`crystal_router`).
- `swirl_fem.linalg`: Single-device and distributed preconditioned conjugate
  gradients and implicit-VJP symmetric CG (`cg`).
- `swirl_fem.examples`: Single-device, periodic, and distributed Poisson solver
  (`poisson`).
- `swirl_fem.navier_stokes`: $\mathbb{P}_N / \mathbb{P}_{N-2}$ BDF$k$
  fractional-step spectral element Navier-Stokes solver (`navier_stokes`).
- `swirl_fem.sde`: Fixed-step Stratonovich Euler-Heun (`sdeint`, O(1)-memory
  `sdeint_stateless`), adaptive PI/PID Stratonovich Heun (`sdeint_adaptive`)
  with fused-VJP continuous adjoint gradients, O(1)-memory `VirtualBrownianTree`
  (`brownian_tree`), and Flax Linen lifted transforms (`nn_sdeint`,
  `nn_sdeint_adaptive` in `flax_nn_sde`).

## NiLES

The experimental NiLES turbulence-closure project has moved to
[swirl-dynamics](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/niles).

## Running Tests

```bash
pytest -n auto swirl_fem
```

By default, `conftest.py` enables 64-bit precision and 12 virtual CPU devices
unless `JAX_ENABLE_X64`, `JAX_NUM_CPU_DEVICES`, or `XLA_FLAGS` is already set.
