from pathlib import Path

mach = 3.0
T = 300
gas_model = IdealGas(R=287.0)
gas_state = GasState()
gas_state.rho = 1.225
gas_state.T = T
gas_model.update_thermo_from_rhoT(gas_state)
vx = mach * gas_model.speed_of_sound(gas_state)
flow_state = FlowState(gas=gas_state, vx=vx)

config.convective_flux = ConvectiveFlux(flux_calculator=Hanel(), reconstruction_order=2)

config.gas_model = gas_model

config.solver = SteadyState(
    cfl=10.0,
    max_steps=1000,
    print_frequency=10,
    plot_frequency=100,
    diagnostics_frequency=1,
    tolerance=1e-10,
    linear_solver=Gmres(tol=1e-1, max_iters=100, preconditioner=None),
)

# `ibis partition` writes one block_<i>.su2 file per partition. The blocks must
# be listed in order, as the cell maps refer to other blocks by index.
grid_dir = Path("partitioned_grid")
n_partitions = len(list(grid_dir.glob("block_*.su2")))
if n_partitions == 0:
    raise FileNotFoundError(f"No partitioned grids found in {grid_dir}")

config.grids = [
    Block(
        file_name=f"{grid_dir}/block_{i}.su2",
        cell_map_file_name=f"{grid_dir}/cell_map_block_{i}",
        initial_condition=flow_state,
        boundaries={
            "inflow": supersonic_inflow(flow_state),
            "outflow": supersonic_outflow(),
            "wall": slip_wall(),
        },
    )
    for i in range(n_partitions)
]
config.io = IO(flow_format=IOFormat.NativeText)
