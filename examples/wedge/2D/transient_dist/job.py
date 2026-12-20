from pathlib import Path

mach = 3.0
T = 300
n_flows = 3
n_plots = 10
length = 1.0
gas_model = IdealGas(R=287.0)
gas_state = GasState()
gas_state.rho = 1.225
gas_state.T = T
gas_model.update_thermo_from_rhoT(gas_state)
vx = mach * gas_model.speed_of_sound(gas_state)
flow_state = FlowState(gas=gas_state, vx=vx)

config.convective_flux = ConvectiveFlux(
    flux_calculator=Ausmdv(), reconstruction_order=1
)

config.gas_model = gas_model

config.solver = RungeKutta(
    method="ssp-rk3",
    cfl=2.5,
    max_step=10000,
    max_time=n_flows * length / vx,
    plot_every_n_steps=-1,
    plot_frequency=n_flows / n_plots * length / vx,
    print_frequency=20,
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
