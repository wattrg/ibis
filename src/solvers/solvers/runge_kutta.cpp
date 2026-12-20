#include <finite_volume/primative_conserved_conversion.h>
#include <finite_volume/shock_fitting.h>
#include <gas/transport_properties.h>
#include <io/io.h>
#include <parallel/parallel.h>
#include <solvers/cfl.h>
#include <solvers/runge_kutta.h>
#include <solvers/solver.h>
#include <spdlog/spdlog.h>
#include <util/numeric_types.h>

#include <limits>

#ifdef Ibis_ENABLE_MPI
#include <ibis_mpi/ibis_mpi_conserved_quantities.h>
#include <ibis_mpi/ibis_mpi_dual.h>
#endif

// Implementation of Butcher tableau
Ibis::real ButcherTableau::a(size_t i, size_t j) { return a_[i - 1][j]; }
Ibis::real ButcherTableau::b(size_t i) { return b_[i]; }
Ibis::real ButcherTableau::c(size_t i) { return c_[i - 1]; }
size_t ButcherTableau::num_stages() { return num_stages_; }

template <class MemModel>
RungeKutta<MemModel>::RungeKutta(json config, GridBlock<MemModel, Ibis::real> grid,
                                 std::string grid_dir, std::string flow_dir)
    : Solver(grid_dir, flow_dir) {
    // configuration
    json solver_config = config.at("solver");
    max_time_ = solver_config.at("max_time");
    max_step_ = solver_config.at("max_step");
    print_frequency_ = solver_config.at("print_frequency");
    plot_frequency_ = solver_config.at("plot_frequency");
    residual_frequency_ = solver_config.at("residual_frequency");
    residuals_every_n_steps_ = solver_config.at("residuals_every_n_steps");
    plot_every_n_steps_ = solver_config.at("plot_every_n_steps");
    cfl_ = make_cfl_schedule(solver_config.at("cfl"));
    dt_init_ = solver_config.at("dt_init");

    // Butcher tableau
    tableau_ = ButcherTableau(solver_config.at("butcher_tableau"));

    // gas_model
    gas_model_ = IdealGas<Ibis::real>(config.at("gas_model"));
    trans_prop_ = TransportProperties<Ibis::real>(config.at("transport_properties"));

    // memory
    grid_ = grid;
    int number_cells = grid_.num_total_cells();
    int dim = grid_.dim();
    flow_ = FlowStates<Ibis::real>(number_cells);
    conserved_quantities_ = ConservedQuantities<Ibis::real>(number_cells, dim);
    k_ = std::vector<ConservedQuantities<Ibis::real>>(
        tableau_.num_stages(), ConservedQuantities<Ibis::real>(number_cells, dim));
    if (tableau_.num_stages() > 1) {
        k_tmp_ = ConservedQuantities<Ibis::real>(number_cells, dim);
        flow_tmp_ = FlowStates<Ibis::real>(number_cells);
    }
    fv_ = FiniteVolume<Ibis::real, MemModel>(grid_, config);

    // grid motion
    moving_grid_ = grid_.moving();
    if (moving_grid_) {
        json grid_config = config.at("grids")[grid_.id()];
        json grid_motion_config = grid_config.at("motion");
        auto grid_driver = build_grid_motion_driver<Ibis::real>(grid, grid_motion_config);
        grid_.set_motion_driver(grid_driver);
        vertex_vel_ = std::vector<Vector3s<Ibis::real>>(
            tableau_.num_stages(), Vector3s<Ibis::real>(grid.num_vertices()));

        if (tableau_.num_stages() > 1) {
            vertex_pos_tmp_ = Vector3s<Ibis::real>(grid.num_vertices());
        }
    }

    // progress
    time_since_last_plot_ = 0.0;
    t_ = 0.0;

    // input/output
    io_ = FVIO<Ibis::real, MemModel>(config, 1);

    config_ = config;
}

template <class MemModel>
int RungeKutta<MemModel>::initialise() {
    // read the grid and initial flow
    json meta_data;
    json grid_config = config_.at("grids")[grid_.id()];
    int ic_result =
        io_.read(flow_, grid_, gas_model_, trans_prop_, grid_config, meta_data, 0);
    int conversion_result =
        primatives_to_conserved(conserved_quantities_, flow_, gas_model_);
    dt_ = (dt_init_ > 0) ? dt_init_ : std::numeric_limits<Ibis::real>::max();

    // compute the initial residuals, and begin the residuals file
    function_eval_(flow_, conserved_quantities_, 0);
    if (residuals_every_n_steps_ > 0 || residual_frequency_ > 0) {
        if (is_master_()) {
            std::ofstream residual_file("log/residuals.dat", std::ios_base::out);
            residual_file << "time step wall_clock global mass momentum_x momentum_y "
                             "momentum_z energy\n";
        }
        write_residuals(0, 0.0);
    }

    return ic_result + conversion_result;
}

template <class MemModel>
int RungeKutta<MemModel>::finalise() {
    return 0;
}

template <class MemModel>
bool RungeKutta<MemModel>::is_master_() {
    return (Ibis::get_world_rank<MemModel>() == 0);
}

template <class MemModel>
void RungeKutta<MemModel>::estimate_dt() {
    // choose the size of time step to take. We take the smallest of
    //   1. The stable timestep
    //   2. 1.5 x the previous time step
    //   3. The time till the next plot needs to be written
    stable_dt_ = fv_.estimate_dt(flow_, grid_, gas_model_, trans_prop_);
    Ibis::real dt_startup = Ibis::min(cfl_->eval(t_) * stable_dt_, 1.5 * dt_);
    dt_ = Ibis::min(dt_startup, max_time_ - t_);
    if (plot_frequency_ > 0.0 && time_since_last_plot_ < plot_frequency_) {
        dt_ = Ibis::min(dt_, plot_frequency_ - time_since_last_plot_);
    }
}

template <class MemModel>
void RungeKutta<MemModel>::function_eval_(FlowStates<Ibis::real> fs,
                                          ConservedQuantities<Ibis::real>& cq,
                                          size_t index) {
    bool allow_reconstruction = true;
    Ibis::real global_limiter = 1.0;
    if (grid_.moving()) {
        fv_.compute_dudt(fs, vertex_vel_[index], cq, grid_, k_[index], gas_model_,
                         trans_prop_, allow_reconstruction, global_limiter);
    } else {
        fv_.compute_dudt(fs, grid_, k_[index], gas_model_, trans_prop_,
                         allow_reconstruction, global_limiter);
    }
}

template <class MemModel>
int RungeKutta<MemModel>::take_step(size_t step) {
    (void)step;

    // if (moving_grid_ && tableau_.num_stages() > 1) {
    // we need to save the initial grid vertex positions
    init_vertex_pos_ = grid_.vertices().positions();
    // }

    // this has to be done before the estimation of dt, as may set
    // values used to estimate the stable time step. It also serves
    // as the first stage of all the runge-kutta schemes
    // fv_.compute_dudt(flow_, grid_, k_[0], gas_model_, trans_prop_);
    function_eval_(flow_, conserved_quantities_, 0);

    // estimate the stable time step we can take. After this call,
    // dt_ will be set to the stable time step.
    estimate_dt();

    // the main part of the runge-kutta method. We've already done stage 0
    // so we start the loop at stage 1.
    for (size_t i = 1; i < tableau_.num_stages(); i++) {
        // The first evaluation for each row of the tabluea includes the initial state
        // so we treat it separately. Even if the coefficient for this stage is zero,
        // we do this step to make sure k_tmp_ is set correctly.
        apply_time_derivative(conserved_quantities_, k_tmp_, k_[0],
                              tableau_.a(i, 0) * dt_);
        if (moving_grid_) {
            add_scaled_vector(init_vertex_pos_, vertex_vel_[0], tableau_.a(i, 0) * dt_,
                              grid_.vertices().positions());
        }

        // The remaining coefficients for this row
        for (size_t j = 1; j < i; j++) {
            // If the coefficient for this particular stage is zero,
            // then we skip to save adding zero to every number
            if (tableau_.a(i, j) < 1e-14) continue;

            // accumulate the intermediate state for the next function evaluation
            k_tmp_.apply_time_derivative(k_[j], tableau_.a(i, j) * dt_);
            if (moving_grid_) {
                add_scaled_vector(grid_.vertices().positions(), vertex_vel_[i],
                                  tableau_.a(i, j) * dt_);
            }
        }

        // The function evaluation
        conserved_to_primatives(k_tmp_, flow_tmp_, gas_model_);
        if (moving_grid_) {
            grid_.compute_geometric_data();
        }
        function_eval_(flow_tmp_, k_tmp_, i);
    }

    // Update the solution
    for (size_t i = 0; i < tableau_.num_stages(); i++) {
        conserved_quantities_.apply_time_derivative(k_[i], tableau_.b(i) * dt_);

        if (moving_grid_) {
            add_scaled_vector(init_vertex_pos_, vertex_vel_[i], tableau_.b(i) * dt_);
        }
    }

    conserved_to_primatives(conserved_quantities_, flow_, gas_model_);
    if (moving_grid_) {
        grid_.set_vertex_positions(init_vertex_pos_);
    }

    // book keeping
    t_ += dt_;
    time_since_last_plot_ += dt_;
    time_since_last_residual_ += dt_;
    return 0;
}

template <class MemModel>
bool RungeKutta<MemModel>::print_this_step(unsigned int step) {
    if (step != 0 && step % print_frequency_ == 0) return true;
    return false;
}

template <class MemModel>
bool RungeKutta<MemModel>::residuals_this_step(unsigned int step) {
    if ((residuals_every_n_steps_ > 0) &&
        (step != 0 || (step % residuals_every_n_steps_ == 0)))
        return true;
    if (residual_frequency_ > 0 &&
        (time_since_last_residual_ >= residual_frequency_ - 1e-15))
        return true;
    return false;
}

template <class MemModel>
bool RungeKutta<MemModel>::write_residuals(unsigned int step, Ibis::real wc) {
    spdlog::debug("Writing residuals at step {}", step);
    // the norms are a global reduction, so all ranks must compute them
    ConservedQuantitiesNorm<Ibis::real> norms = L2_norms();
    if (is_master_()) {
        std::ofstream residual_file("log/residuals.dat", std::ios_base::app);
        norms.write_to_file(residual_file, wc, t_, step);
    }
    time_since_last_residual_ = 0;
    return true;
}

template <class MemModel>
bool RungeKutta<MemModel>::plot_this_step(unsigned int step) {
    if (plot_every_n_steps_ > 0 && step != 0 && step % plot_every_n_steps_ == 0)
        return true;

    if (plot_frequency_ > 0 && time_since_last_plot_ >= plot_frequency_ - 1e-15)
        return true;
    return false;
}

template <class MemModel>
int RungeKutta<MemModel>::plot_solution(unsigned int step) {
    int result = io_.write(flow_, fv_, grid_, gas_model_, trans_prop_, t_);
    time_since_last_plot_ = 0.0;
    io_.increment_time_index();
    if (Ibis::get_world_rank<MemModel>() == 0) {
        spdlog::info("  written flow solution: step {}, time {:.6e}", step, t_);
    }
    return result;
}

template <class MemModel>
void RungeKutta<MemModel>::print_progress(unsigned int step, Ibis::real wc) {
    spdlog::info(
        "  step: {:>8}, t = {:.6e} ({:.1f}%), dt = {:.6e} (cfl={:.1f}), wc = "
        "{:.1f}s",
        step, t_, t_ / max_time_ * 100, dt_, dt_ / stable_dt_, wc);
}
template <class MemModel>
std::string RungeKutta<MemModel>::stop_reason(unsigned int step) {
    if (t_ >= max_time_ - 1e-15)
        return "reached max time";  // subtract small amount to avoid round off
                                    // error
    if (step >= max_step_ - 1) return "reached max step";
    return "Shouldn't reach here";
}

template <class MemModel>
bool RungeKutta<MemModel>::stop_now(unsigned int step) {
    if (step >= max_step_ - 1) return true;
    if (t_ >= max_time_) return true;
    return false;
}

template <class MemModel>
ConservedQuantitiesNorm<Ibis::real> RungeKutta<MemModel>::L2_norms() {
    return k_[0].template L2_norms<MemModel>();
}

template class RungeKutta<SharedMem>;
template class RungeKutta<Mpi>;
