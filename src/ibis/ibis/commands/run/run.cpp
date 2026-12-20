#include <grid/grid.h>
#include <ibis/commands/run/run.h>
#include <ibis/config.h>
#include <ibis_git_info.h>
#include <ibis_version.h>
#include <parallel/parallel.h>
#include <solvers/solver.h>
#include <spdlog/spdlog.h>

#include <Kokkos_Core.hpp>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

void print_header() {
    spdlog::info("ibis - cfd solver");
    spdlog::info("version: {}", Ibis::IBIS_VERSION);
    spdlog::info("git branch: {}", Ibis::GIT_BRANCH);
    if (Ibis::GIT_CLEAN_STATUS == "clean") {
        spdlog::info("git commit: {}", Ibis::GIT_COMMIT_HASH);
    } else {
        spdlog::info("git commit: {}-dirty", Ibis::GIT_COMMIT_HASH);
    }
    spdlog::info("revision date: {}", Ibis::GIT_COMMIT_DATE);
    spdlog::info("build date: {}", Ibis::IBIS_BUILD_DATE);
}

void print_config_info(json config) {
    spdlog::info("solver: {}", std::string(config.at("solver").at("name")));
    spdlog::info(
        "flux calculator: {}",
        std::string(config.at("convective_flux").at("flux_calculator").at("type")));
}

template <class MemModel>
int run(int argc, char* argv[]) {
    json directories = read_directories();
    json config = read_config(directories);


    std::string grid_dir = directories.at("grid_dir");
    std::string flow_dir = directories.at("flow_dir");
    Ibis::initialise<MemModel>(argc, argv);

    if (Ibis::get_world_rank<MemModel>() == 0) {
        print_header();
        print_config_info(config);
    }

    int result;

    {
        // we need to make the solver (and thus allocate all the kokkos memory)
        // inside a block, so that the solver (and thus all kokkos managed
        // memory) is removed before Kokkos::finalise is called
        std::unique_ptr<Solver> solver =
            make_solver<MemModel>(config, grid_dir, flow_dir);
        result = solver->solve();
    }
    if (Ibis::get_world_rank<MemModel>() == 0) {
        if (result != 0) {
            spdlog::error("run failed");
        } else {
            spdlog::info("run complete");
        }
    }

    Ibis::finalise<MemModel>();

    return result;
}
template int run<SharedMem>(int, char*[]);

#ifdef Ibis_ENABLE_MPI
template int run<Mpi>(int, char*[]);
#endif
