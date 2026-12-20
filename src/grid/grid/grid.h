#ifndef GRID_H
#define GRID_H

#include <gas/flow_state.h>
#include <graph_colouring/graph_colouring.h>
#include <grid/cell.h>
#include <grid/grid_io.h>
#include <grid/interface.h>
#include <linear_algebra/crs.h>
#include <parallel/parallel.h>

// #include <limits>
#include <util/types.h>

#include <nlohmann/json.hpp>

using json = nlohmann::json;

// forward declarations
template <typename T, class MemModel>
class GridMotionDriver;

template <typename T, class MemSpace, class ExecSpace, class Layout>
class WLSGradient;

struct InternalBoundaryMap {
    size_t local_cell_id;
    size_t mapped_cell_local_id;
    size_t ghost_cell_id;
    size_t local_face_id;
};

// The main GridBlock
template <class MemModel, typename T, class ExecSpace = Kokkos::DefaultExecutionSpace,
          class Layout = Kokkos::DefaultExecutionSpace::array_layout>
class GridBlock {
public:
    using execution_space = ExecSpace;
    using memory_space = typename execution_space::memory_space;
    using array_layout = Layout;
    using host_execution_space = Kokkos::DefaultHostExecutionSpace;
    using host_mirror_mem_space = host_execution_space::memory_space;
    using mirror_type = GridBlock<MemModel, T, host_execution_space, array_layout>;
    using GridBlock_type = GridBlock<MemModel, T, ExecSpace, Layout>;
    using CrsGraphType = Ibis::CrsGraph<int, int, array_layout, memory_space>;

public:
    GridBlock() {}

    GridBlock(const GridIO& grid_io, json& config) { init_grid_block(grid_io, config); }

    GridBlock(std::string dir_name, json& config) {
        std::filesystem::path base_dir = dir_name;
        std::filesystem::path grid_path = base_dir / config.at("grid_file_name");
        int id = config.at("id");
        GridIO grid_io;
        if (config.contains("cell_map_file_name")) {
            std::filesystem::path cell_map_path =
                base_dir / config.at("cell_map_file_name");
            grid_io = GridIO(grid_path.string(), cell_map_path.string(), id);
        } else {
            grid_io = GridIO(grid_path.string(), id);
        }
        init_grid_block(grid_io, config);
    }

    GridBlock(Vertices<T, execution_space, array_layout> vertices,
              Interfaces<T, execution_space, array_layout> interfaces,
              Cells<T, execution_space, array_layout> cells, size_t dim,
              size_t num_valid_cells, size_t num_ghost_cells,
              std::unordered_map<std::string, Field<size_t, array_layout, memory_space>>
                  ghost_cells,
              std::unordered_map<std::string, Field<size_t, array_layout, memory_space>>
                  boundary_faces,
              std::vector<std::string> boundary_tags)
        : vertices_(vertices),
          interfaces_(interfaces),
          cells_(cells),
          dim_(dim),
          num_valid_cells_(num_valid_cells),
          num_ghost_cells_(num_ghost_cells),
          ghost_cells_(ghost_cells),
          boundary_faces_(boundary_faces),
          boundary_tags_(boundary_tags) {}

    GridBlock(
        Vertices<T, execution_space, array_layout> vertices,
        Interfaces<T, execution_space, array_layout> interfaces,
        Cells<T, execution_space, array_layout> cells, size_t dim, size_t num_valid_cells,
        size_t num_ghost_cells, size_t number_internal_ghost_cells,
        std::unordered_map<std::string, Field<size_t, array_layout, memory_space>>
            ghost_cells,
        std::unordered_map<std::string, Field<size_t, array_layout, memory_space>>
            boundary_faces,
        std::vector<std::string> boundary_tags,
        std::unordered_map<size_t, Field<InternalBoundaryMap, array_layout, memory_space>>
            internal_boundary_map)
        : vertices_(vertices),
          interfaces_(interfaces),
          cells_(cells),
          dim_(dim),
          num_valid_cells_(num_valid_cells),
          num_ghost_cells_(num_ghost_cells),
          num_internal_ghost_cells_(number_internal_ghost_cells),
          ghost_cells_(ghost_cells),
          boundary_faces_(boundary_faces),
          boundary_tags_(boundary_tags),
          internal_boundary_map_(internal_boundary_map) {}

    GridBlock(size_t num_vertices, size_t num_faces, size_t num_valid_cells,
              size_t num_ghost_cells, size_t dim, size_t num_cell_vertex_ids,
              size_t num_face_vertex_ids, size_t num_face_ids,
              std::unordered_map<std::string, size_t> ghost_cell_sizes,
              std::unordered_map<std::string, size_t> boundary_face_sizes) {
        num_valid_cells_ = num_valid_cells;
        num_ghost_cells_ = num_ghost_cells;
        dim_ = dim;
        // int num_total_cells = num_valid_cells + num_ghost_cells;
        vertices_ = Vertices<T, execution_space, array_layout>(num_vertices);
        interfaces_ =
            Interfaces<T, execution_space, array_layout>(num_faces, num_face_vertex_ids);
        cells_ = Cells<T, execution_space, array_layout>(
            num_valid_cells, num_ghost_cells, num_cell_vertex_ids, num_face_ids);
        ghost_cells_ =
            std::unordered_map<std::string, Field<size_t, array_layout, memory_space>>{};
        boundary_faces_ =
            std::unordered_map<std::string, Field<size_t, array_layout, memory_space>>{};
        for (auto const& [key, val] : ghost_cell_sizes) {
            ghost_cells_.insert(
                {key, Field<size_t, array_layout, memory_space>("bc_cells", val)});
        }
        for (auto const& [key, val] : boundary_face_sizes) {
            boundary_faces_.insert(
                {key, Field<size_t, array_layout, memory_space>("bc_faces", val)});
        }
    }

    void init_grid_block(const GridIO& grid_io, json& config) {
        dim_ = grid_io.dim();
        id_ = config.at("id");
        json boundaries = config.at("boundaries");

        // set the positions of the vertices
        std::vector<Vertex<Ibis::real>> vertices = grid_io.vertices();
        vertices_ = Vertices<T, execution_space, array_layout>(vertices.size());
        auto host_vertices = vertices_.host_mirror();
        for (size_t i = 0; i < vertices.size(); i++) {
            host_vertices.set_vertex_position(i, vertices[i].pos());
        }
        vertices_.deep_copy(host_vertices);

        // process the cell information
        std::vector<std::vector<size_t>> cell_vertices{};
        std::vector<ElemType> cell_shapes{};
        std::vector<std::vector<size_t>> cell_interface_ids = grid_io.cell_face_ids();
        std::vector<ElemIO> cells = grid_io.cells();
        num_valid_cells_ = cells.size();
        for (size_t cell_i = 0; cell_i < cells.size(); cell_i++) {
            cell_vertices.push_back(cells[cell_i].vertex_ids());
            cell_shapes.push_back(cells[cell_i].cell_type());
        }

        // process the interface information
        std::vector<ElemIO> faces = grid_io.faces();
        size_t num_faces = faces.size();
        std::vector<std::vector<size_t>> interface_vertices{};
        std::vector<ElemType> interface_shapes{};
        for (size_t face_i = 0; face_i < num_faces; face_i++) {
            interface_vertices.push_back(faces[face_i].vertex_ids());
            interface_shapes.push_back(faces[face_i].cell_type());
        }

        std::unordered_map<size_t, size_t> ghost_cell_map =
            setup_physical_boundaries(grid_io, boundaries, cell_vertices, cell_shapes);
        std::unordered_map<size_t, size_t> internal_boundary_ghost_cell_map =
            setup_internal_boundaries(grid_io);
        ghost_cell_map.merge(internal_boundary_ghost_cell_map);
        setup_face_markers(grid_io);

        interfaces_ = Interfaces<T, execution_space, array_layout>(interface_vertices,
                                                                   interface_shapes);

        cells_ = Cells<T, execution_space, array_layout>(
            cell_vertices, cell_interface_ids, cell_shapes, num_valid_cells_,
            num_ghost_cells_);

        // compute geometric and connectivity properties of the grid
        // The order these are done in is important -- some things
        // rely on other properties already being set
        interfaces_.compute_centres(vertices_);
        interfaces_.compute_areas(vertices_);
        interfaces_.compute_orientations(vertices_);
        cells_.compute_centroids(vertices_, interfaces_);
        compute_interface_connectivity(ghost_cell_map);
        cells_.compute_volumes(vertices_, interfaces_);
        compute_cell_neighbours();
        compute_ghost_cell_centres();
        setup_vertex_face_connectivity();

        // initialise grid motion
        json grid_motion_config = config.at("motion");
        moving_grid_ = grid_motion_config.at("enabled");
        if (moving_grid_) {
            face_vel_ = Vector3s<T, Layout, memory_space>(num_interfaces());
        }

        transfer_internal_boundary_volumes();
        transfer_internal_boundary_centroids();

        initialised_ = true;
    }

    void compute_geometric_data() {
        interfaces_.compute_centres(vertices_);
        interfaces_.compute_areas(vertices_);
        cells_.compute_centroids(vertices_, interfaces_);
        cells_.compute_volumes(vertices_, interfaces_);
        compute_ghost_cell_centres();
        if (grad_calc_) {
            compute_gradient_weights();
        }
    }

    void compute_interface_connectivity(std::unordered_map<size_t, size_t> ghost_cells) {
        auto this_interfaces = interfaces_;
        auto this_cells = cells_;
        Kokkos::parallel_for(
            "compute_interface_connectivity",
            Kokkos::RangePolicy<execution_space>(0, num_valid_cells_),
            KOKKOS_LAMBDA(const size_t cell_i) {
                auto face_ids = this_cells.faces().face_ids(cell_i);
                T cell_x = this_cells.centroids().x(cell_i);
                T cell_y = this_cells.centroids().y(cell_i);
                T cell_z = this_cells.centroids().z(cell_i);
                for (size_t face_i = 0; face_i < face_ids.size(); face_i++) {
                    size_t face_id = face_ids[face_i];

                    // vector from the face centre to the cell centre
                    T dx = this_interfaces.centre().x(face_id) - cell_x;
                    T dy = this_interfaces.centre().y(face_id) - cell_y;
                    T dz = this_interfaces.centre().z(face_id) - cell_z;

                    // dot product of the vector from centre to centre with
                    // the interface normal vector
                    T dot = dx * this_interfaces.norm().x(face_id) +
                            dy * this_interfaces.norm().y(face_id) +
                            dz * this_interfaces.norm().z(face_id);
                    if (dot > 0.0) {
                        // cell is on the left of the face
                        this_interfaces.attach_cell_left(cell_i, face_id);
                        this_cells.faces().set_outsign(cell_i, face_i, 1);
                    } else {
                        // cell is on the right of face
                        this_interfaces.attach_cell_right(cell_i, face_id);
                        this_cells.faces().set_outsign(cell_i, face_i, -1);
                    }
                }
            });
        // TODO: loop through the ghost cells and attach them to
        // the other side of the interface.
        // Think about how to do this on the GPU
        auto interfaces_host = interfaces_.host_mirror();
        interfaces_host.deep_copy(interfaces_);
        for (auto boundary : ghost_cells) {
            int face_id = boundary.first;
            int ghost_cell_id = boundary.second;
            if (interfaces_host.left_cell(face_id) ==
                std::numeric_limits<size_t>::max()) {
                interfaces_host.attach_cell_left(ghost_cell_id, face_id);
            } else {
                interfaces_host.attach_cell_right(ghost_cell_id, face_id);
            }
        }
        interfaces_.deep_copy(interfaces_host);
    }

    mirror_type host_mirror() const {
        auto vertices = vertices_.host_mirror();
        auto interfaces = interfaces_.host_mirror();
        auto cells = cells_.host_mirror();
        std::unordered_map<std::string,
                           Field<size_t, array_layout, host_mirror_mem_space>>
            ghost_cells{};
        std::unordered_map<std::string,
                           Field<size_t, array_layout, host_mirror_mem_space>>
            boundary_faces{};

        for (auto const& [key, val] : ghost_cells_) {
            ghost_cells.insert({key, val.host_mirror()});
        }
        for (auto const& [key, val] : boundary_faces_) {
            boundary_faces.insert({key, val.host_mirror()});
        }

        std::unordered_map<
            size_t, Field<InternalBoundaryMap, array_layout, host_mirror_mem_space>>
            internal_boundary_map;
        for (size_t other_block : other_blocks()) {
            internal_boundary_map.insert(
                {other_block, internal_boundary_map_.at(other_block).host_mirror()});
        }

        return mirror_type(vertices, interfaces, cells, dim_, num_valid_cells_,
                           num_ghost_cells_, num_internal_ghost_cells_, ghost_cells,
                           boundary_faces, boundary_tags_, internal_boundary_map);
    }

    template <class OtherSpace>
    void deep_copy(const GridBlock<MemModel, T, OtherSpace, Layout>& other) {
        vertices_.deep_copy(other.vertices_);
        interfaces_.deep_copy(other.interfaces_);
        cells_.deep_copy(other.cells_);
        for (size_t i = 0; i < boundary_tags_.size(); i++) {
            std::string tag = boundary_tags_[i];
            ghost_cells_.at(tag).deep_copy(other.ghost_cells_.at(tag));
            boundary_faces_.at(tag).deep_copy(other.boundary_faces_.at(tag));
        }

        other_blocks_ = other.other_blocks_;
        for (size_t other_block : other_blocks()) {
            internal_boundary_map_[other_block].deep_copy(
                other.internal_boundary_map_.at(other_block));
        }
        for (size_t other_block_i = 0; other_block_i < other.other_blocks_.size();
             other_block_i++) {
            volume_comm_ = other.volume_comm_;
            position_comm_ = other.position_comm_;
        }
    }

    bool operator==(const GridBlock& other) const {
        return (vertices_ == other.vertices_) && (interfaces_ == other.interfaces_) &&
               (cells_ == other.cells_);
    }

    KOKKOS_INLINE_FUNCTION
    Vertices<T, execution_space, array_layout>& vertices() { return vertices_; }

    KOKKOS_INLINE_FUNCTION
    const Vertices<T, execution_space, array_layout>& vertices() const {
        return vertices_;
    }

    KOKKOS_INLINE_FUNCTION
    size_t num_vertices() const { return vertices_.size(); }

    KOKKOS_INLINE_FUNCTION
    Interfaces<T, execution_space, array_layout>& interfaces() { return interfaces_; }

    KOKKOS_INLINE_FUNCTION
    const Interfaces<T, execution_space, array_layout>& interfaces() const {
        return interfaces_;
    }

    KOKKOS_INLINE_FUNCTION
    size_t num_interfaces() const { return interfaces_.size(); }

    KOKKOS_INLINE_FUNCTION
    Cells<T, execution_space, array_layout>& cells() { return cells_; }

    KOKKOS_INLINE_FUNCTION
    const Cells<T, execution_space, array_layout>& cells() const { return cells_; }

    KOKKOS_INLINE_FUNCTION
    size_t num_cells() const { return num_valid_cells_; }

    KOKKOS_INLINE_FUNCTION
    size_t ghost_cell_start_index() const { return num_valid_cells_; }

    KOKKOS_INLINE_FUNCTION
    size_t internal_boundary_cell_start_index() const {
        return num_valid_cells_ + num_ghost_cells_ - num_internal_ghost_cells_;
    }

    KOKKOS_INLINE_FUNCTION
    size_t num_ghost_cells() const { return num_ghost_cells_; }

    KOKKOS_INLINE_FUNCTION
    size_t num_total_cells() const { return num_valid_cells_ + num_ghost_cells_; }

    KOKKOS_INLINE_FUNCTION
    bool is_valid(const size_t i) const { return i < num_valid_cells_; }

    KOKKOS_INLINE_FUNCTION
    bool is_ghost(const size_t i) const { return i >= num_valid_cells_; }

    const Field<size_t, array_layout, memory_space>& marked_faces(
        std::string marker) const {
        return markers_.at(marker);
    }

    const Field<size_t, array_layout, memory_space>& marked_vertices(
        std::string marker) const {
        return marked_vertices_.at(marker);
    }

    const Field<size_t, array_layout, memory_space>& boundary_faces(
        std::string boundary_tag) const {
        return boundary_faces_.at(boundary_tag);
    }

    const Field<size_t, array_layout, memory_space>& ghost_cells(
        std::string boundary_tag) const {
        return ghost_cells_.at(boundary_tag);
    }

    const std::vector<std::string>& boundary_tags() const { return boundary_tags_; }

    KOKKOS_INLINE_FUNCTION
    size_t dim() const { return dim_; }

    KOKKOS_INLINE_FUNCTION
    size_t id() const { return id_; }

    // this method requires the interface connectivity be set up correctly
    void compute_cell_neighbours() {
        auto this_interfaces = interfaces_;
        auto this_cells = cells_;
        Kokkos::parallel_for(
            "cell neighbours", num_cells(), KOKKOS_LAMBDA(const size_t cell_i) {
                auto cell_faces = this_cells.faces().face_ids(cell_i);
                for (size_t face_i = 0; face_i < cell_faces.size(); face_i++) {
                    size_t iface = cell_faces(face_i);
                    size_t neighbour;
                    size_t left_cell = this_interfaces.left_cell(iface);
                    if (left_cell == cell_i) {
                        neighbour = this_interfaces.right_cell(iface);
                    } else {
                        neighbour = left_cell;
                    }
                    this_cells.set_cell_neighbour(cell_i, face_i, neighbour);
                }
            });
    }

    // compute the cell centres of ghost cells by mirroring the cell
    // centre of the valid cell about the interface
    // needs to be called after setup_boundaries, compute_geometric_data,
    // and compute_interface_connectivity
    void compute_ghost_cell_centres() {
        auto this_interfaces = interfaces_;
        auto this_cells = cells_;
        size_t num_valid_cells = num_valid_cells_;
        for (auto& boundary : boundary_faces_) {
            auto boundary_faces = boundary_faces_[boundary.first];
            Kokkos::parallel_for(
                "ghost_cell_centres", boundary_faces.size(),
                KOKKOS_LAMBDA(const size_t face_i) {
                    // get the id of the cell to the left and right
                    // of this interface
                    size_t iface = boundary_faces(face_i);
                    size_t left_cell = this_interfaces.left_cell(iface);
                    size_t right_cell = this_interfaces.right_cell(iface);
                    size_t valid_cell;
                    size_t ghost_cell;
                    if (left_cell < num_valid_cells) {
                        valid_cell = left_cell;
                        ghost_cell = right_cell;
                    } else {
                        valid_cell = right_cell;
                        ghost_cell = left_cell;
                    }

                    // compute the vector from the valid cell centre to the
                    // centre of the interface
                    T face_x = this_interfaces.centre().x(iface);
                    T face_y = this_interfaces.centre().y(iface);
                    T face_z = this_interfaces.centre().z(iface);
                    T dx = face_x - this_cells.centroids().x(valid_cell);
                    T dy = face_y - this_cells.centroids().y(valid_cell);
                    T dz = face_z - this_cells.centroids().z(valid_cell);

                    // extrapolate the ghost cell centre
                    this_cells.centroids().x(ghost_cell) = face_x + dx;
                    this_cells.centroids().y(ghost_cell) = face_y + dy;
                    this_cells.centroids().z(ghost_cell) = face_z + dz;
                });
        }
    }

public:
    // this should be called after setup_physical_boundaries, so that
    // the ghost cells for internal boundaries appear after the physical
    // boundaries in the arrays of cells
    std::unordered_map<size_t, size_t> setup_internal_boundaries(const GridIO& grid_io) {
        std::vector<CellMapping> internal_boundaries = grid_io.cell_mapping();

        // A cell can have more than one face on the boundary with the same block, so
        // cell ids alone don't give a unique order. Start from the order of the global
        // face ids, which both blocks agree on, so that the stable sort below orders
        // these faces the same way in both blocks.
        std::sort(internal_boundaries.begin(), internal_boundaries.end(),
                  [](const CellMapping& a, const CellMapping& b) {
                      return a.global_face < b.global_face;
                  });

        // map for each external block, which cells connect to which cells
        std::unordered_map<size_t, std::vector<InternalBoundaryMap>>
            internal_boundary_map;

        // ghost cell map for attaching interfaces later (face_id -> ghost_cell_id)
        std::unordered_map<size_t, size_t> ghost_cell_map;

        // Step 1: sort internal_boundaries into an unordered map with
        // the other block
        num_internal_ghost_cells_ = 0;
        for (CellMapping& cell_mapping : internal_boundaries) {
            size_t ghost_cell_id = num_valid_cells_ + num_ghost_cells_;
            ghost_cell_map[cell_mapping.local_face] = ghost_cell_id;
            num_internal_ghost_cells_++;
            num_ghost_cells_++;
            size_t other_block = cell_mapping.other_block;

            if (internal_boundary_map.find(other_block) == internal_boundary_map.end()) {
                // we haven't seen a connection to this block yet, so we'll add it
                other_blocks_.push_back(other_block);
                internal_boundary_map.insert({other_block, {}});
            }

            internal_boundary_map[other_block].push_back(
                InternalBoundaryMap(cell_mapping.local_cell, cell_mapping.other_cell,
                                    ghost_cell_id, cell_mapping.local_face));
        }

        // To ensure both boundaries pack/unpack buffers in the same order
        // we will sort all the lists into ascending order of boundary cells
        // of the block with the lower grid id.
        size_t id = id_;
        for (auto& [other_block, boundary_map] : internal_boundary_map) {
            std::stable_sort(
                boundary_map.begin(), boundary_map.end(),
                [id, other_block](const InternalBoundaryMap& a,
                                  const InternalBoundaryMap& b) {
                    if (id < other_block) {
                        return a.local_cell_id < b.local_cell_id;
                    } else {
                        return a.mapped_cell_local_id < b.mapped_cell_local_id;
                    }
                });
        }

        // The communicators are indexed in the same order as other_blocks_, so we have
        // to loop over other_blocks_ here. The iteration order of the unordered_map
        // is unspecified.
        for (size_t other_block : other_blocks_) {
            internal_boundary_map_.insert(
                {other_block,
                 Field<InternalBoundaryMap, array_layout, memory_space>(
                     "internal_boundary_map", internal_boundary_map[other_block])});
            position_comm_.push_back(Ibis::SymmetricComm<MemModel, T>(
                other_block, internal_boundary_map[other_block].size() * dim_));
            volume_comm_.push_back(Ibis::SymmetricComm<MemModel, T>(
                other_block, internal_boundary_map[other_block].size()));
        }

        return ghost_cell_map;
    }

    void transfer_internal_boundary_volumes() {
        auto volumes = cells_.volumes();

        // step 0: Post receives
        for (auto& comm : volume_comm_) {
            comm.expect_receive();
        }

        // step 1: back send buffer
        for (size_t boundary_i = 0; boundary_i < other_blocks().size(); boundary_i++) {
            size_t other_block_ = other_block(boundary_i);
            Ibis::SymmetricComm<MemModel, T>& comm = volume_comm_[boundary_i];
            auto boundary_map = internal_boundary_map(other_block_);
            auto buffer = comm.send_buf();

            Ibis::parallel_for(
                "Grid::pack_volume_buffer", boundary_map.size(),
                KOKKOS_LAMBDA(const size_t cell_i) {
                    size_t cell_to_pack = boundary_map(cell_i).local_cell_id;
                    buffer(cell_i) = volumes(cell_to_pack);
                });
            comm.send();
        }

        for (auto& comm : volume_comm_) {
            comm.receive();
        }

        // Step 3: unpack the receive buffer
        for (size_t boundary_i = 0; boundary_i < other_blocks().size(); boundary_i++) {
            size_t other_block_ = other_block(boundary_i);
            Ibis::SymmetricComm<MemModel, T>& comm = volume_comm_[boundary_i];
            auto boundary_map = internal_boundary_map(other_block_);
            auto buffer = comm.recv_buf();

            Ibis::parallel_for(
                "Grid::unpack_volume_buffer", boundary_map.size(),
                KOKKOS_LAMBDA(const size_t cell_i) {
                    size_t cell_to_unpack_to = boundary_map(cell_i).ghost_cell_id;
                    volumes(cell_to_unpack_to) = buffer(cell_i);
                });
        }
    }

    void transfer_internal_boundary_centroids() {
        size_t dim = dim_;
        size_t num_vars = dim;
        auto centroids = cells_.centroids();
        size_t num_other_blocks = other_blocks_.size();

        // Step 0: Post a receive so that we can wait for incoming data
        for (auto& comm : position_comm_) {
            comm.expect_receive();
        }

        // Step 1: pack send buffers
        for (size_t boundary_i = 0; boundary_i < num_other_blocks; boundary_i++) {
            size_t other_block_ = other_block(boundary_i);
            Ibis::SymmetricComm<MemModel, T>& comm = position_comm_[boundary_i];
            auto boundary_map = internal_boundary_map(other_block_);
            auto buffer = comm.send_buf();

            // the parallel work of packing the data
            Ibis::parallel_for(
                "FV::pack_send_buffer", boundary_map.size(),
                KOKKOS_LAMBDA(const size_t cell_i) {
                    size_t cell_to_pack = boundary_map(cell_i).local_cell_id;
                    size_t start_index = cell_i * num_vars;
                    buffer(start_index + 0) = centroids.x(cell_to_pack);
                    buffer(start_index + 1) = centroids.y(cell_to_pack);
                    if (dim == 3) {
                        buffer(start_index + 2) = centroids.z(cell_to_pack);
                    }
                });
            comm.send();
        }

        // Step 2: receive data
        for (auto& comm : position_comm_) {
            comm.receive();
        }

        // Step 3: unpack receive buffers
        for (size_t boundary_i = 0; boundary_i < num_other_blocks; boundary_i++) {
            size_t other_block_ = other_block(boundary_i);
            Ibis::SymmetricComm<MemModel, T>& comm = position_comm_[boundary_i];
            auto boundary_map = internal_boundary_map(other_block_);
            auto buffer = comm.recv_buf();

            // unpack the buffer
            Ibis::parallel_for(
                "FV::unpack_recv_buffer", boundary_map.size(),
                KOKKOS_LAMBDA(const size_t cell_i) {
                    size_t cell_to_unpack_to = boundary_map(cell_i).ghost_cell_id;
                    size_t start_index = cell_i * num_vars;
                    centroids.x(cell_to_unpack_to) = buffer(start_index + 0);
                    centroids.y(cell_to_unpack_to) = buffer(start_index + 1);
                    if (dim == 3) {
                        centroids.z(cell_to_unpack_to) = buffer(start_index + 2);
                    }
                });
        }
    }

    // Get the IDs of the ghost cells in the current block along a boundary with
    // other_block
    const Field<InternalBoundaryMap, array_layout, memory_space> internal_boundary_map(
        size_t other_block) const {
        return internal_boundary_map_.at(other_block);
    }

    // Get the IDs of the other block connected to this block
    const std::vector<size_t> other_blocks() const { return other_blocks_; }

    // Get the IDs of the other block connected to this block
    size_t other_block(size_t i) const { return other_blocks_[i]; }

    std::unordered_map<size_t, size_t> setup_physical_boundaries(
        const GridIO& grid_io, json& boundaries,
        std::vector<std::vector<size_t>>& cell_vertices,
        std::vector<ElemType> cell_shapes) {
        (void)cell_vertices;
        (void)cell_shapes;
        num_ghost_cells_ = 0;
        const InterfaceLookup& interfaces = grid_io.interface_lookup();
        std::unordered_map<size_t, size_t> ghost_cell_map;  // face_id -> ghost_cell_id
        for (auto& [bc_label, boundary_config] : boundaries.items()) {
            std::vector<ElemIO> bc_faces = grid_io.markers()[bc_label];
            boundary_tags_.push_back(bc_label);

            // loop over all the boundary faces for this boundary, keeping
            // track of which cells and faces belong to this boundary
            std::vector<size_t> ghost_cells{};
            std::vector<size_t> boundary_faces{};
            for (size_t boundary_i = 0; boundary_i < bc_faces.size(); boundary_i++) {
                size_t face_id = interfaces.id(bc_faces[boundary_i].vertex_ids());
                boundary_faces.push_back(face_id);
                if (boundary_config.at("ghost_cells") == true) {
                    size_t ghost_cell_id = num_valid_cells_ + num_ghost_cells_;
                    num_ghost_cells_++;
                    ghost_cells.push_back(ghost_cell_id);
                    ghost_cell_map.insert({face_id, ghost_cell_id});
                } else {
                    ghost_cell_map.insert({face_id, -1});  // no ghost cell
                }
            }

            // keep track of which faces/cells belong to
            // which boundary
            ghost_cells_.insert({bc_label, Field<size_t, array_layout, memory_space>(
                                               "bc_cells", ghost_cells)});
            boundary_faces_.insert({bc_label, Field<size_t, array_layout, memory_space>(
                                                  "bc_faces", boundary_faces)});
        }
        return ghost_cell_map;
    }

    void setup_face_markers(const GridIO& grid_io) {
        // setup_face_markers should be called after setup_boundaries,
        // since it checks if markers have already been assigned to boundaries
        const InterfaceLookup& interfaces = grid_io.interface_lookup();
        for (auto& [marker_label, marker] : grid_io.markers()) {
            if (boundary_faces_.find(marker_label) == boundary_faces_.end()) {
                // this marker is not a boundary, so we'll allocate
                // some memory for these faces
                std::vector<size_t> marker_faces;
                marker_faces.reserve(marker.size());
                for (size_t face_i = 0; face_i < marker.size(); face_i++) {
                    size_t face_id = interfaces.id(marker[face_i].vertex_ids());
                    marker_faces.push_back(face_id);
                }
                markers_.insert({marker_label, Field<size_t, array_layout, memory_space>(
                                                   "marker_faces", marker_faces)});
            } else {
                // this marker is a boundary, so we'll point to the
                // faces on the boundary
                markers_.insert({marker_label, boundary_faces_[marker_label]});
            }

            // keep track of the vertices belonging to these marked faces
            std::vector<size_t> marked_vertices;
            for (size_t face_i = 0; face_i < marker.size(); face_i++) {
                std::vector<size_t> vertices = marker[face_i].vertex_ids();
                for (const size_t& vertex_id : vertices) {
                    if (std::find(marked_vertices.begin(), marked_vertices.end(),
                                  vertex_id) == marked_vertices.end()) {
                        marked_vertices.push_back(vertex_id);
                    }
                }
            }
            marked_vertices_.insert(
                {marker_label, Field<size_t, array_layout, memory_space>(
                                   "marked_vertices", marked_vertices)});
        }
    }

    void setup_vertex_face_connectivity() {
        std::vector<std::vector<size_t>> vertex_face_connections(num_vertices());
        auto vertex_ids = interfaces_.vertex_ids().host_mirror();
        vertex_ids.deep_copy(interfaces_.vertex_ids());
        for (size_t face_i = 0; face_i < interfaces_.size(); face_i++) {
            auto vertices_of_face = vertex_ids(face_i);
            for (size_t vertex_i = 0; vertex_i < vertices_of_face.size(); vertex_i++) {
                size_t vertex_id = vertices_of_face(vertex_i);
                vertex_face_connections[vertex_id].push_back(face_i);
            }
        }
        Ibis::RaggedArray<size_t, array_layout, ExecSpace> interface_ids(
            vertex_face_connections);
        vertices_.set_face_ids(interface_ids);
    }

    void allocate_gradient_weights() {
        grad_calc_ = std::shared_ptr<WLSGradient<T, MemModel, ExecSpace, Layout>>(
            new WLSGradient<T, MemModel, ExecSpace, Layout>(*this));
        grad_calc_->compute_weights(*this);
    }

    void compute_gradient_weights() { grad_calc_->compute_weights(*this); }

    WLSGradient<T, MemModel, ExecSpace, Layout>& grad_calc() const { return *grad_calc_; }

    GridIO to_grid_io() const {
        auto host_grid = host_mirror();
        host_grid.deep_copy(*this);

        // get the position of the vertices
        std::vector<Vertex<Ibis::real>> vertices;
        vertices.reserve(host_grid.num_vertices());
        for (size_t vertex_i = 0; vertex_i < host_grid.num_vertices(); vertex_i++) {
            Vector3<Ibis::real> pos{
                Ibis::real_part(host_grid.vertices_.positions().x(vertex_i)),
                Ibis::real_part(host_grid.vertices_.positions().y(vertex_i)),
                Ibis::real_part(host_grid.vertices_.positions().z(vertex_i))};
            vertices.push_back(Vertex<Ibis::real>(pos));
        }

        // get the vertices of each cell
        std::vector<ElemIO> cells;
        cells.reserve(host_grid.num_cells());
        for (size_t cell_i = 0; cell_i < host_grid.num_cells(); cell_i++) {
            ElemType cell_shape = host_grid.cells().shapes()(cell_i);
            auto cell_vertices = host_grid.cells().vertex_ids()(cell_i);
            std::vector<size_t> vertex_ids;
            vertex_ids.reserve(cell_vertices.size());
            for (size_t vertex_i = 0; vertex_i < cell_vertices.size(); vertex_i++) {
                vertex_ids.push_back(cell_vertices(vertex_i));
            }
            cells.push_back(ElemIO(vertex_ids, cell_shape, FaceOrder::Vtk));
        }

        // get the boundary conditions
        std::unordered_map<std::string, std::vector<ElemIO>> bcs;
        for (auto& [bc_tag, bc_faces] : host_grid.boundary_faces_) {
            size_t num_faces = bc_faces.size();
            std::vector<ElemIO> bc_elems;
            bc_elems.reserve(num_faces);
            for (size_t bc_face_i = 0; bc_face_i < num_faces; bc_face_i++) {
                size_t bc_face = bc_faces(bc_face_i);
                ElemType face_shape = host_grid.interfaces().shapes()(bc_face);
                auto bc_face_vertices = host_grid.interfaces().vertex_ids()(bc_face);
                std::vector<size_t> vertex_ids;
                vertex_ids.reserve(bc_face_vertices.size());
                for (size_t vertex_id = 0; vertex_id < bc_face_vertices.size();
                     vertex_id++) {
                    vertex_ids.push_back(bc_face_vertices(vertex_id));
                }
                bc_elems.push_back(ElemIO(vertex_ids, face_shape, FaceOrder::Vtk));
            }
            bcs.insert({bc_tag, bc_elems});
        }

        return GridIO(vertices, cells, bcs, dim_);
    }

    void compute_grid_motion(const FlowStates<T>& fs, const Vector3s<T>& vertex_vel) {
        motion_driver_->compute_vertex_velocities(fs, *this, vertex_vel);
        compute_face_vel(vertex_vel);
    }

    void set_motion_driver(std::shared_ptr<GridMotionDriver<T, MemModel>>& driver) {
        motion_driver_ = driver;
    }

    void compute_face_vel(const Vector3s<T, Layout, memory_space>& vertex_vel) {
        auto face_vertices = interfaces().vertex_ids();
        auto face_vel = face_vel_;
        Kokkos::parallel_for(
            "compute_face_velocity", num_interfaces(),
            KOKKOS_LAMBDA(const size_t face_i) {
                auto vertices = face_vertices(face_i);
                T vx = T(0.0);
                T vy = T(0.0);
                T vz = T(0.0);
                size_t num_vertices = vertices.size();
                for (size_t vertex_i = 0; vertex_i < num_vertices; vertex_i++) {
                    size_t vertex_id = vertices(vertex_i);
                    vx += vertex_vel.x(vertex_id);
                    vy += vertex_vel.y(vertex_id);
                    vz += vertex_vel.z(vertex_id);
                }
                face_vel.x(face_i) = vx / num_vertices;
                face_vel.y(face_i) = vy / num_vertices;
                face_vel.z(face_i) = vz / num_vertices;
            });
    }

    void set_vertex_positions(Vector3s<T, Layout, memory_space>& positions) {
        vertices_.set_positions(positions);
        compute_geometric_data();
    }

    const Vector3s<T, Layout, memory_space>& face_vel() const { return face_vel_; }

    Vector3s<T, Layout, memory_space>& face_vel() { return face_vel_; }

    bool moving() const { return moving_grid_; }

    bool is_initialised() const { return initialised_; }

    void transfer_interblock_cell_centres();

    void compute_graph(int distance) {
        if (!(distance == 1 || distance == 2)) {
            throw std::runtime_error("Grid graph distance should be 1 or 2");
        }

        if (distance == 1 && distance_1_graph_.row_map.size() == num_cells() + 1) {
            return;
        }
        if (distance == 2 && distance_2_graph_.row_map.size() == num_cells() + 1) {
            return;
        }

        auto grid_host = this->host_mirror();
        grid_host.deep_copy(*this);

        std::vector<int> serial_row_map{0};
        std::vector<int> serial_entries;
        auto neighbours = grid_host.cells().neighbour_cells();
        for (size_t cell_i = 0; cell_i < grid_host.num_cells(); cell_i++) {
            std::vector<int> row_entries;
            row_entries.push_back(cell_i);
            auto neighbour_cells = neighbours(cell_i);
            for (size_t neighbour_i = 0; neighbour_i < neighbour_cells.size();
                 neighbour_i++) {
                size_t neighbour_cell = neighbour_cells(neighbour_i);
                if (neighbour_cell < grid_host.num_cells()) {
                    row_entries.push_back(neighbour_cell);
                }

                if (distance == 2 && neighbour_cell < grid_host.num_cells()) {
                    auto neighbour_neighbours = neighbours(neighbour_cell);
                    for (size_t ngbr_ngbr_i = 0;
                         ngbr_ngbr_i < neighbour_neighbours.size(); ngbr_ngbr_i++) {
                        size_t ngbr_ngbr_cell = neighbour_neighbours(ngbr_ngbr_i);
                        if (ngbr_ngbr_cell != cell_i &&
                            ngbr_ngbr_cell < grid_host.num_cells()) {
                            row_entries.push_back(ngbr_ngbr_cell);
                        }
                    }
                }
            }
            std::sort(row_entries.begin(), row_entries.end());
            row_entries.erase(std::unique(row_entries.begin(), row_entries.end()),
                              row_entries.end());
            serial_entries.insert(serial_entries.end(), row_entries.begin(),
                                  row_entries.end());
            serial_row_map.push_back(serial_entries.size());
        }

        Ibis::Array1D<int, array_layout, memory_space> row_map("CrsGraph::row_map",
                                                               serial_row_map.size());
        Ibis::Array1D<int, array_layout, memory_space> entries("CrsGraph::entries",
                                                               serial_entries.size());
        auto row_map_h = Kokkos::create_mirror_view(row_map);
        auto entries_h = Kokkos::create_mirror_view(entries);
        for (size_t i = 0; i < serial_row_map.size(); i++) {
            row_map_h(i) = serial_row_map[i];
        }
        for (size_t i = 0; i < serial_entries.size(); i++) {
            entries_h(i) = serial_entries[i];
        }

        if (distance == 1) {
            distance_1_graph_.row_map = row_map;
            distance_1_graph_.entries = entries;
            Kokkos::deep_copy(distance_1_graph_.row_map, row_map_h);
            Kokkos::deep_copy(distance_1_graph_.entries, entries_h);

        } else if (distance == 2) {
            distance_2_graph_.row_map = row_map;
            distance_2_graph_.entries = entries;
            Kokkos::deep_copy(distance_2_graph_.row_map, row_map_h);
            Kokkos::deep_copy(distance_2_graph_.entries, entries_h);
        }
    }

    Ibis::CrsGraph<int, int, array_layout, memory_space> graph(int distance) {
        if (distance == 1) {
            return distance_1_graph_;
        }
        return distance_2_graph_;
    }

    Ibis::CrsGraph<int, int, array_layout, memory_space> graph(int distance) const {
        if (distance == 1) {
            return distance_1_graph_;
        }
        return distance_2_graph_;
    }

    void compute_colours() {
        // Compute distance-2 colouring on a distance-2 graph so we get
        // distance-4 colouring of the grid. This is required when any gradient
        // in included in the residual stencil, to ensure any cell is only affected
        // by one cell.
        compute_graph(2);
        using Colourer_type = GraphColourer<CrsGraphType>;
        std::unique_ptr<Colourer_type> colourer = make_grid_colourer<CrsGraphType>();
        colourer->compute_colouring(distance_2_graph_);
        colours_ = colourer->colours();
        num_colours_ = colourer->num_colours();
    }

    size_t colour_of_cell(size_t cell_i) { return colours_(cell_i); }

    Ibis::Array1D<int> colours() { return colours_; }

    int num_colours() const { return num_colours_; }

public:
    // The primary grid data structures
    Vertices<T, execution_space, array_layout> vertices_;
    Interfaces<T, execution_space, array_layout> interfaces_;
    Cells<T, execution_space, array_layout> cells_;

    // gradients
    std::shared_ptr<WLSGradient<T, MemModel, ExecSpace, Layout>> grad_calc_;

    // Some information about the grid
    size_t id_ = 0;
    size_t dim_;
    size_t num_valid_cells_;
    size_t num_ghost_cells_;
    size_t num_internal_ghost_cells_;

    // information about which faces are on physical boundaries, and which ghost
    // cells belong to which boundary
    std::unordered_map<std::string, Field<size_t, array_layout, memory_space>>
        ghost_cells_;
    std::unordered_map<std::string, Field<size_t, array_layout, memory_space>>
        boundary_faces_;
    std::vector<std::string> boundary_tags_;

    // Interblock communication
    std::vector<Ibis::SymmetricComm<MemModel, T>> position_comm_;
    std::vector<Ibis::SymmetricComm<MemModel, T>> volume_comm_;
    std::vector<size_t> other_blocks_;
    std::unordered_map<size_t, Field<InternalBoundaryMap, array_layout, memory_space>>
        internal_boundary_map_;

    // this contains all marked interfaces. This includes faces on the boundary,
    // and other faces that have been marked for one reason or another (e.g.
    // shock fitting)
    std::unordered_map<std::string, Field<size_t, array_layout, memory_space>> markers_;

    // vertices which belong to marked entities
    std::unordered_map<std::string, Field<size_t, array_layout, memory_space>>
        marked_vertices_;

    Ibis::CrsGraph<int, int, array_layout, memory_space> distance_1_graph_;
    Ibis::CrsGraph<int, int, array_layout, memory_space> distance_2_graph_;
    Ibis::Array1D<int, array_layout, memory_space> colours_;
    size_t num_colours_;

    // grid motion
    // GridMotion<T, execution_space, array_layout> motion_;
    bool moving_grid_;
    Vector3s<T, Layout, memory_space> face_vel_;
    std::shared_ptr<GridMotionDriver<T, MemModel>> motion_driver_;

    bool initialised_ = false;
};

#endif
