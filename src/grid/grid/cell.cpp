
#include <doctest/doctest.h>
#include <grid/cell.h>
#include <grid/interface.h>

template <typename T, class ExecSpace, class Layout>
void Cells<T, ExecSpace, Layout>::compute_centroids(
    const Vertices<T, execution_space, array_layout>& vertices,
    const Interfaces<T, execution_space, array_layout>& faces) {
    // for the moment, we're using the arithmatic average
    // of the points as the centroid. For cells that aren't
    // nicely shaped, this could be a very bad approximation
    (void)faces;
    auto centroid = centroid_;
    auto vertex_ids = vertex_ids_;
    Kokkos::parallel_for(
        "Cells::compute_centroid",
        Kokkos::RangePolicy<execution_space>(0, num_valid_cells_),
        KOKKOS_LAMBDA(const size_t i) {
            auto cell_vertices = vertex_ids(i);
            size_t n_vertices = cell_vertices.size();
            T x = 0.0;
            T y = 0.0;
            T z = 0.0;
            for (size_t v_idx = 0; v_idx < n_vertices; v_idx++) {
                size_t vertex_id = cell_vertices(v_idx);
                x += vertices.positions().x(vertex_id);
                y += vertices.positions().y(vertex_id);
                z += vertices.positions().z(vertex_id);
            }
            centroid.x(i) = x / n_vertices;
            centroid.y(i) = y / n_vertices;
            centroid.z(i) = z / n_vertices;
        });
}

template void Cells<Ibis::real>::compute_centroids(const Vertices<Ibis::real>& vertices,
                                                   const Interfaces<Ibis::real>& faces);
template void Cells<Ibis::dual>::compute_centroids(const Vertices<Ibis::dual>& vertices,
                                                   const Interfaces<Ibis::dual>& faces);

#ifndef DOCTEST_CONFIG_DISABLE
struct CellInfo {
    Vertices<Ibis::real> vertices;
    Interfaces<Ibis::real> interfaces;
    Cells<Ibis::real> cells;
};

CellInfo generate_cells() {
    Vertices<Ibis::real> vertices(16);
    auto vertices_host = vertices.host_mirror();
    std::vector<Vector3<Ibis::real>> vertex_pos{
        Vector3<Ibis::real>(0.0, 0.0, 0.0), Vector3<Ibis::real>(1.0, 0.0, 0.0),
        Vector3<Ibis::real>(2.0, 0.0, 0.0), Vector3<Ibis::real>(3.0, 0.0, 0.0),
        Vector3<Ibis::real>(0.0, 1.0, 0.0), Vector3<Ibis::real>(1.0, 1.0, 0.0),
        Vector3<Ibis::real>(2.0, 1.0, 0.0), Vector3<Ibis::real>(3.0, 1.0, 0.0),
        Vector3<Ibis::real>(0.0, 2.0, 0.0), Vector3<Ibis::real>(1.0, 2.0, 0.0),
        Vector3<Ibis::real>(2.0, 2.0, 0.0), Vector3<Ibis::real>(3.0, 2.0, 0.0),
        Vector3<Ibis::real>(0.0, 3.0, 0.0), Vector3<Ibis::real>(1.0, 3.0, 0.0),
        Vector3<Ibis::real>(2.0, 3.0, 0.0), Vector3<Ibis::real>(3.0, 3.0, 0.0)};

    for (size_t i = 0; i < 16; i++) {
        vertices_host.positions().x(i) = vertex_pos[i].x;
        vertices_host.positions().y(i) = vertex_pos[i].y;
        vertices_host.positions().z(i) = vertex_pos[i].z;
    }
    vertices.deep_copy(vertices_host);

    std::vector<std::vector<size_t>> interface_id_list{
        {0, 1},   {1, 5},  {5, 4},   {4, 0},  {1, 2},   {2, 6},   {6, 5},   {2, 3},
        {3, 7},   {7, 6},  {5, 9},   {9, 8},  {8, 4},   {6, 10},  {10, 9},  {7, 11},
        {11, 10}, {9, 13}, {13, 12}, {12, 8}, {10, 14}, {14, 13}, {11, 15}, {15, 14}};

    std::vector<ElemType> shapes = {
        ElemType::Line, ElemType::Line, ElemType::Line, ElemType::Line, ElemType::Line,
        ElemType::Line, ElemType::Line, ElemType::Line, ElemType::Line, ElemType::Line,
        ElemType::Line, ElemType::Line, ElemType::Line, ElemType::Line, ElemType::Line,
        ElemType::Line, ElemType::Line, ElemType::Line, ElemType::Line, ElemType::Line,
        ElemType::Line, ElemType::Line, ElemType::Line, ElemType::Line,
    };
    Interfaces<Ibis::real> interfaces(interface_id_list, shapes);

    std::vector<std::vector<size_t>> cell_interfaces_list{
        {0, 1, 2, 3},     {4, 5, 6, 1},     {7, 8, 9, 5},
        {2, 10, 11, 12},  {6, 13, 14, 10},  {9, 15, 16, 13},
        {11, 17, 18, 19}, {14, 20, 21, 17}, {16, 22, 23, 20}};

    std::vector<std::vector<size_t>> cell_vertex_ids_raw{
        {0, 1, 5, 4},   {1, 2, 6, 5},   {2, 3, 7, 6},    {4, 5, 9, 8},    {5, 6, 10, 9},
        {6, 7, 11, 10}, {8, 9, 13, 12}, {9, 10, 14, 13}, {10, 11, 15, 14}};

    std::vector<ElemType> cell_shapes{
        ElemType::Quad, ElemType::Quad, ElemType::Quad, ElemType::Quad, ElemType::Quad,
        ElemType::Quad, ElemType::Quad, ElemType::Quad, ElemType::Quad,
    };

    Cells<Ibis::real> cells(cell_vertex_ids_raw, cell_interfaces_list, cell_shapes, 9, 0);
    CellInfo info;
    info.vertices = vertices;
    info.interfaces = interfaces;
    info.cells = cells;
    return info;
}

TEST_CASE("cell volume") {
    CellInfo info = generate_cells();
    Cells<Ibis::real> cells = info.cells;
    Interfaces<Ibis::real> faces = info.interfaces;
    Vertices<Ibis::real> vertices = info.vertices;
    cells.compute_volumes(vertices, faces);
    auto cells_mirror = cells.host_mirror();
    cells_mirror.deep_copy(cells);

    for (size_t i = 0; i < cells.num_valid_cells(); i++) {
        CHECK(Kokkos::fabs(cells_mirror.volume(i) - 1.0) < 1e-14);
    }
}

TEST_CASE("cell_centre") {
    CellInfo info = generate_cells();
    Cells<Ibis::real> cells = info.cells;
    Interfaces<Ibis::real> faces = info.interfaces;
    Vertices<Ibis::real> vertices = info.vertices;

    cells.compute_centroids(vertices, faces);
    auto cells_mirror = cells.host_mirror();
    cells_mirror.deep_copy(cells);

    std::vector<Ibis::real> x_values = {0.5, 1.5, 2.5, 0.5, 1.5, 2.5, 0.5, 1.5, 2.5};
    std::vector<Ibis::real> y_values = {0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5};

    for (size_t i = 0; i < cells.num_valid_cells(); i++) {
        CHECK(Kokkos::fabs(cells_mirror.centroids().x(i) - x_values[i]) < 1e-14);
        CHECK(Kokkos::fabs(cells_mirror.centroids().y(i) - y_values[i]) < 1e-14);
    }
}
#endif  // DOCTEST_CONFIG_DISABLE
