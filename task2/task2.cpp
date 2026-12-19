#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using Matrix = std::vector<double>;

// упаковка блоков матрицы в плотный буфер.
void pack_blocks(const Matrix& full, Matrix& packed, int n, int q) {
    int m = n / q;
    for (int r = 0; r < q * q; ++r) {
        int row = r / q, col = r % q;
        for (int i = 0; i < m; ++i) {
            const double* line = full.data() + (row * m + i) * n + col * m;
            double* chunk = packed.data() + r * m * m + i * m;
            std::copy_n(line, m, chunk);
        }
    }
}

// распаковка блоков обратно в матрицу С
void unpack_blocks(Matrix& full, const Matrix& packed, int n, int q) {
    int m = n / q;
    for (int r = 0; r < q * q; ++r) {
        int row = r / q, col = r % q;
        for (int i = 0; i < m; ++i) {
            double* line = full.data() + (row * m + i) * n + col * m;
            const double* chunk = packed.data() + r * m * m + i * m;
            std::copy_n(chunk, m, line);
        }
    }
}

void shift(Matrix& block, int axis, int delta, MPI_Comm grid) {
    if (delta == 0) {
        return;
    }
    int source, dest;
    MPI_Cart_shift(grid, axis, delta, &source, &dest);
    MPI_Sendrecv_replace(block.data(), static_cast<int>(block.size()), MPI_DOUBLE,
                         dest, axis, source, axis, grid, MPI_STATUS_IGNORE);
}

void multiply_blocks_accum(const Matrix& A, const Matrix& B, Matrix& C, int n) {
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            double a = A[i*n + k];
            for (int j = 0; j < n; ++j)
                C[i*n + j] += a * B[k*n + j];
        }
}

void write_matrix(const char* filename, const char* name, const Matrix& M, int n)
{
    std::FILE* out = std::fopen(filename, "w");
    if (!out) {
        std::fprintf(stderr, "Не удалось открыть файл %s\n", filename);
        return;
    }

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
            std::fprintf(out, "%9.3f", M[i * n + j]);
        std::fprintf(out, "\n");
    }

    std::fclose(out);
}

int main(int argc, char** argv) {

    MPI_Init(&argc, &argv);

    int rank, p;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int q = static_cast<int>(std::sqrt(p));
    long input = argc > 1 ? std::atol(argv[1]) : 4;
    if (argc > 2 || input < 1 || q * q != p || input % q != 0) {
        if (rank == 0) {
            std::fprintf(stderr, "Введите такие параметры: p=q*q, n>=1, n делится на q\n");
        }
        MPI_Finalize();
        return 1;
    }
    int n = static_cast<int>(input), m = n / q, count = m * m;

    int dims[2] = {q,q}, periods[2] = {1,1}, coords[2];
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    MPI_Cart_coords(grid, rank, 2, coords);

    Matrix A, B, result, packed;
    Matrix a(count), b(count), c(count, 0.0);
    if (rank == 0) {
        A.resize(n*n);
        B.resize(n*n);
        result.resize(n*n);
        packed.resize(n*n);

        std::mt19937 rng(42);
        std::uniform_real_distribution<double> dist(0.0, 100.0);
        for (int i = 0; i < n*n; ++i) {
            A[i] = dist(rng);
            B[i] = dist(rng);
        }
    }

    MPI_Barrier(grid);
    double start = MPI_Wtime();
    if (rank == 0) {
        pack_blocks(A, packed, n, q);
    }

    MPI_Scatter(packed.data(), count, MPI_DOUBLE, a.data(), count, MPI_DOUBLE, 0, grid);

    if (rank == 0) {
        pack_blocks(B, packed, n, q);
    }

    MPI_Scatter(packed.data(), count, MPI_DOUBLE, b.data(), count, MPI_DOUBLE, 0, grid);

    shift(a, 1, -coords[0], grid);
    shift(b, 0, -coords[1], grid);

    for (int i = 0; i < q; ++i) {
        multiply_blocks_accum(a, b, c, m);
        if (i+1 < q) {
            shift(a, 1, -1, grid);
            shift(b, 0, -1, grid);
        }
    }

    MPI_Gather(c.data(), count, MPI_DOUBLE, packed.data(), count, MPI_DOUBLE, 0, grid);

    if (rank == 0) {
    unpack_blocks(result, packed, n, q);
    }

    double elapsed = MPI_Wtime() - start;
    double parallel = 0;

    MPI_Reduce(&elapsed, &parallel, 1, MPI_DOUBLE, MPI_MAX, 0, grid);

    if (rank == 0) {
        write_matrix("A.txt", "A", A, n);
        write_matrix("B.txt", "B", B, n);
        write_matrix("C.txt", "C", result, n);

        std::printf("n=%d p=%d grid=%dx%d block=%dx%d\n", n, p, q, q, m, m);
        std::printf("Cannon: %.9f s\n", parallel);
    }

    MPI_Comm_free(&grid);
    MPI_Finalize();
    return 0;
}
