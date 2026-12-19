#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

#define WORLD MPI_COMM_WORLD

static std::vector<double> buffer(std::size_t count)
{
    return std::vector<double>(count ? count : 1);
}

static void multiply(const double *A, const double *b, double *c,
                     int height, int width)
{
    for (int i = 0; i < height; ++i) {
        double sum = 0.0;
        for (int j = 0; j < width; ++j)
            sum += A[i * width + j] * b[j];
        c[i] = sum;
    }
}

static void partition(int n, int parts, int *length, int *start)
{
    int next = 0;
    for (int i = 0; i < parts; ++i) {
        start[i] = next;
        length[i] = n / parts + (i < n % parts);
        next += length[i];
    }
}

static void distribute(const double *A, double *local, int n, int rank,
                       int grid_h, int grid_w, const int *height, const int *top,
                       const int *width, const int *left)
{
    int p = grid_h * grid_w;
    std::vector<int> counts, offsets;
    std::vector<double> packed;
    if (rank == 0) {
        counts.resize(p);
        offsets.resize(p);
        if (grid_w > 1)
            packed.resize(n * n);
        int next = 0;
        for (int r = 0; r < p; ++r) {
            int y = r / grid_w, x = r % grid_w;
            counts[r] = height[y] * width[x];
            offsets[r] = next;
            if (!packed.empty() && width[x] > 0) {
                for (int i = 0; i < height[y]; ++i) {
                    const double *src = A + (top[y] + i) * n + left[x];
                    std::copy_n(src, width[x], packed.data() + next + i * width[x]);
                }
            }
            next += counts[r];
        }
    }
    int size = height[rank / grid_w] * width[rank % grid_w];
    MPI_Scatterv(packed.empty() ? A : packed.data(), counts.data(), offsets.data(), MPI_DOUBLE,
                 local, size, MPI_DOUBLE, 0, WORLD);
}

static void by_rows(const double *A, double *b, double *result, int n, int rank,
                    int p, const int *rows, const int *first)
{
    int zero = 0;
    auto stripe = buffer(rows[rank] * n);
    auto part = buffer(rows[rank]);

    MPI_Bcast(b, n, MPI_DOUBLE, 0, WORLD);
    distribute(A, stripe.data(), n, rank, p, 1, rows, first, &n, &zero);
    multiply(stripe.data(), b, part.data(), rows[rank], n);
    MPI_Allgatherv(part.data(), rows[rank], MPI_DOUBLE,
                   result, rows, first, MPI_DOUBLE, WORLD);
}

static void by_columns(const double *A, const double *b, double *part, int n,
                       int rank, int p, const int *length, const int *start)
{
    int zero = 0, k = length[rank];
    auto stripe = buffer(n * k);
    auto segment = buffer(k);
    auto partial = buffer(n);
    auto inbox = buffer(static_cast<std::size_t>(p) * k);

    distribute(A, stripe.data(), n, rank, 1, p, &n, &zero, length, start);
    MPI_Scatterv(b, length, start, MPI_DOUBLE, segment.data(), k, MPI_DOUBLE, 0, WORLD);
    multiply(stripe.data(), segment.data(), partial.data(), n, k);

    if (n % p == 0) {
        MPI_Alltoall(partial.data(), k, MPI_DOUBLE, inbox.data(), k, MPI_DOUBLE, WORLD);
    } else {
        std::vector<int> sizes(p);
        std::vector<int> positions(p);
        for (int r = 0; r < p; ++r) {
            sizes[r] = k;
            positions[r] = r * k;
        }
        MPI_Alltoallv(partial.data(), length, start, MPI_DOUBLE,
                      inbox.data(), sizes.data(), positions.data(), MPI_DOUBLE, WORLD);
    }
    for (int i = 0; i < k; ++i) {
        part[i] = 0.0;
        for (int r = 0; r < p; ++r)
            part[i] += inbox[r * k + i];
    }
}

static void by_blocks(const double *A, const double *b, double *part, int n,
                      int rank, int h, int w, const int *height, const int *top,
                      const int *width, const int *left, MPI_Comm row, MPI_Comm col)
{
    int y = rank / w, x = rank % w;
    auto block = buffer(height[y] * width[x]);
    auto segment = buffer(width[x]);
    auto partial = buffer(height[y]);

    distribute(A, block.data(), n, rank, h, w, height, top, width, left);
    if (y == 0)
        MPI_Scatterv(b, width, left, MPI_DOUBLE, segment.data(), width[x], MPI_DOUBLE, 0, row);
    MPI_Bcast(segment.data(), width[x], MPI_DOUBLE, 0, col);
    multiply(block.data(), segment.data(), partial.data(), height[y], width[x]);
    MPI_Allreduce(partial.data(), part, height[y], MPI_DOUBLE, MPI_SUM, row);
}

static double begin_timer(void)
{
    MPI_Barrier(WORLD);
    return MPI_Wtime();
}

static double end_timer(double start)
{
    double elapsed = MPI_Wtime() - start, maximum = 0.0;
    MPI_Reduce(&elapsed, &maximum, 1, MPI_DOUBLE, MPI_MAX, 0, WORLD);
    return maximum;
}

static void print_vector(const char *name, const double *v, int n)
{
    std::printf("%s =", name);
    for (int i = 0; i < n; ++i)
        std::printf(" %.0f", v[i]);
    std::printf("\n");
}

static int check(const char *name, double seconds, const double *v,
                 const double *reference, int n)
{
    int ok = 1;
    for (int i = 0; i < n; ++i) {
        double tolerance = 1e-10 * (1.0 + std::fabs(reference[i]));
        if (!(std::fabs(v[i] - reference[i]) <= tolerance)) {
            std::printf("Mismatch at %d: %.17g vs %.17g\n", i, v[i], reference[i]);
            ok = 0;
            break;
        }
    }
    std::printf("%s: %.9f s, check: %s\n", name, seconds, ok ? "OK" : "FAILED");
    if (n <= 8) print_vector(name, v, n);
    return ok;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    std::set_new_handler([] {
        std::fprintf(stderr, "Allocation failed\n");
        MPI_Abort(WORLD, 1);
        std::abort();
    });

    int rank, p;
    MPI_Comm_rank(WORLD, &rank);
    MPI_Comm_size(WORLD, &p);

    char *end = nullptr;
    long input = argc > 1 ? std::strtol(argv[1], &end, 10) : 4;
    if (argc > 2 || (end && *end) || input < 1 || input > 46340) {
        if (rank == 0)
            std::fprintf(stderr, "Usage: matvec_cpp.exe [n from 1 to 46340]\n");
        MPI_Finalize();
        return 1;
    }

    int n = static_cast<int>(input);
    std::vector<double> A, reference;
    auto b = buffer(n);
    auto result = buffer(n);
    auto part = buffer(n);

    if (rank == 0) {
        A.resize(n * n);
        reference.resize(n);
        for (int i = 0; i < n * n; ++i) A[i] = i + 1;
        for (int j = 0; j < n; ++j) b[j] = j + 1;
        double start = MPI_Wtime();
        multiply(A.data(), b.data(), reference.data(), n, n);
        double seconds = MPI_Wtime() - start;
        std::printf("n = %d, processes = %d\nSequential: %.9f s\n", n, p, seconds);
        if (n <= 8) {
            print_vector("b", b.data(), n);
            print_vector("Sequential", reference.data(), n);
        }
    }

    std::vector<int> length(p), start(p);
    partition(n, p, length.data(), start.data());
    int ok = 1;
    double t = begin_timer();
    by_rows(A.data(), b.data(), result.data(), n, rank, p, length.data(), start.data());
    double seconds = end_timer(t);
    if (rank == 0) ok &= check("Rows", seconds, result.data(), reference.data(), n);

    t = begin_timer();
    by_columns(A.data(), b.data(), part.data(), n, rank, p, length.data(), start.data());
    seconds = end_timer(t);
    MPI_Gatherv(part.data(), length[rank], MPI_DOUBLE, result.data(), length.data(), start.data(), MPI_DOUBLE, 0, WORLD);
    if (rank == 0) ok &= check("Columns", seconds, result.data(), reference.data(), n);

    int dims[2] = {0, 0};
    MPI_Dims_create(p, 2, dims);
    int h = dims[0], w = dims[1];
    int y = rank / w, x = rank % w;
    if (rank == 0) std::printf("Grid: %d x %d\n", h, w);
    MPI_Comm row, col;
    MPI_Comm_split(WORLD, y, x, &row);
    MPI_Comm_split(WORLD, x, y, &col);
    std::vector<int> height(h), top(h);
    std::vector<int> width(w), left(w);
    partition(n, h, height.data(), top.data());
    partition(n, w, width.data(), left.data());

    t = begin_timer();
    by_blocks(A.data(), b.data(), part.data(), n, rank, h, w, height.data(), top.data(), width.data(), left.data(), row, col);
    seconds = end_timer(t);
    if (x == 0)
        MPI_Gatherv(part.data(), height[y], MPI_DOUBLE, result.data(), height.data(), top.data(), MPI_DOUBLE, 0, col);
    if (rank == 0) ok &= check("Blocks", seconds, result.data(), reference.data(), n);

    MPI_Comm_free(&row);
    MPI_Comm_free(&col);
    MPI_Bcast(&ok, 1, MPI_INT, 0, WORLD);
    MPI_Finalize();
    return ok ? 0 : 1;
}
