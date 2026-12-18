#include <iostream>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <cmath>
#include <mpi.h>
#include <cstring>

const double G = 6.67430e-11;
const double EPSILON = 1e-18;

struct Particle {
    double m;
    double x, y, z;
    double vx, vy, vz;
};

struct Force {
    double fx, fy, fz;
};

Particle *particles;
Force *local_forces;
Force *global_forces;

int num_particles = 0;
int my_rank = 0;
int comm_size = 1;
double t_end = 0.0;
double time_step = 0.0;
int num_steps = 0;
std::ofstream out_file;

void Get_input(const char *input_file);
void Allocate_memory();
void Free_memory();
void Calculate_forces();
void Reduce_forces();
void Update_particles();
void Write_output(int step);

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    if (argc < 4) {
        if (my_rank == 0) {
            std::cout << "Формат входящих данных: <tend> <time_step> <input_file> [output_file]\n";
        }
        MPI_Finalize();
        return 1;
    }

    t_end = std::atof(argv[1]);
    time_step = std::atof(argv[2]);
    const char *input_file = argv[3];
    const char *output_file = (argc >= 5) ? argv[4] : nullptr;
    num_steps = (int)(t_end / time_step);

    if (my_rank == 0) {
        Get_input(input_file);
        if (output_file != nullptr && std::strcmp(output_file, "none") != 0) {
            out_file.open(output_file);
            if (!out_file.is_open()) {
                std::cerr << "Ошибка открытия выходного файла: " << output_file << "\n";
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            out_file << std::fixed << std::setprecision(6);
        }
    }

    MPI_Bcast(&num_particles, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (my_rank != 0) {
        Allocate_memory();
    }
    MPI_Bcast(particles, num_particles * (int)(sizeof(Particle)),
              MPI_BYTE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    for (int step = 0; step <= num_steps; step++) {
        Calculate_forces();
        Reduce_forces();

        if (my_rank == 0 && out_file.is_open()) {
            Write_output(step);
        }

        Update_particles();
    }

    double t_stop = MPI_Wtime();
    double local_elapsed = t_stop - t_start;
    double global_elapsed = 0.0;
    MPI_Reduce(&local_elapsed, &global_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (my_rank == 0) {
        std::cout << "Результаты вычислений\n";
        std::cout << "Количество точек: " << num_particles << "\n";
        std::cout << "Количество процессов MPI: " << comm_size << "\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "Конечное значение времени: " << t_end
                  << std::setprecision(4)
                  << " с шагом " << time_step << "\n";
        std::cout << std::setprecision(6)
                  << "Затраченное время выполнения: " << global_elapsed << " секунд\n";

        if (out_file.is_open()) {
            out_file.close();
        }
    }

    Free_memory();
    MPI_Finalize();
    return 0;
}

void Get_input(const char *input_file)
{
    std::ifstream in_file(input_file);
    if (!in_file.is_open()) {
        std::cerr << "Ошибка открытия входного файла: " << input_file << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (!(in_file >> num_particles) || num_particles <= 0) {
        std::cerr << "Ошибка чтения числа точек\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    Allocate_memory();

    for (int i = 0; i < num_particles; i++) {
        if (!(in_file >> particles[i].m
                      >> particles[i].x >> particles[i].y >> particles[i].z
                      >> particles[i].vx >> particles[i].vy >> particles[i].vz)) {
            std::cerr << "Ошибка чтения данных для частицы " << i << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
}

void Allocate_memory()
{
    particles = new Particle[num_particles];
    local_forces = new Force[num_particles];
    global_forces = new Force[num_particles];
}

void Free_memory()
{
    delete[] particles;
    delete[] local_forces;
    delete[] global_forces;
}

void Calculate_forces()
{
    for (int i = 0; i < num_particles; i++) {
        local_forces[i] = {0.0, 0.0, 0.0};
    }

    for (int i = my_rank; i < num_particles - 1; i += comm_size) {
        for (int j = i + 1; j < num_particles; j++) {
            double rx = particles[j].x - particles[i].x;
            double ry = particles[j].y - particles[i].y;
            double rz = particles[j].z - particles[i].z;
            double dist_sq = rx * rx + ry * ry + rz * rz + EPSILON;

            double dist = std::sqrt(dist_sq);
            double coef = G * particles[i].m * particles[j].m / (dist_sq * dist);

            double fx = coef * rx;
            double fy = coef * ry;
            double fz = coef * rz;

            local_forces[i].fx += fx;
            local_forces[i].fy += fy;
            local_forces[i].fz += fz;

            local_forces[j].fx -= fx;
            local_forces[j].fy -= fy;
            local_forces[j].fz -= fz;
        }
    }
}

void Reduce_forces()
{
    MPI_Allreduce(local_forces, global_forces, 3 * num_particles,
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

void Update_particles()
{
    for (int i = 0; i < num_particles; i++) {
        particles[i].x += particles[i].vx * time_step;
        particles[i].y += particles[i].vy * time_step;
        particles[i].z += particles[i].vz * time_step;

        particles[i].vx += (global_forces[i].fx / particles[i].m) * time_step;
        particles[i].vy += (global_forces[i].fy / particles[i].m) * time_step;
        particles[i].vz += (global_forces[i].fz / particles[i].m) * time_step;
    }
}

void Write_output(int step)
{
    out_file << step * time_step;
    for (int i = 0; i < num_particles; i++) {
        out_file << ',' << particles[i].x
                 << ',' << particles[i].y
                 << ',' << particles[i].z;
    }
    out_file << '\n';
}