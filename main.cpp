#include <mpi.h>
#include <iostream>
#include <cstdlib>
#include <chrono>
#include <fstream>
using namespace std;
using namespace std::chrono;

// Function to write matrix to file
void writeMatrixToFile(int** matrix, int rows, int cols, const string& filename) {
    ofstream file(filename);
    if (!file.is_open()) {
        cout << "Error: Cannot create file " << filename << endl;
        return;
    }
    
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            file << matrix[i][j];
            if (j < cols - 1) file << " ";
        }
        file << endl;
    }
    file.close();
    cout << "Matrix written to " << filename << endl;
}

// Function to write long long matrix to file
void writeMatrixToFile(long long** matrix, int rows, int cols, const string& filename) {
    ofstream file(filename);
    if (!file.is_open()) {
        cout << "Error: Cannot create file " << filename << endl;
        return;
    }
    
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            file << matrix[i][j];
            if (j < cols - 1) file << " ";
        }
        file << endl;
    }
    file.close();
    cout << "Matrix written to " << filename << endl;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    // Default matrix dimensions
    int M = 100;  // rows
    int N = 100;  // columns
    
    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "-m" && i + 1 < argc) {
            M = stoi(argv[++i]);
        } else if (arg == "-n" && i + 1 < argc) {
            N = stoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            if (rank == 0) {
                cout << "Usage: mpirun -np <processes> ./main [options]" << endl;
                cout << "Options:" << endl;
                cout << "  -m <rows>    Number of rows (default: 100)" << endl;
                cout << "  -n <cols>    Number of columns (default: 100)" << endl;
                cout << "  -h, --help   Show this help" << endl;
                cout << endl;
                cout << "Examples:" << endl;
                cout << "  mpirun -np 2 ./main" << endl;
                cout << "  mpirun -np 4 ./main -m 200 -n 150" << endl;
                cout << "  mpirun -np 2 ./main -m 50 -n 50" << endl;
            }
            MPI_Finalize();
            return 0;
        }
    }
    
    // Validate dimensions
    if (M <= 0 || N <= 0) {
        if (rank == 0) {
            cout << "Error: Matrix dimensions must be positive!" << endl;
        }
        MPI_Finalize();
        return 1;
    }
    
    if (rank == 0) {
        cout << "Parallel Matrix Multiplication" << endl;
        cout << "Matrix size: " << M << "x" << N << endl;
        cout << "Number of processes: " << size << endl;
        cout << "----------------------------------------" << endl;
    }
    
    // Dynamic matrices A and B
    int** A = new int*[M];
    int** B = new int*[M];
    long long** C = new long long*[M];
    
    for (int i = 0; i < M; i++) {
        A[i] = new int[N];
        B[i] = new int[N];
        C[i] = new long long[N];
    }
    
    // Initialize matrices A and B
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = i + j;      // A[i][j] = i + j
            B[i][j] = i - j;      // B[i][j] = i - j
            C[i][j] = 0;          // Initialize result matrix
        }
    }
    

    // Sequential multiplication (only process of rank 0)
    if (rank == 0) {
        auto start_seq = high_resolution_clock::now();
        
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                C[i][j] = 0;
                for (int k = 0; k < N; k++) {
                    C[i][j] += (long long)A[i][k] * B[k][j];
                }
            }
        }
        
        auto end_seq = high_resolution_clock::now();
        auto duration_seq = duration_cast<microseconds>(end_seq - start_seq);
        
        cout << "Sequential time: " << duration_seq.count() << " microseconds" << endl;
    }
    
    // Parallel multiplication
    auto start_par = high_resolution_clock::now();
    
    // Calculate how many rows each process handles
    int rows_per_process = M / size;
    int remainder = M % size;
    int my_rows = rows_per_process + (rank < remainder ? 1 : 0);
    
    // Convert 2D arrays to 1D for MPI operations
    int* A_1D = new int[M * N];
    int* B_1D = new int[M * N];
    long long* C_1D = new long long[M * N];
    
    if (rank == 0) {
        // Convert A to 1D
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                A_1D[i * N + j] = A[i][j];
            }
        }
        
        // Convert B to 1D
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                B_1D[i * N + j] = B[i][j];
            }
        }
    }
    
    // Broadcast matrix B to all processes
    MPI_Bcast(B_1D, M * N, MPI_INT, 0, MPI_COMM_WORLD);
    
    // Scatter matrix A rows to all processes
    int* sendcounts = new int[size];
    int* displs = new int[size];
    
    for (int i = 0; i < size; i++) {
        sendcounts[i] = (rows_per_process + (i < remainder ? 1 : 0)) * N;
        displs[i] = (i == 0) ? 0 : displs[i-1] + sendcounts[i-1];
    }
    
    int* local_A = new int[my_rows * N];
    long long* local_C = new long long[my_rows * N];
    
    MPI_Scatterv(A_1D, sendcounts, displs, MPI_INT,
                 local_A, my_rows * N, MPI_INT, 0, MPI_COMM_WORLD);
    
    // Each process computes its portion
    for (int i = 0; i < my_rows; i++) {
        for (int j = 0; j < N; j++) {
            local_C[i * N + j] = 0;
            for (int k = 0; k < N; k++) {
                local_C[i * N + j] += (long long)local_A[i * N + k] * B_1D[k * N + j];
            }
        }
    }
    
    // Gather results back to root
    MPI_Gatherv(local_C, my_rows * N, MPI_LONG_LONG,
                C_1D, sendcounts, displs, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    
    auto end_par = high_resolution_clock::now();
    auto duration_par = duration_cast<microseconds>(end_par - start_par);
    
    // Write matrices to files (only rank 0)
    if (rank == 0) {
        cout << "Parallel time: " << duration_par.count() << " microseconds" << endl;
        
        // Convert result back to 2D
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                C[i][j] = C_1D[i * N + j];
            }
        }
        
        // Write matrices to files
        writeMatrixToFile(A, M, N, "matrix_A.txt");
        writeMatrixToFile(B, M, N, "matrix_B.txt");
        writeMatrixToFile(C, M, N, "matrix_C_result.txt");
        
        cout << "SUCCESS: Parallel matrix multiplication completed!" << endl;
        cout << "All matrices have been saved to files." << endl;
    }
    
    // Cleanup
    delete[] sendcounts;
    delete[] displs;
    delete[] local_A;
    delete[] local_C;
    delete[] A_1D;
    delete[] B_1D;
    delete[] C_1D;
    
    // Cleanup 2D arrays
    for (int i = 0; i < M; i++) {
        delete[] A[i];
        delete[] B[i];
        delete[] C[i];
    }
    delete[] A;
    delete[] B;
    delete[] C;
    
    MPI_Finalize();
    return 0;
}