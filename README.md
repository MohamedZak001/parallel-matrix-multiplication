# Parallel Matrix Multiplication with MPI

A simple C++ MPI application that performs parallel matrix multiplication using two configurable matrices A and B with M×N size.

## Algorithm

1. **Initialize**: Create static matrices **A** and **B**.
2. **Sequential**: Compute **C = A × B** sequentially (performed only by rank 0).
3. **Parallel (Row-wise Decomposition)**:  
   - The matrix **A** is divided *row by row* among all MPI processes.  
   - Each process receives a subset of rows from **A**, while the entire matrix **B** is broadcast to all processes.  
   - Every process computes its corresponding portion of the result matrix **C** using its local rows of **A** and the shared **B**.  
   - The partial results are then gathered by the root process (**rank 0**) to reconstruct the full matrix **C**.
4. **Display**: Print all matrices and timing results.


## Compilation

```bash
make clean
make
```

Or manually:
```bash
mpic++ -std=c++11 -Wall -Wextra -O2 -o main main.cpp
```

## Usage

```bash
# Run with default 100x100 matrix
mpirun -np 2 ./main

# Run with custom matrix dimensions
mpirun -np 4 ./main -m 200 -n 150

# Run with square matrix
mpirun -np 2 ./main -m 50 -n 50

# Show help
./main --help

# Or use make shortcuts
make run    # 2 processes, default size
make run4   # 4 processes, default size
```

## Command Line Options

- `-m <rows>`: Number of rows (default: 100)
- `-n <cols>`: Number of columns (default: 100)
- `-h, --help`: Show help message

## Example Output

```
Parallel Matrix Multiplication
Matrix size: 100x100
Number of processes: 2
----------------------------------------
Sequential time: 569 microseconds
Parallel time: 351 microseconds
Matrix written to matrix_A.txt
Matrix written to matrix_B.txt
Matrix written to matrix_C_result.txt
SUCCESS: Parallel matrix multiplication completed!
All matrices have been saved to files.
```

## Output Files

The program generates three files:
- `matrix_A.txt` - Matrix A (M×N)
- `matrix_B.txt` - Matrix B (M×N)  
- `matrix_C_result.txt` - Result matrix C (M×N)

Each file contains space-separated integers, one row per line.

## Matrix Dimensions

Matrix dimensions are configurable at runtime:
- Use `-m <rows>` to set number of rows
- Use `-n <cols>` to set number of columns
- Default is 100×100 if not specified
- Supports any positive integer values