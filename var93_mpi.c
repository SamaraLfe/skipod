#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <mpi.h>
#define  Max(a,b) ((a)>(b)?(a):(b))

#define  N   3000
double   maxeps = 0.1e-7;
int itmax = 100;

double eps, sum;
double A [N][N];
int rank, size;
int block, startrow, lastrow;
double start_time, end_time;

void relax();
void init();
void verify();


int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Barrier(MPI_COMM_WORLD);

    block = (N - 2) / size;
    startrow = block * rank + 1;
    if (rank == size - 1) {
        lastrow = N - 2;
    } else {
        lastrow = startrow + block - 1;
    }

    int it;
    init();
    if(rank == 0) start_time = MPI_Wtime();

    for(it=1; it<=itmax; it++)
    {
        eps = 0.;
        relax();
        if(rank == 0){
        if (it == 1) printf( "it=%4i   eps=%f\n", it,eps);
        if (it == 50) printf( "it=%4i   eps=%f\n", it,eps);
        if (it == 100) printf( "it=%4i   eps=%f\n", it,eps);
        }
        if (eps < maxeps) break;
    }

    verify();
    if(rank == 0){
        end_time = MPI_Wtime();
        printf("Total time: %f seconds\n", end_time - start_time);
    }
    MPI_Finalize();
    return 0;
}


void init()
{
    int i,j;
    for(i=0; i<=N-1; i++)
    for(j=0; j<=N-1; j++)
    {
        if(i==0 || i==N-1 || j==0 || j==N-1) A[i][j]= 0.;
        else A[i][j]= ( 1. + i + j ) ;
    }
}

void relax()
{
    int i, j;
    for(i=2; i<=N-3; i++)
        for(j=startrow; j<=lastrow; j++)
        {
            A[i][j] = (A[i-1][j]+A[i+1][j]+A[i-2][j]+A[i+2][j])/4.;
        }

    for (int k = 0; k < size; k++) {
        for (i = block * k + 1; i <= block * (k + 1); i++) {
            MPI_Gather(&A[i][startrow], block, MPI_DOUBLE, &A[i][1], block, MPI_DOUBLE, k, MPI_COMM_WORLD);
        }
    }

    double local_eps = eps;

    for(i=startrow; i<=lastrow; i++)
        for(j=2; j<=N-3; j++)
        {
            double e=A[i][j];
            A[i][j] = (A[i][j - 1] + A[i][j + 1] + A[i][j - 2] + A[i][j + 2]) / 4.;
            local_eps=Max(local_eps, fabs(e-A[i][j]));
        }

    MPI_Allreduce(&local_eps, &eps, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    for (int k = 0; k < size; k++) {
        for (i = block * k + 1; i <= block * (k + 1); i++) {
            MPI_Scatter(&A[i][1], block, MPI_DOUBLE, &A[i][startrow], block, MPI_DOUBLE, k, MPI_COMM_WORLD);
        }
    }
}

void verify()
{
    int i, j;
    double s=0.;
    for(i=0; i<=N-1; i++)
        for(j=startrow; j<=lastrow; j++)
        {
            s=s+A[i][j]*(i+1)*(j+1)/(N*N);
        }

    MPI_Allreduce(&s, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("\tS = %f\n", sum);
    }

}