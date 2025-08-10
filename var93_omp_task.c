#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <omp.h>
#define  Max(a,b) ((a)>(b)?(a):(b))
#define  N   2000
double   maxeps = 0.1e-7;
int itmax = 100;

double eps;
double A [N][N];

void relax();
void init();
void verify(); 


int main(int an, char **as)
{
	int it;
	init();
	double start_time = omp_get_wtime();

	for(it=1; it<=itmax; it++)
	{
		eps = 0.;
		relax();
		if (it == 1) printf( "it=%4i   eps=%f\n", it,eps);
		if (it == 50) printf( "it=%4i   eps=%f\n", it,eps);
		if (it == 100) printf( "it=%4i   eps=%f\n", it,eps);
		if (eps < maxeps) break;
	}

	double end_time = omp_get_wtime();
	verify();
	printf("Total time: %f seconds\n", end_time - start_time);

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

void relax() {
	int i,j,k;
	#pragma omp parallel shared(A, eps) private(i, j, k) default(none)
	{
		#pragma omp single
		{
			int num_of_tasks = omp_get_num_threads();
			int task_size = (N - 2) / num_of_tasks;
			if ((N - 2) % task_size != 0) {
				num_of_tasks += 1;
			}
			for (i = 2; i <= N - 3; i++) {
				for (k = 0; k < num_of_tasks; k++) {
				#pragma omp task
					{
						for (j = k * task_size + 1; (j <= (k + 1) * task_size) && (j <= N - 2); j++) {
							A[i][j] = (A[i - 1][j] + A[i + 1][j] + A[i - 2][j] + A[i + 2][j]) / 4.;
						}
					}
				}
				#pragma omp taskwait
			}

			for (k = 0; k < num_of_tasks; k++) {
				#pragma omp task
				{
					for (i = k * task_size + 1; (i <= (k + 1) * task_size) && (i <= N - 2); i++) {
						for (j = 2; j <= N - 3; j++) {
							double e = A[i][j];
							A[i][j] = (A[i][j - 1] + A[i][j + 1] + A[i][j - 2] + A[i][j + 2]) / 4.;
							e = fabs(e-A[i][j]);
				            if (e > eps){
				            	#pragma omp critical
				            	eps = e;
				            }
						}
					}
				}
			}
		}
	}
}

void verify()
{ 
	int i,j;
	double s;

	s=0.;
	for(i=0; i<=N-1; i++)
	for(j=0; j<=N-1; j++)
	{
		s=s+A[i][j]*(i+1)*(j+1)/(N*N);
	}
	printf("  S = %f\n",s);
}





