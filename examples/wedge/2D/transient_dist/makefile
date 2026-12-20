NP = 2

.PHONY: grid
grid:
	python grid.py
	ibis partition -f grid.su2 -n ${NP} -o partitioned_grid

.PHONY: job
job: grid
	ibis prep

.PHONY: prep
prep: job

.PHONY: run
run:
	mpirun -np ${NP} ibis run-dist

.PHONY: post
post:
	ibis post plot

.PHONY: clean
clean:
	ibis clean
	rm -f grid.su2
	rm -rf partitioned_grid
