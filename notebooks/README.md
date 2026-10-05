# Colab notebooks

GPU notebooks will be added with their corresponding CLI scripts. Each notebook
will clone the repository, install pinned dependencies, mount Drive, benchmark
the T4, invoke a script with resumable arguments, and copy small artifacts back
to Drive and `results/`.

The label audit and subset-builder come first. No notebook may download the full
WikiArt dataset to the local laptop.

