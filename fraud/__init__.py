import os

# The models are small, and on a busy machine many threads mostly wait for each other. The first replay of the demo
# once took 72 seconds with ten threads and 19 with one, with identical answers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
