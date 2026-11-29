import os

# macOS: the torch and faiss-cpu wheels each bundle libomp. With both loaded, a FAISS search aborts
# (or crashes once duplicates are allowed) unless OpenMP runs single-threaded. The tests use the
# faiss_cpu store on tiny inputs, so one thread costs nothing. Linux (the H200 node) is unaffected.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
