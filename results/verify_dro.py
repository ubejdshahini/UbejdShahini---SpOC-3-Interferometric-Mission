import sys, numpy as np, importlib.util
d = np.load(sys.argv[1], allow_pickle=False)
if hasattr(d, "files"):
    print("keys:", d.files)
    x = next(d[k] for k in d.files if np.asarray(d[k]).size == 240)
else:
    x = d
x = np.asarray(x, dtype=float).ravel()
assert x.size == 240, x.size
spec = importlib.util.spec_from_file_location("off", "results/official_dro_40.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print("official score:", repr(m.udp.fitness(x)[0]))