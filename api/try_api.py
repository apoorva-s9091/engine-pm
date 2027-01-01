import json
from urllib.request import Request, urlopen
import pandas as pd

cols = ["engine", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
df = pd.read_csv("CMaps/test_FD001.txt", sep=r"\s+", header=None, names=cols)
cycles = df[df.engine == 1].tail(30)[cols[5:]].to_dict("records")

req = Request("http://127.0.0.1:8000/predict",
              data=json.dumps({"cycles": cycles}).encode(),
              headers={"Content-Type": "application/json"})
print(urlopen(req).read().decode())