"""Reconstruct the reported vector errors using a separate quantizer and reduction."""
import json
import sys
from pathlib import Path

import numpy as np


def check(path):
    saved = json.loads(Path(__file__).with_name("refined.json").read_text())
    cases = 0
    with np.load(path, allow_pickle=False) as z:
        q, k, v = (z[s].astype(float) for s in ("q","k","v"))
    for result in saved:
        n, bits = result["length"], result["bits"]
        measurements = []
        for layer in range(5):
            for block in range(4):
                keys = k[layer,block,:n]
                values = v[layer,block,:n]
                values = values / np.linalg.norm(values,axis=1).max()
                maxnorm = min(np.linalg.norm(keys-origin,axis=1).max() for origin in (0,keys.mean(0)))
                for query in q[layer,n//1024-1,block*7:block*7+7]:
                    units = np.exp2(np.floor(np.log2(np.where(query==0,1,abs(query)))) - bits)
                    approx = units * np.round(query / units)
                    scores = np.stack([keys @ t for t in (query,approx)]) / np.sqrt(128)
                    weights = np.exp(scores - scores.max(1,keepdims=True))
                    y, z0 = (np.average(values, weights=w, axis=0) for w in weights)
                    variance = np.average(((values-z0)**2).sum(1), weights=weights[1])
                    a = maxnorm*np.linalg.norm(query-approx)/np.sqrt(128)
                    r = np.tanh(a)
                    gate = np.sqrt(variance)*np.sinh(a)
                    choice = z0 if gate <= r else (1-r*r)*z0
                    measurements.append([min(gate,r), np.linalg.norm(choice-y), np.linalg.norm(y-z0),
                                         r, np.linalg.norm(y-(1-r*r)*z0)])
        data = np.array(measurements)
        for name, values in zip(("chosen","chosen_error","unscaled","center","center_error"),data.T,strict=True):
            m = result["metrics"][name]
            np.testing.assert_allclose([np.median(values),max(values)], [m["median"],m["maximum"]],atol=1e-10,rtol=0)
            if (values <= .1).sum() != m["within_01"]:
                raise ArithmeticError(name)
        if ((data[:,1] > data[:,2]).sum() != result["worse_than_unscaled"] or
                (data[:,1] > data[:,4]).sum() != result["worse_than_scaled"]):
            raise ArithmeticError("comparison")
        cases += len(measurements)
    return cases


if __name__ == "__main__":
    print(check(sys.argv[1]))
