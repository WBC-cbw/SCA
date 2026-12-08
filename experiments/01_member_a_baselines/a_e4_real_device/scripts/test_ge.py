#!/usr/bin/env python3
"""GE 映射单元测试：模型给出真实 HW 的 one-hot 时，真实 key 必须 rank=0。"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xmega_common import HW, SBOX, ge_curve, stable_ntge, first_ntge


def main():
    rng = np.random.default_rng(0)
    n = 1000
    plain = rng.integers(0, 256, size=n, dtype=np.uint8)
    for key in [0, 1, 7, 8, 42, 255]:
        probs = np.zeros((n, 9), dtype=np.float64)
        probs[np.arange(n), HW[SBOX[np.bitwise_xor(plain, key)]]] = 1.0
        curve = ge_curve(probs, plain, key, step=100)
        assert curve and curve[-1][1] == 0, (key, curve[-1] if curve else None)
        assert first_ntge(curve) == 100 and stable_ntge(curve) == 100
    # 错误 key 的 one-hot 不应以真实 key 为 rank 0 恒成立；只要求接口不报错且 rank 合法
    probs = np.zeros((n, 9), dtype=np.float64)
    probs[np.arange(n), HW[SBOX[np.bitwise_xor(plain, 7)]]] = 1.0
    curve = ge_curve(probs, plain, 1, step=100)
    assert curve and 0 <= curve[-1][1] <= 255
    print("GE mapping tests passed:", curve[-1])


if __name__ == "__main__":
    main()
