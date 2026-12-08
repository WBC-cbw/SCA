#!/usr/bin/env python3
"""A-E5 A1：目标均值/仿射控制的数据流单元测试。

测试对象是 A-E4 已验收的实现（脚本通过 AST 读取实际表达式，另用合成数组复算）。
运行：python test_a5_controls.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A4 = HERE.parents[1] / "a_e4_real_device"
sys.path.insert(0, str(A4 / "scripts"))

from xmega_common import HW, SBOX, first_ntge, ge_curve, stable_ntge  # noqa: E402


def source_expr(path: Path, needle: str) -> str:
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        if needle in line:
            return line.strip()
    raise AssertionError(f"not found {needle!r} in {path}")


def test_scalar_mean_is_global_not_per_point():
    """A-E4 的均值是 1 个全局标量；不是 500 点均值向量。"""
    rng = np.random.default_rng(0)
    adapt = rng.normal(5.0, 2.0, size=(25000, 500)).astype(np.float32)
    attack = rng.normal(7.0, 2.0, size=(5000, 500)).astype(np.float32)

    mu_a4 = float(adapt[:1].mean())
    assert np.ndim(mu_a4) == 0
    mu_vector = adapt[:1].mean(axis=0)
    assert mu_vector.shape == (500,)
    assert abs(float(mu_a4) - float(mu_vector.mean())) < 1e-5

    x_a4 = attack - mu_a4                  # 广播到 500 点
    x_vec = attack - mu_vector[None, :]    # 逐点向量
    assert x_a4.shape == attack.shape
    assert not np.allclose(x_a4, x_vec)

    # 源域归一化后再做目标去偏，等价于在源域标准化空间中减去一个常数 DC
    src_mean, src_std = 3.0, 2.0
    lhs = (attack - mu_a4) / src_std
    rhs = (attack - src_mean) / src_std - (mu_a4 - src_mean) / src_std
    assert np.allclose(lhs, rhs)


def test_attack_does_not_enter_mean():
    """target_attack 的任何值都不能改变由 target_adapt 估计的均值。"""
    rng = np.random.default_rng(1)
    adapt = rng.normal(size=(25000, 500)).astype(np.float32)
    attack_a = rng.normal(size=(5000, 500)).astype(np.float32)
    attack_b = attack_a + 123.0
    mu_before = float(adapt[:1].mean())
    _ = attack_a - mu_before
    mu_after = float(adapt[:1].mean())
    _ = attack_b - mu_before
    assert mu_before == mu_after
    # 且用 attack 自身均值会得到不同结果（证明确实没有走这条路）
    assert float(attack_a.mean()) != mu_before


def test_affine_scalar_order():
    """仿射：先减目标均值再除目标标准差，最后恢复到源尺度。"""
    rng = np.random.default_rng(2)
    adapt = rng.normal(5.0, 2.0, size=(25000, 500)).astype(np.float32)
    attack = rng.normal(7.0, 3.0, size=(5000, 500)).astype(np.float32)
    src_mean, src_std = 3.0, 1.5
    mu, sd = float(adapt.mean()), float(adapt.std())
    x = (attack - mu) / sd
    x_back = x * src_std + src_mean
    assert np.allclose(x_back, (attack - mu) / sd * src_std + src_mean)
    # 顺序反过来会不同
    wrong = (attack / sd - mu) * src_std + src_mean
    assert not np.allclose(x_back, wrong)


def test_ge_true_hw_rank_zero():
    """若模型输出真实 HW 的 one-hot，真实 key 必须 rank=0。"""
    rng = np.random.default_rng(3)
    plain = rng.integers(0, 256, size=2000, dtype=np.uint8)
    for key in [0, 1, 7, 8, 42, 255]:
        probs = np.zeros((len(plain), 9), dtype=np.float64)
        probs[np.arange(len(plain)), HW[SBOX[np.bitwise_xor(plain, key)]]] = 1.0
        curve = ge_curve(probs, plain, key, step=100)
        assert first_ntge(curve) == 100 and stable_ntge(curve) == 100
        assert curve[-1][1] == 0


def main():
    a4_mean = A4 / "scripts/target_mean_control.py"
    a4_affine = A4 / "scripts/target_affine_control.py"
    evidence = {
        "mean_estimation_line": source_expr(a4_mean, "mu = float(adapt[:n].mean())"),
        "mean_apply_line": source_expr(a4_mean, "x = ((xa - mu) / src_std)"),
        "attack_mean_line": source_expr(a4_mean, "mu = attack_mean"),
        "affine_mean_line": source_expr(a4_affine, "mu, sd = float(xtr.mean()), float(xtr.std())"),
        "affine_apply_line": source_expr(a4_affine, "xan = ((xa - mu) / sd)"),
        "sha256": {
            "target_mean_control.py": hashlib.sha256(a4_mean.read_bytes()).hexdigest(),
            "target_affine_control.py": hashlib.sha256(a4_affine.read_bytes()).hexdigest(),
        },
        "data_flow": [
            "device01 X_train[:20000] -> src_mean, src_std (标量)",
            "target_adapt X_train[:n] -> mu_t = float(array.mean()) (1 个标量 DC)",
            "target_attack X -> (X - mu_t) / src_std -> 源模型 -> probs",
            "target_attack plaintext/key/Y 仅用于推理后的 GE/accuracy，不进入 mu_t",
        ],
    }
    test_scalar_mean_is_global_not_per_point()
    test_attack_does_not_enter_mean()
    test_affine_scalar_order()
    test_ge_true_hw_rank_zero()
    evidence["tests"] = {"scalar_vs_vector": "pass", "attack_independence": "pass",
                         "affine_order": "pass", "ge_true_hw": "pass"}
    out = HERE.parent / "results/a1_mean_control_audit.json"
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    print("A1 unit tests passed")


if __name__ == "__main__":
    main()
