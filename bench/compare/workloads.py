from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    key: ROOT / "specs" / f"{name}.json"
    for key, name in zip(
        ("W1", "W2", "W3", "W4", "W5"),
        ("qwen3_30b_a3b", "qwen3_235b_a22b", "olmoe_1b_7b", "mixtral_8x7b", "deepseek_v2_lite"),
        strict=True,
    )
}
