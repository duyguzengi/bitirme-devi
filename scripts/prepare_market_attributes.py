"""Convert Market-1501-Attribute .mat annotations to attributes_test.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import scipy.io as sio

UPPER_COLORS = (
    "black",
    "white",
    "red",
    "purple",
    "yellow",
    "gray",
    "blue",
    "green",
)

LOWER_COLORS = (
    "black",
    "white",
    "pink",
    "purple",
    "yellow",
    "gray",
    "blue",
    "green",
    "brown",
)


def _extract_single_color(struct_obj, prefix: str, colors: tuple[str, ...], idx: int) -> str:
    """Return the active color name, or empty string if none/multiple (multicolor)."""
    active = [c for c in colors if int(getattr(struct_obj, f"{prefix}{c}")[idx]) == 2]
    if len(active) == 1:
        return active[0]
    return ""


def build_attributes_df(mat_path: Path, split: str = "test") -> pd.DataFrame:
    """Load `market_attribute.mat` and return a normalized DataFrame for `split`."""
    mat = sio.loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)
    split_struct = getattr(mat["market_attribute"], split)

    image_indices = split_struct.image_index
    n = len(image_indices)

    rows = []
    for i in range(n):
        person_id = str(image_indices[i]).strip().zfill(4)
        rows.append(
            {
                "person_id": person_id,
                "upper_color": _extract_single_color(split_struct, "up", UPPER_COLORS, i),
                "lower_color": _extract_single_color(split_struct, "down", LOWER_COLORS, i),
                "backpack": int(split_struct.backpack[i]) - 1,
                "bag": int(split_struct.bag[i]) - 1,
                "handbag": int(split_struct.handbag[i]) - 1,
                "gender": int(split_struct.gender[i]) - 1,
                "age": int(split_struct.age[i]),
                # Market-1501-Attribute kodlari: clothes 1=elbise/etek 2=pantolon,
                # down 1=uzun 2=kisa alt giyim, up 1=uzun 2=kisa kol, hair 1=kisa 2=uzun, hat 1=yok 2=var
                "lower_type": (
                    "skirt" if int(split_struct.clothes[i]) == 1
                    else ("shorts" if int(split_struct.down[i]) == 2 else "pants")
                ),
                "sleeve": "short" if int(split_struct.up[i]) == 2 else "long",
                "hair_length": "long" if int(split_struct.hair[i]) == 2 else "short",
                "hat": int(split_struct.hat[i]) - 1,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Market-1501 attribute CSV.")
    parser.add_argument(
        "--mat",
        type=Path,
        default=Path("data/market1501/market_attribute.mat"),
        help="Path to market_attribute.mat",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/market1501/attributes_test.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--split",
        choices=("test", "train"),
        default="test",
        help="Dataset split to export (default: test)",
    )
    args = parser.parse_args()

    df = build_attributes_df(args.mat, split=args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
