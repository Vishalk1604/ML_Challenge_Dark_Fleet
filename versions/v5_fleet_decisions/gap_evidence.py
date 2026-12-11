"""Compare long AIS gaps with the speed, heading and variability observed on each side."""
import numpy as np
import pandas as pd
from challenger import ARCHIVE, RESULT


def extract(split):
    cols = ["ship_id", "ts", "lat", "lon", "sog", "cog"]
    p = pd.read_parquet(ARCHIVE / "cache" / f"positions_{split}.parquet", columns=cols)
    batches = []
    for ids, d in p.groupby("ship_id", observed=True, sort=False):
        t = d.ts.to_numpy()
        dt = np.diff(t) / 3600
        lat, lon, speed, course = (d[c].to_numpy(dtype=float) for c in cols[2:])
        theta = np.deg2rad(course)
        velocity = np.column_stack((speed * np.cos(theta), speed * np.sin(theta)))
        delta = 60 * np.column_stack((np.diff(lat), np.diff(lon) * np.cos(np.deg2rad((lat[1:] + lat[:-1]) / 2))))
        # Robust scale from short ordinary steps on this ship.
        residual = np.linalg.norm(delta - (velocity[:-1] + velocity[1:]) * (.5 * dt[:, None]), axis=1)
        normal = dt < np.median(dt) * 2
        scale = np.median(residual[normal]) if normal.any() else 0
        j = int(dt.argmax())
        v0 = np.median(velocity[max(0, j-4):j+1], axis=0)
        v1 = np.median(velocity[j+1:j+6], axis=0)
        expected = (v0 + v1) / 2 * dt[j]
        err = np.linalg.norm(delta[j] - expected)
        distance = np.linalg.norm(delta[j])
        local = np.mean(speed[max(j-4, 0):j+6])
        ratio = distance / max(.1, dt[j] * local)
        cross = abs(delta[j,0]*expected[1] - delta[j,1]*expected[0]) / max(.1, np.linalg.norm(expected))
        track_speed = np.median(speed)
        long = dt > 2
        unusual = residual / np.maximum(1., dt * max(1, track_speed))
        batches.append((ids, err, err / max(1, dt[j]), err / max(.25, scale), ratio, cross,
                        np.linalg.norm(v0-v1), local / max(.2, track_speed), unusual[long].max(initial=0),
                        max(0., distance - dt[j]*max(speed[j],speed[j+1])), float(long.sum())))
    return pd.DataFrame(batches, columns=["ship_id","gap_window_nm","gap_window_kn","gap_window_noise","gap_speed_ratio",
                             "gap_cross_nm","gap_velocity_change","gap_edge_speed","max_long_residual",
                             "gap_excess_nm","gaps_over_two_hours"]).set_index("ship_id")


if __name__ == "__main__":
    frames = []
    for split in ["train", "test", "unlabelled"]:
        frames.append(extract(split))
        print(split, len(frames[-1]), flush=True)
    pd.concat(frames).to_parquet(RESULT / "gap_evidence.parquet")
