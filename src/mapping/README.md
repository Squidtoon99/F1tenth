# mapping/

Track mapping module group (shared by both racing stacks). Wraps a SLAM backend
(`slam_toolbox`, installed via rosdep) and adds exploration + post-processing to
produce an occupancy grid and a centerline CSV.

- `f1tenth_mapping/` — exploration/mapping nodes (`mapping_sim.launch.py`,
  `mapping_real.launch.py`, `reactive_mapping_car.launch.py`).
- `postprocess/` — offline SLAM map → centerline/raceline (not a colcon package).

## Map a track

Bring up the gym or the car drivers first, then (inside the dev container / on
the car):

```bash
ros2 launch f1tenth_mapping mapping_sim.launch.py     # gym; use_sim_time true
ros2 launch f1tenth_mapping mapping_real.launch.py    # car
```

On loop closure the explorer runs `map_saver_cli` to `map_save_path` (default
`/tmp/f1tenth_map` → `/tmp/f1tenth_map.yaml` + `.pgm`). Then:

```bash
cd src/mapping/postprocess
python slam_map_to_race.py --map-yaml /tmp/f1tenth_map.yaml \
  --out-dir /tmp/mapped --track-name my_track --write-raceline
```

Copy the occupancy grid plus `*_centerline.csv` / `*_raceline.csv` into
`deploy/cars/<car>/maps/` as `map.yaml` / `map.pgm`, `centerline.csv`,
`raceline.csv`. Large rendered grids are gitignored.

Reactive recon lap (slam already running; stop `gap_driver` first so `/drive`
has one publisher). Start dry, then drive:

```bash
ros2 launch f1tenth_mapping reactive_mapping_car.launch.py dry_run:=true
```

Pass `map_save_path:=/tmp/f1tenth_map` rather than relying on the launch default.
See [`postprocess/README.md`](postprocess/README.md).
