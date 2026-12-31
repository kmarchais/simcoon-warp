# Simcoon material examples

Run from the simcoon-warp checkout. Every example checks its result in double precision. Only the first runs here on the CPU. The others use CUDA.

```sh
uv venv --python 3.12
uv pip install . "simcoon==2.7.1" scipy
```

## Elastic shear

The stress follows Hooke’s law at 4,097 independent strain values. The maximum shear stress is **161.538 MPa**.

<video controls muted playsinline preload="none" style="width:100%;max-width:840px" aria-label="Elastic shear" poster="assets/gallery/elastic.jpg" src="assets/gallery/elastic.mp4"></video>

```sh
uv run --no-project python -m examples.elastic_shear --device cpu
```

[Simulation script](https://github.com/kmarchais/simcoon-warp/blob/main/examples/elastic_shear.py) · [Download MP4](assets/gallery/elastic.mp4) · [Video setup](#regenerate-the-videos)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/elastic_shear.py"
    ```

??? example "Recreate this video"

    Run from the fedoo-warp checkout after [exporting the material data](#regenerate-the-videos).

    ```sh
    uv run --isolated --no-project --with numpy --with "pillow>=11" python -m videos.gallery.make elastic --materials ../simcoon-warp/materials.npz
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)

The horizontal axis sweeps material points in order of strain. Omit `--device cpu` for CUDA.

## Cyclic J2 plasticity

The axial strain at the last point goes from zero to +0.4%, back to zero, then to −0.4% and back. The script checks stress, state, work and tangent against Simcoon after every increment.

<video controls muted playsinline preload="none" style="width:100%;max-width:840px" aria-label="Cyclic J2 plasticity" poster="assets/gallery/cyclic.jpg" src="assets/gallery/cyclic.mp4"></video>

```sh
uv run --no-project python -m examples.cyclic_j2
```

[Simulation script](https://github.com/kmarchais/simcoon-warp/blob/main/examples/cyclic_j2.py) · [Download MP4](assets/gallery/cyclic.mp4) · [Video setup](#regenerate-the-videos)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/cyclic_j2.py"
    ```

??? example "Recreate this video"

    Run from the fedoo-warp checkout after [exporting the material data](#regenerate-the-videos).

    ```sh
    uv run --isolated --no-project --with numpy --with "pillow>=11" python -m videos.gallery.make cyclic --materials ../simcoon-warp/materials.npz
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)



## Chaboche tangent

Each point is the largest absolute difference across 36 tangent entries. The reference uses centered differences of Simcoon stresses at fixed history. The symmetric approximation differs from the full derivative when loading turns.

<video controls muted playsinline preload="none" style="width:100%;max-width:840px" aria-label="Chaboche tangent" poster="assets/gallery/tangent.jpg" src="assets/gallery/tangent.mp4"></video>

```sh
uv run --no-project python -m examples.chaboche_tangent
```

[Simulation script](https://github.com/kmarchais/simcoon-warp/blob/main/examples/chaboche_tangent.py) · [Download MP4](assets/gallery/tangent.mp4) · [Video setup](#regenerate-the-videos)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/chaboche_tangent.py"
    ```

??? example "Recreate this video"

    Run from the fedoo-warp checkout after [exporting the material data](#regenerate-the-videos).

    ```sh
    uv run --isolated --no-project --with numpy --with "pillow>=11" python -m videos.gallery.make tangent --materials ../simcoon-warp/materials.npz
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)



## Material calibration

Fit the yield stress to seven synthetic strain states. Starting at 160 MPa, both laws recover **200 MPa**. Each curve ends at convergence. Errors below 10⁻⁸ MPa share the bottom of the scale.

<video controls muted playsinline preload="none" style="width:100%;max-width:840px" aria-label="Material calibration" poster="assets/gallery/calibration.jpg" src="assets/gallery/calibration.mp4"></video>

```sh
uv run --no-project python -m examples.calibration
```

[Simulation script](https://github.com/kmarchais/simcoon-warp/blob/main/examples/calibration.py) · [Download MP4](assets/gallery/calibration.mp4) · [Video setup](#regenerate-the-videos)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/calibration.py"
    ```

??? example "Recreate this video"

    Run from the fedoo-warp checkout after [exporting the material data](#regenerate-the-videos).

    ```sh
    uv run --isolated --no-project --with numpy --with "pillow>=11" python -m videos.gallery.make calibration --materials ../simcoon-warp/materials.npz
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)

The script checks the gradient against finite differences before fitting. The reduced model assumes a fixed deviatoric axis.

## Regenerate the videos

Save the measured values from all four cases, then run the shared [video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py) in a neighboring fedoo-warp checkout. Install FFmpeg with libx264. Material plots need neither Blender nor a Fedoo installation.

```sh
uv run --no-project python -m examples.measurements materials.npz
cd ../fedoo-warp
uv run --isolated --no-project --with numpy --with "pillow>=11" python -m videos.gallery.make calibration --materials ../simcoon-warp/materials.npz
```

Replace `calibration` with `elastic`, `cyclic` or `tangent`. The output is under `videos/gallery/build` in a folder named for the case. Choose a new archive name when repeating the measurements.

??? example "Show the measurement script"

    ```{.python}
    --8<-- "examples/measurements.py"
    ```
