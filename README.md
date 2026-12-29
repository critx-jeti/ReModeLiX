<h1 align="center">
  <img src="assets/ReModeLiX.svg" width="192" height="192" alt=""><br>
  <img src="assets/ReModeLiX-wordmark.svg" width="440" alt="ReModeLiX">
</h1>

ReModeLiX generates clean images on recent Apple MacBooks using Qwen-Image-2.1. Images with encoded noise or patterns are regenerated with very close resemblance, yielding photos that are truly yours this time around. An automated parameter sweep can try several configurations in a single manual run, freeing you from the burden of trying to figure out the ideal configuration for your image - or the need to task potentially biased agents to do so.

The Rust executable uses [mlx-rs](https://github.com/oxiglade/mlx-rs), Metal and Accelerate. Once the model files are local, inference needs neither Python nor network access.

## First run on Apple silicon

Install and open [Xcode](https://developer.apple.com/xcode/) once. From the repository directory, run:

```sh
./setup
bin=target/release/ReModeLiX
"$bin" sweep photo.jpg --preset quick
```

`./setup` checks the build tools, builds the release binary and asks before downloading the model. If tools are missing, `./setup --install-tools` installs missing Rust and CMake packages through [Homebrew](https://brew.sh/) and requests the Metal compiler from Xcode. It does not install Xcode or Homebrew.

**Model terms:** The [Q4 checkpoint](https://huggingface.co/mlx-community/Qwen-Image-2.1-mflux-q4/tree/746a58556820933a2df5c75887a2570f1ad200c0) takes 9.60 GB (8.94 GiB). Its [Qwen Research License](https://huggingface.co/mlx-community/Qwen-Image-2.1-mflux-q4/blob/746a58556820933a2df5c75887a2570f1ad200c0/LICENSE) permits noncommercial research and evaluation only unless you have a separate commercial license. The repository does not ship weights.

### Setup and recovery

If you already have the binary, run `ReModeLiX setup` directly. Only `setup` can download model files. `filter`, `compare` and `sweep --plan` need no weights.

```sh
"$bin" setup --plan             # Check local files and show the remaining download
"$bin" setup --lightning        # Include the optional 64 MiB adapter
"$bin" setup --check --lightning  # Verify both offline; nonzero exit if incomplete
```

Setup uses `~/.cache/huggingface/Qwen-Image-2.1-mflux-q4`. To use another location, pass the same `--model DIR` to setup, restore and sweep. A compatible local MFLUX checkpoint can be used directly without setup. `setup --check` verifies only the pinned Q4 release.

Repeat the setup command after an interruption. Setup resumes partial transfers where the server supports them and checks each file's size and SHA-256 before publishing it. It never replaces a conflicting file. Move the reported file aside or select an empty directory. `--plan` and `--check` neither write files nor access the network. For unattended downloads, review the plan first, then pass `--yes`. `HF_HUB_OFFLINE=1` blocks model downloads.

### Manual build

Use Rust 1.98 or newer, CMake and Xcode with the Metal compiler. If `xcrun -sdk macosx metal --version` reports a missing compiler, run `xcodebuild -downloadComponent MetalToolchain`.

```sh
cargo build --release --locked
bin=target/release/ReModeLiX
"$bin" setup
```

The first build fetches native MLX sources and compiles Metal kernels. Leave `mlx.metallib` where `mlx-sys` installs it, normally under `~/.mlx/lib`.

## Restore a photo

Start with a short sampling pass to keep the result close to the input:

```sh
"$bin" restore photo.jpg --resolution 768 --steps 32 --denoise 0.84375 --keep-intermediate
```

**A higher `--denoise` value changes less of the image.** The option follows MFLUX image strength. Zero starts from noise. Positive values skip `max(1, floor(steps × strength))` initial steps. At 32 steps, the default `0.15625` runs 27 steps, the example runs five, and `1` only encodes and decodes the image.

The example saves the square model output as `out/photo_restore_clean.png` and the restored image at the original oriented dimensions as `out/photo_restore.png`. Use `--no-restore` for the square image alone. To try another filter or compare the result without loading the model:

```sh
"$bin" filter photo.jpg out/photo_restore_clean.png --restore-mode edge --unsharp 0.2 -o out/edge.png
"$bin" compare photo.jpg out/edge.png --visual out/comparison.png
```

In a terminal, `restore` shows the current stage and estimates the remaining sampling time. The estimate excludes decoding and saving. `bench` also estimates the remaining sweep time. Use `--no-progress` for the final summary alone or `--json` for one JSON object on stdout without progress.

### Lightning

Use the non-Turbo base model and the [LightX2V four-step adapter](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning/tree/6b0a1176327c01522a44276c5da67331a025b6fc). Install it once, then run from any directory:

```sh
"$bin" setup --lightning
"$bin" restore photo.jpg --scheduler lightning --lightning-weight 0.8 --denoise 0.25 -o out/lightning.png
```

`--lightning-lora FILE` selects an explicit adapter. Otherwise, ReModeLiX looks for `pytorch_lora_weights.safetensors` in the model directory first, then in the working directory.

This runs three of the four Lightning steps at guidance 1. `--lightning-weight` scales the adapter, independently of image strength. For a fixed nonzero adapter weight, `--merge-lightning` materializes dense BF16 attention weights. The separate `turbo` scheduler requires a Turbo checkpoint with eight `sample_sigmas` in `model_index.json`.

## Run or resume a sweep

Start with `quick` for small changes. Run `sweep` without a preset to expand the same comparison to all 50 results. Both presets are built into the executable and save the restored images automatically.

```sh
"$bin" sweep photo.jpg --preset quick
"$bin" sweep photo.jpg
```

| Preset | Active steps per generation | Generations | Filters | Results |
| --- | --- | ---: | ---: | ---: |
| `quick` | 1, 3 or 5 | 3 | 3 | 9 |
| `gentle` (default) | 1 to 26 | 10 | 5 | 50 |

Both use a 32-step linear schedule at 1280 × 1280, seed 42 and Butterworth filters. Restoration and sweeps use an empty prompt unless you supply one with `--prompt` or in a custom grid. Use `--resolution 768` for a smaller preview or `--plan` to count results without loading weights or writing files.

Open `out/photo_sweep/images/` to compare the results. The summary points to the image closest to the input by SSIM. `ranking.jsonl` lists the current sweep in descending SSIM order, with paths relative to the output directory and the full settings. Inspect the images too: an unchanged defect can score well.

For example, `0001_linear_1280px_5of32_seed42_butterworth_sigma2.4_order12.png` identifies generation 1, its sampler, size, active and total steps, seed and filter settings. Filters applied to the same generation share its number. The number stays fixed when you resume or expand a sweep. Prompts stay out of filenames but appear in `ranking.jsonl` and `results.sqlite3`.

Repeat the command to resume. Reuse requires the same output directory, input pixels, executable, model, adapter and applicable settings. The directory holds `results.sqlite3`, cached features in `features/` and generated images in `clean/`. Keep these together. Use `--out DIR` to choose another directory.

### Custom grids

`bench` and `sweep` accept the same arguments. `--grid` replaces the built-in preset. Keep local grids under `out/`, which Git ignores. This example compares two sampling strengths and two filters:

```sh
mkdir -p out
cat > out/grid.json <<'JSON'
{
  "sampling": { "denoise": [0.84375, 0.96875] },
  "restoration": { "restore_sigma": [2.4, 8.0] }
}
JSON
"$bin" bench photo.jpg --grid out/grid.json --plan
"$bin" bench photo.jpg --grid out/grid.json --keep-images
```

Each field takes an array of alternatives; use command-line option names with underscores instead of hyphens. Omitted fields use the `restore` defaults.

Custom grids default to `out/bench`. Pass `--keep-images` to save the filtered images or add it on a later run to generate them from cached inputs. One Metal worker generates images while CPU workers apply filters and compute metrics. `--workers` sets the CPU thread count.

## Tests

```sh
cargo test --release --locked --bin ReModeLiX
```

With the Q4 checkpoint and Lightning adapter at their default paths, run the additional Metal regression:

```sh
cargo test --release --locked --bin ReModeLiX checkpoint_reuses_inputs -- --ignored
```

This seeded 128 × 128 case checks latent samples and RGB channel means against MFLUX 0.25.0 on an M3 Max. It also checks pixel reproducibility after disabling the adapter and reloading cached inputs. Use `--trace NEW_DIR` on a restoration to investigate numerical differences. Traces can contain private image and prompt data.

## License

Original ReModeLiX code and artwork are licensed under the [WTFPL version 2](LICENSE). Portions derived from OminiX, MFLUX and Qwen retain their upstream terms. See [NOTICE](NOTICE) and the [Apache License 2.0](licenses/Apache-2.0.txt).

Model and adapter licenses apply separately. The Q4 conversion used for the regression ships a Qwen Research License that restricts use to noncommercial research and evaluation. Check the license distributed with your weights before use.
