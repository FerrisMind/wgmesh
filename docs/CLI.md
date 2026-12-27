# WgMesh CLI

Build the binary with `cargo build -p wgmesh-cli --locked`; it is written to
`target/debug/wgmesh` (`wgmesh.exe` on Windows). The examples below assume the
binary is named `wgmesh`.

## Global options

Global options are accepted before or after the subcommand:

- `--backend auto|gpu|cpu` (default `auto`)
- `--adapter auto|high-performance|low-power` (only with `--backend gpu`)
- `--json`
- `-v`/`--verbose`

Input formats are inferred from the file extension; output formats are
inferred from the output extension unless noted.

## Examples

```bash
# Inspect a mesh (human-readable text, or one JSON object on stdout)
wgmesh info mesh.obj
wgmesh --json info mesh.obj
wgmesh --backend cpu info mesh.obj

# Cleanup stages
wgmesh clean in.obj out.obj --remove-duplicate-faces --fill-holes 0.1

# QEM simplification toward a target face count
wgmesh simplify in.obj out.obj --target-faces 10000

# Narrow-band dual-contouring remesh
wgmesh remesh in.obj out.obj --resolution 128 --band 1 --project-back 0.9

# UV unwrap into a packed atlas; output must be .obj (default xatlas build)
wgmesh unwrap in.obj out.obj --page-size 1024 --padding 2

# BVH queries: points.txt holds "x y z" for unsigned/signed,
# rays.txt holds "ox oy oz dx dy dz" for ray
wgmesh bvh mesh.obj --query points.txt --mode unsigned
wgmesh bvh mesh.obj --query rays.txt --mode ray
```

## Subcommands

Global options are accepted before or after the subcommand. Invalid arguments
and flag conflicts exit with status 2; command failures exit with status 1.
Commands that write an output file (`clean`, `simplify`, `remesh`, `unwrap`)
write it only after the operation succeeds, so a failed command leaves no
partial output file.

### `wgmesh info <MESH>`

Report mesh counts, backend details and analysis metrics.

| Option | Value | Behavior |
|---|---|---|
| `--skip-analysis` | — | Report vertices and faces only; skip geometry and connectivity, print `analysis: skipped` in text, and emit `null` for analysis metrics in JSON. |

### `wgmesh clean <INPUT> <OUTPUT>`

Run selected cleanup stages in the fixed order below. Stages with no flag are
skipped. The two non-manifold flags conflict; degenerate thresholds require
`--remove-degenerate-faces`.

| Option | Value | Behavior |
|---|---|---|
| `--remove-duplicate-faces` | — | Remove duplicate faces, keeping the first occurrence. `--remove-duplicates` is accepted as an alias. |
| `--remove-degenerate-faces` | — | Remove repeated-index and degenerate faces. |
| `--degenerate-abs-thresh <THRESH>` | `f32` | Absolute area threshold for degenerate faces; requires `--remove-degenerate-faces`. |
| `--degenerate-rel-thresh <THRESH>` | `f32` | Relative area threshold for degenerate faces; requires `--remove-degenerate-faces`. |
| `--fill-holes <MAX_PERIMETER>` | `f32` | Fill boundary holes with perimeter below `MAX_PERIMETER`. |
| `--repair-non-manifold-edges` | — | Repair non-manifold edges by splitting vertices; conflicts with `--remove-non-manifold-faces`. |
| `--remove-non-manifold-faces` | — | Drop faces beyond the first two incident to a non-manifold edge; conflicts with `--repair-non-manifold-edges`. |
| `--remove-small-components <MIN_AREA>` | `f32` | Remove connected components whose area is below `MIN_AREA`. |
| `--unify-face-orientations` | — | Make face winding consistent across manifold adjacency. |
| `--remove-unreferenced-vertices` | — | Remove vertices not referenced by any face. |

Stage order: `remove_duplicate_faces`, `remove_degenerate_faces`,
`fill_holes`, `repair_non_manifold_edges` or `remove_non_manifold_faces`,
`remove_small_components`, `unify_face_orientations`,
`remove_unreferenced_vertices`.

### `wgmesh simplify <INPUT> <OUTPUT>`

QEM simplification toward a target face count.

| Option | Value | Behavior |
|---|---|---|
| `--target-faces <N>` | `usize` | Required; target face count, must be greater than zero. |
| `--thresh <F>` | `f32` | Optional collapse cost threshold; non-negative. |
| `--lambda-edge-length <F>` | `f32` | Optional edge-length penalty weight; non-negative. |
| `--lambda-skinny <F>` | `f32` | Optional skinny-triangle penalty weight; non-negative. |

### `wgmesh remesh <INPUT> <OUTPUT>`

Narrow-band dual-contouring remesh. `--resolution` must be `2..=4096` and
halve evenly down to a base resolution of at most `32` (the final base may be
odd). `--band` and `--project-back` must be non-negative and finite.

| Option | Value | Default | Behavior |
|---|---|---|---|
| `--resolution <N>` | `u32` | `128` | Target grid resolution per axis. |
| `--band <B>` | `f32` | `1.0` | Narrow-band half-width in cells. |
| `--project-back <P>` | `f32` | `0.0` | Project-back factor toward the original surface; `0` disables. |

### `wgmesh unwrap <INPUT> <OUTPUT>`

Unwrap UVs into a packed xatlas atlas and write an OBJ with UVs. Output must
have the `.obj` extension (ASCII case-insensitive). A CLI built with
`--no-default-features --features uvunwrap` omits this subcommand, because it
writes xatlas-based UV atlases.

| Option | Value | Default | Behavior |
|---|---|---|---|
| `--page-size <N>` | `u32` | `1024` | Atlas page size in texels; at least `1`. |
| `--padding <P>` | `u32` | `2` | Atlas padding in texels. |

### `wgmesh bvh <INPUT>`

Query distances or ray hits through the mesh BVH.

| Option | Value | Behavior |
|---|---|---|
| `--query <FILE>` | path | Required query file. |
| `--mode <MODE>` | `unsigned\|signed\|ray` | Required query mode. |
| `--signed-mode <MODE>` | `watertight\|raystab` | Signed-distance mode for `--mode signed` (default `watertight`); invalid with other modes. `watertight` uses closest point plus averaged nearby unit normals; `raystab` signs the closest point with 32 Fibonacci-lattice stab rays in both directions. |
| `--uvw` | — | Include barycentric coordinates for `unsigned` or `signed` queries; invalid with `--mode ray`. |

The query file is UTF-8 text. Lines are trimmed; blank lines and lines whose
first non-whitespace character is `#` are ignored. Data lines are split on
whitespace: `--mode unsigned` and `--mode signed` need exactly three finite
floats (`x y z`); `--mode ray` needs exactly six finite floats
(`ox oy oz dx dy dz`) with a non-zero direction. Parse errors report the
physical line number and sanitized query file name.

### `wgmesh bench`

Reserved, honest stub (see below).

## `wgmesh info` diagnostic contract

`wgmesh info` reports mesh counts and analysis metrics plus four diagnostic
fields. They are present in both the JSON object and the text output:

| Field | JSON type | Text line | CPU value | GPU value |
|---|---|---|---|---|
| `backend` | string | `backend: <value>` | `cpu` | `gpu` |
| `requested_backend` | string | `requested_backend: <value>` | The request: `cpu`, `auto` or `gpu` | The request: `auto` or `gpu` |
| `adapter` | string or `null` | `adapter: none` when null | `null` / `none` | Non-empty adapter name |
| `wgpu_backend` | string or `null` | `wgpu_backend: none` when null | `null` / `none` | Non-empty wgpu backend name, e.g. `vulkan`, `dx12` or `metal` |

Illustrative CPU text fields:

```text
backend: cpu
requested_backend: cpu
adapter: none
wgpu_backend: none
```

Illustrative CPU JSON fields:

```json
{"backend":"cpu","requested_backend":"cpu","adapter":null,"wgpu_backend":null}
```

The actual JSON output includes the complete report as one object on stdout.
On CPU execution `adapter` and `wgpu_backend` are `null` in JSON and `none` in
text; on GPU execution both are non-empty strings. `requested_backend` always
echoes the CLI request, so an `--backend auto` call that falls back to CPU has
`backend: cpu` and `requested_backend: auto`.

## Backend-selection limitation

The CLI creates `GpuContext` with `wgpu::Backends::PRIMARY` and has no
backend-mask flag. It therefore cannot force DX12 versus Vulkan; `--adapter`
selects a preference, not a graphics API. `WGMESH_TEST_BACKEND` and
`WGMESH_TEST_ADAPTER` affect the testkit, integration tests and benchmarks
only, not the CLI process. Backend-matrix jobs pin Vulkan or Metal through the
testkit environment; DX12 and other Windows targets are verified locally.
`wgmesh info` reports whichever primary adapter `wgpu` selects.

See [Development](DEVELOPMENT.md#test-environment-variables) for the full test
environment variable contract.

## `wgmesh bench` stub

`wgmesh bench` is a reserved, honest stub: it accepts trailing arguments for
command-surface stability, then exits with status 1 and the message
`bench is not implemented in this milestone`. No benchmark work runs and no
output file is created. Benchmarks are run through `cargo bench`; see
[Benchmarks](BENCHMARKS.md).
