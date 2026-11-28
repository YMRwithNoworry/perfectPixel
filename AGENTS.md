# Repository Guidelines

## Project Structure & Modules

- `src/perfect_pixel/` contains the installable package and its OpenCV and NumPy implementations.
- `integrations/comfyui/` contains the ComfyUI node adapter and its usage guide.
- `tests/` contains the standard-library unit tests.
- `assets/` stores documentation figures. `images/` contains sample inputs. `example.py` demonstrates the image-refinement workflow.

## Build, Test & Development

- `py -m pip install -e .` installs the editable NumPy-based package.
- `py -m pip install -e ".[opencv]"` installs the editable package with the optional OpenCV backend.
- `py example.py` runs the sample workflow, displays diagnostic plots, and writes output images. The example also requires OpenCV and Matplotlib.
- `py -m build` builds distribution artifacts when the `build` package is installed.
- `py -m unittest discover -s tests` runs the automated test suite.

For algorithm changes, run the tests and example on representative RGB images and verify the returned dimensions and image shape. If both backends are affected, check each implementation.

## Coding Style

Use four spaces for Python indentation, `snake_case` for functions and variables, and descriptive names for image dimensions and grid coordinates. Keep the public `get_perfect_pixel` behavior consistent across backends. No formatter or linter is configured in the project.

## Commits & Pull Requests

Recent history uses short, informal summaries such as `sync` and `update readme`, without a consistent prefix. Write a concise imperative summary that names the affected area, for example `core: refine grid sampling`. In pull requests, explain the user-visible change, list validation performed, link related issues, and include before-and-after images for visual or ComfyUI changes.

## Integration Notes

Keep ComfyUI-specific tensor conversion and node behavior in `integrations/comfyui/`. Core image-processing changes belong in `src/perfect_pixel/`. When changing the algorithm, consider how the OpenCV and NumPy implementations behave on the same inputs.
