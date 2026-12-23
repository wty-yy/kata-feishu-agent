# Third-Party Repositories

Any cloned third-party repositories (for reference, vendoring, or patches) must live under this `thirdparty/` directory and must never be mixed into `src/feishu_agent/`.

Standard Python packages are managed via `pyproject.toml` and `uv.lock`.
All subdirectories inside `thirdparty/` are ignored by `.gitignore` by default.
