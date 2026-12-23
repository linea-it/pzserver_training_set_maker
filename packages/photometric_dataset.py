"""Helpers to resolve and open the photometric dataset used by TSM."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from tempfile import mkdtemp
from typing import Callable

import lsdb
import pyarrow.parquet as pq

from utils import dump_yml, load_yml


class PhotometricDatasetResolver:
    """Resolve the photometric dataset from science_catalogs or existing HATS inputs."""

    def __init__(
        self,
        *,
        inputs,
        param,
        cwd,
        logger,
        add_info: Callable[[str, object], None],
    ) -> None:
        self.inputs = inputs
        self.param = param
        self.cwd = cwd
        self.logger = logger
        self.add_info = add_info

    def resolve(self, client, selected_cols):
        """Build from submitted config or open a directly configured HATS catalog."""
        dataset_path = Path(self.get_dataset_path())

        runtime_config_path = self.create_runtime_science_catalogs_config()
        if runtime_config_path is not None:
            self.logger.info(
                "Resolved photometric dataset via submitted param.hats_config: %s",
                runtime_config_path,
            )
            self.add_info("photometric_dataset_source", "science_catalogs")
            self.add_info(
                "photometric_dataset_config_source",
                "param.hats_config",
            )
            self.add_info(
                "photometric_dataset_config",
                str(runtime_config_path),
            )
            return self.build_dataset_from_science_catalogs(
                config_path=runtime_config_path,
                client=client,
                selected_cols=selected_cols,
            )

        if dataset_path.exists() and self.is_hats_catalog_path(dataset_path):
            self.logger.info(
                "Resolved photometric dataset as direct HATS path: %s",
                dataset_path,
            )
            self.add_info("photometric_dataset_source", "hats")
            return self.open_hats_dataset(str(dataset_path), selected_cols)

        message = (
            "Could not resolve photometric dataset: param.hats_config is empty "
            "and inputs.dataset.path is not a HATS catalog: "
            f"{dataset_path}"
        )
        self.logger.error(message)
        raise FileNotFoundError(message)

    def create_runtime_science_catalogs_config(self):
        """Persist submitted HATS config for the file-based science_catalogs API."""
        submitted_config = self.param.get("hats_config")
        if submitted_config is None or submitted_config == {}:
            return None

        if not isinstance(submitted_config, Mapping):
            raise ValueError("param.hats_config must be an object")

        config = self.resolve_science_catalogs_config_paths(
            submitted_config,
            config_dir=Path(self.get_dataset_path()),
        )
        runtime_config_path = Path(self.cwd, "science_catalogs_hats_config.yaml")
        runtime_config_path.parent.mkdir(parents=True, exist_ok=True)
        dump_yml(runtime_config_path, config)
        return runtime_config_path

    def get_dataset_path(self):
        """Return the dataset path provided in the process configuration."""
        return str(self.inputs.get("dataset").get("path"))

    def build_dataset_from_science_catalogs(self, config_path, client, selected_cols):
        """Run science_catalogs from a YAML config and reopen the resulting HATS catalog lazily."""
        try:
            from science_catalogs import materialize_lsdb_catalog, prepare_catalog
        except ImportError as exc:
            raise RuntimeError(
                "science_catalogs is required when param.hats_config is provided."
            ) from exc

        output_root = self.get_science_catalogs_output_dir(config_path)
        output_root.mkdir(parents=True, exist_ok=True)
        output_dir = Path(mkdtemp(prefix="attempt-", dir=output_root))
        open_kwargs = self.get_open_catalog_args(selected_cols)

        self.logger.info(
            "Building photometric dataset from science_catalogs config: %s -> %s",
            config_path,
            output_dir,
        )
        config = self.load_science_catalogs_config(config_path)
        config["output"] = {**(config.get("output") or {}), "on_existing": "error"}
        prepared = prepare_catalog(
            str(config_path),
            config=config,
            client=client,
            working_dir=output_dir / "input",
        )
        try:
            result = materialize_lsdb_catalog(
                prepared,
                output_dir=str(output_dir),
                client=client,
                **open_kwargs,
            )
        except BaseException as exc:
            if prepared.prepared_input is not None and prepared.prepared_input.temporary:
                exc.add_note(
                    f"HATS intermediate preserved at {prepared.prepared_input.temporary_dir}"
                )
            raise
        prepared.close()
        margin_threshold = self.get_configured_margin_threshold(config)
        self.ensure_default_margin_metadata(result["path"], margin_threshold)
        self.logger.info("science_catalogs generated HATS dataset at: %s", result["path"])
        return lsdb.open_catalog(result["path"], **open_kwargs), str(result["path"])

    def get_configured_margin_threshold(self, config):
        """Read the canonical science_catalogs margin threshold."""
        collection = config.get("collection", {})
        if not isinstance(collection, Mapping):
            return None

        margin = collection.get("margin", {})
        if not isinstance(margin, Mapping):
            return None
        return margin.get("threshold_arcsec")

    def ensure_default_margin_metadata(self, catalog_path, margin_threshold=None):
        """Ensure LSDB opens generated HATS collections with their default margin cache."""
        properties_path = Path(catalog_path) / "collection.properties"
        if not properties_path.exists():
            return

        lines = properties_path.read_text(encoding="utf-8").splitlines()
        if any(line.startswith("default_margin=") for line in lines):
            return

        for index, line in enumerate(lines):
            if not line.startswith("all_margins="):
                continue
            margin_names = [
                name.strip() for name in line.split("=", 1)[1].split(",") if name.strip()
            ]
            if not margin_names:
                return

            margin_name = self.get_configured_margin_name(
                margin_names,
                margin_threshold,
            )
            if margin_name is None:
                self.logger.warning(
                    "Generated collection has multiple margins but no default_margin; "
                    "leaving metadata unchanged because no configured margin could be selected: %s",
                    margin_names,
                )
                return
            lines.insert(index + 1, f"default_margin={margin_name}")
            properties_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.logger.info(
                "Added default HATS margin metadata for generated collection: %s",
                margin_name,
            )
            return

    def get_configured_margin_name(self, margin_names, margin_threshold):
        """Return the margin matching the configured threshold, or the only available margin."""
        if len(margin_names) == 1:
            return margin_names[0]

        if margin_threshold is None:
            return None

        threshold = float(margin_threshold)
        threshold_label = (
            str(int(threshold)) if threshold.is_integer() else str(threshold)
        )
        configured_name = f"margin_{threshold_label}arcs"
        if configured_name in margin_names:
            return configured_name

        return None

    def get_science_catalogs_output_dir(self, config_path):
        """Return a stable per-config directory for generated science_catalogs HATS outputs."""
        config_path = Path(config_path)
        digest = hashlib.sha1(str(config_path.resolve()).encode("utf-8")).hexdigest()[
            :8
        ]
        return Path(self.cwd, "temp", "science_catalogs", f"{config_path.stem}_{digest}")

    def load_science_catalogs_config(self, config_path):
        """Load a science_catalogs YAML and resolve its relative paths."""
        config_path = Path(config_path)
        config = load_yml(str(config_path))
        return self.resolve_science_catalogs_config_paths(
            config,
            config_dir=config_path.parent,
        )

    def resolve_science_catalogs_config_paths(self, config, config_dir):
        """Resolve release-relative infrastructure paths without mutating input."""
        if not isinstance(config, Mapping):
            raise ValueError("HATS science_catalogs configuration must be an object")

        resolved_config = deepcopy(dict(config))
        config_dir = Path(config_dir)

        input_cfg = resolved_config.get("input", {})
        if isinstance(input_cfg, dict):
            catalog_path = input_cfg.get("catalog_path")
            if (
                isinstance(catalog_path, str)
                and catalog_path
                and not Path(catalog_path).expanduser().is_absolute()
            ):
                input_cfg["catalog_path"] = str(
                    (config_dir / catalog_path).resolve()
                )

        dust_cfg = resolved_config.get("dust", {})
        if isinstance(dust_cfg, dict):
            dust_path = dust_cfg.get("path_to_dustmaps")
            if (
                isinstance(dust_path, str)
                and dust_path
                and not Path(dust_path).expanduser().is_absolute()
            ):
                dust_cfg["path_to_dustmaps"] = str(
                    (config_dir / dust_path).resolve()
                )

        return resolved_config

    def open_hats_dataset(self, dataset_path, selected_cols):
        """Open an existing HATS dataset with optional column projection."""
        open_catalog_args = self.get_open_catalog_args(selected_cols)

        return lsdb.open_catalog(dataset_path, **open_catalog_args), str(dataset_path)

    def get_open_catalog_args(self, selected_cols):
        """Select explicit columns or load every LSDB column by default."""
        return {"columns": selected_cols if selected_cols else "all"}

    def is_hats_catalog_path(self, input_path):
        """Detect whether a path points to a HATS catalog directory."""
        path = Path(input_path)
        if not path.exists() or not path.is_dir():
            return False

        max_depth = 2
        candidates = [
            item
            for item in path.rglob("*")
            if item.is_file() and self.relative_depth(path, item) <= max_depth
        ]

        properties_candidates = [
            item
            for item in candidates
            if self.looks_like_properties_filename(item.name)
        ]
        if properties_candidates:
            return any(self.is_hats_properties_file(item) for item in properties_candidates)

        text_candidates = [item for item in candidates if self.looks_like_text_file(item)]
        return any(self.is_hats_properties_file(item) for item in text_candidates)

    def relative_depth(self, root_path, file_path):
        """Return the depth of a file relative to a root directory."""
        return len(file_path.relative_to(root_path).parts) - 1

    def looks_like_properties_filename(self, name):
        """Check whether a filename looks like a HATS properties file."""
        return str(name).lower().endswith("properties")

    def looks_like_text_file(self, path):
        """Check whether a file is worth inspecting as HATS metadata."""
        if self.looks_like_properties_filename(path.name):
            return True
        return path.suffix.lower() in {
            "",
            ".txt",
            ".cfg",
            ".conf",
            ".ini",
            ".yaml",
            ".yml",
        }

    def is_hats_properties_file(self, filepath):
        """Check whether a file contains HATS properties metadata."""
        try:
            with filepath.open("rb") as handle:
                text = handle.read(262144).decode("utf-8", errors="ignore")
        except Exception:
            return False
        return self.is_hats_properties_text(text)

    def is_hats_properties_text(self, text):
        """Check whether a text payload looks like HATS properties metadata."""
        hats_keys = {
            "catalog_name",
            "obs_collection",
            "hats_col_ra",
            "hats_col_dec",
            "hats_order",
            "hats_nrows",
            "hats_builder",
            "hats_version",
        }
        has_property_line = False
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key = line.split("=", 1)[0].strip().lower()
            if not key:
                continue
            has_property_line = True
            if key.startswith("hats_") or key in hats_keys:
                return True
        return False if has_property_line else False

    def get_catalog_columns(self, dataset_path):
        """Get catalog columns excluding legacy HATS partition columns."""
        hats_partition_cols = {"Norder", "Dir", "Npix"}
        parquet_files = sorted(Path(dataset_path).rglob("*.parquet"))
        if not parquet_files:
            return []

        schema = pq.read_schema(parquet_files[0])
        columns = [name for name in schema.names if name not in hats_partition_cols]
        self.logger.debug("Opening catalog with projected columns: %s", columns)
        return columns
