import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml


PACKAGES_DIR = Path(__file__).resolve().parents[1] / "packages"
sys.path.insert(0, str(PACKAGES_DIR))

sys.modules.setdefault("lsdb", types.ModuleType("lsdb"))
if "pyarrow" not in sys.modules:
    pyarrow = types.ModuleType("pyarrow")
    pyarrow.__path__ = []
    parquet = types.ModuleType("pyarrow.parquet")
    pyarrow.parquet = parquet
    sys.modules["pyarrow"] = pyarrow
    sys.modules["pyarrow.parquet"] = parquet

from photometric_dataset import PhotometricDatasetResolver


class PhotometricDatasetResolverTestCase(unittest.TestCase):
    def create_resolver(self, *, dataset_path, cwd, param):
        self.add_info = mock.Mock()
        return PhotometricDatasetResolver(
            inputs={"dataset": {"path": str(dataset_path)}},
            param=param,
            cwd=str(cwd),
            logger=mock.Mock(),
            add_info=self.add_info,
        )

    def test_submitted_hats_config_has_priority_and_is_materialized_at_runtime(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            release_path = temp_path / "dp1"
            process_path = temp_path / "process"
            release_path.mkdir()
            submitted_config = {
                "input": {
                    "catalog_path": "catalogs/object",
                },
                "dust": {
                    "path_to_dustmaps": "../dustmaps",
                    "use_dustmap": "planck",
                },
                "collection": {"margin": {"threshold_arcsec": 10.0}},
            }
            resolver = self.create_resolver(
                dataset_path=release_path,
                cwd=process_path,
                param={"hats_config": submitted_config},
            )
            resolver.build_dataset_from_science_catalogs = mock.Mock(
                return_value=("catalog", "generated/path")
            )

            result = resolver.resolve(client="client", selected_cols=["objectId"])

            self.assertEqual(("catalog", "generated/path"), result)
            runtime_path = process_path / "science_catalogs_hats_config.yaml"
            resolver.build_dataset_from_science_catalogs.assert_called_once_with(
                config_path=runtime_path,
                client="client",
                selected_cols=["objectId"],
            )
            runtime_config = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
            self.assertEqual(
                str((release_path / "catalogs/object").resolve()),
                runtime_config["input"]["catalog_path"],
            )
            self.assertEqual(
                str((release_path / "../dustmaps").resolve()),
                runtime_config["dust"]["path_to_dustmaps"],
            )
            self.assertEqual(
                "catalogs/object",
                submitted_config["input"]["catalog_path"],
            )
            self.add_info.assert_any_call(
                "photometric_dataset_config_source",
                "param.hats_config",
            )

    def test_runtime_config_is_passed_to_science_catalogs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            release_path = temp_path / "dp1"
            release_path.mkdir()
            generated_path = temp_path / "generated"
            submitted_config = {
                "input": {"catalog_path": "/datasets/dp1/catalog"},
                "dust": {"path_to_dustmaps": "/datasets/dustmaps"},
                "collection": {"margin": {"threshold_arcsec": 10.0}},
            }
            resolver = self.create_resolver(
                dataset_path=release_path,
                cwd=temp_path / "process",
                param={"hats_config": submitted_config},
            )
            science_catalogs = types.ModuleType("science_catalogs")
            prepared = mock.Mock()
            science_catalogs.prepare_catalog = mock.Mock(return_value=prepared)
            science_catalogs.materialize_lsdb_catalog = mock.Mock(
                return_value={"path": str(generated_path)}
            )

            with mock.patch.dict(
                sys.modules,
                {"science_catalogs": science_catalogs},
            ), mock.patch.object(
                sys.modules["lsdb"],
                "open_catalog",
                create=True,
                return_value="opened-catalog",
            ) as open_catalog:
                result = resolver.resolve(
                    client="client",
                    selected_cols=["objectId"],
                )

            runtime_path = temp_path / "process/science_catalogs_hats_config.yaml"
            output_dir = Path(science_catalogs.materialize_lsdb_catalog.call_args.kwargs["output_dir"])
            self.assertEqual(resolver.get_science_catalogs_output_dir(runtime_path), output_dir.parent)
            self.assertTrue(output_dir.name.startswith("attempt-"))
            science_catalogs.prepare_catalog.assert_called_once_with(
                str(runtime_path),
                config={**submitted_config, "output": {"on_existing": "error"}},
                client="client",
                working_dir=output_dir / "input",
            )
            science_catalogs.materialize_lsdb_catalog.assert_called_once_with(
                prepared,
                output_dir=str(output_dir),
                client="client",
                columns=["objectId"],
            )
            prepared.close.assert_called_once_with()
            open_catalog.assert_called_once_with(
                str(generated_path),
                columns=["objectId"],
            )
            self.assertEqual(
                ("opened-catalog", str(generated_path)),
                result,
            )

    def test_reexecution_does_not_reuse_previous_photometric_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = {
                "input": {
                    "catalog_path": str(root / "catalog"),
                    "spatial_filter": {"type": "named_field", "name": "DDF COSMOS"},
                },
                "output": {"on_existing": "reuse"},
            }
            resolver = self.create_resolver(
                dataset_path=root, cwd=root / "process", param={"hats_config": config}
            )
            science_catalogs = types.ModuleType("science_catalogs")
            science_catalogs.prepare_catalog = mock.Mock()
            science_catalogs.materialize_lsdb_catalog = mock.Mock(return_value={"path": "generated"})
            with (
                mock.patch.dict(sys.modules, {"science_catalogs": science_catalogs}),
                mock.patch.object(sys.modules["lsdb"], "open_catalog", create=True),
            ):
                resolver.resolve(client="client", selected_cols=[])
                config["input"]["spatial_filter"] = {"type": "tract", "values": [3828]}
                resolver.resolve(client="client", selected_cols=[])

            first, second = science_catalogs.materialize_lsdb_catalog.call_args_list
            self.assertNotEqual(first.kwargs["output_dir"], second.kwargs["output_dir"])
            self.assertTrue(Path(first.kwargs["output_dir"]).is_dir())
            first, second = science_catalogs.prepare_catalog.call_args_list
            self.assertEqual(first.args[0], second.args[0])
            self.assertEqual("named_field", first.kwargs["config"]["input"]["spatial_filter"]["type"])
            self.assertEqual("tract", second.kwargs["config"]["input"]["spatial_filter"]["type"])
            for call in (first, second):
                self.assertEqual("error", call.kwargs["config"]["output"]["on_existing"])
            self.assertEqual("reuse", config["output"]["on_existing"])

    def test_failed_materialization_preserves_intermediate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = {"input": {"catalog_path": str(root / "catalog")}}
            resolver = self.create_resolver(
                dataset_path=root, cwd=root / "process", param={"hats_config": config}
            )
            prepared = mock.Mock()
            prepared.prepared_input = types.SimpleNamespace(
                temporary=True, temporary_dir=root / "intermediate"
            )
            science_catalogs = types.ModuleType("science_catalogs")
            science_catalogs.prepare_catalog = mock.Mock(return_value=prepared)
            science_catalogs.materialize_lsdb_catalog = mock.Mock(
                side_effect=RuntimeError("write failed")
            )
            with mock.patch.dict(sys.modules, {"science_catalogs": science_catalogs}):
                with self.assertRaisesRegex(RuntimeError, "write failed") as caught:
                    resolver.resolve(client="client", selected_cols=[])
            prepared.close.assert_not_called()
            self.assertIn(str(root / "intermediate"), caught.exception.__notes__[0])

    def test_empty_selected_cols_loads_all_materialized_catalog_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            release_path = temp_path / "dp1"
            release_path.mkdir()
            generated_path = temp_path / "generated"
            submitted_config = {
                "input": {"catalog_path": "/datasets/dp1/catalog"},
            }
            resolver = self.create_resolver(
                dataset_path=release_path,
                cwd=temp_path / "process",
                param={"hats_config": submitted_config},
            )
            science_catalogs = types.ModuleType("science_catalogs")
            prepared = mock.Mock()
            science_catalogs.prepare_catalog = mock.Mock(return_value=prepared)
            science_catalogs.materialize_lsdb_catalog = mock.Mock(
                return_value={"path": str(generated_path)}
            )

            with mock.patch.dict(
                sys.modules,
                {"science_catalogs": science_catalogs},
            ), mock.patch.object(
                sys.modules["lsdb"],
                "open_catalog",
                create=True,
                return_value="opened-catalog",
            ) as open_catalog:
                resolver.resolve(client="client", selected_cols=[])

            runtime_path = temp_path / "process/science_catalogs_hats_config.yaml"
            output_dir = Path(science_catalogs.materialize_lsdb_catalog.call_args.kwargs["output_dir"])
            self.assertEqual(resolver.get_science_catalogs_output_dir(runtime_path), output_dir.parent)
            science_catalogs.materialize_lsdb_catalog.assert_called_once_with(
                prepared,
                output_dir=str(output_dir),
                client="client",
                columns="all",
            )
            open_catalog.assert_called_once_with(
                str(generated_path),
                columns="all",
            )

    def test_canonical_margin_threshold_is_used_for_generated_hats_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            release_path = temp_path / "dp1"
            release_path.mkdir()
            generated_path = temp_path / "generated"
            submitted_config = {
                "input": {"catalog_path": "/datasets/dp1"},
                "collection": {"margin": {"threshold_arcsec": 7.5}},
            }
            resolver = self.create_resolver(
                dataset_path=release_path,
                cwd=temp_path / "process",
                param={"hats_config": submitted_config},
            )
            science_catalogs = types.ModuleType("science_catalogs")
            prepared = mock.Mock()
            science_catalogs.prepare_catalog = mock.Mock(return_value=prepared)
            science_catalogs.materialize_lsdb_catalog = mock.Mock(
                return_value={"path": str(generated_path)}
            )

            with mock.patch.dict(
                sys.modules,
                {"science_catalogs": science_catalogs},
            ), mock.patch.object(
                sys.modules["lsdb"],
                "open_catalog",
                create=True,
                return_value="opened-catalog",
            ), mock.patch.object(
                resolver,
                "ensure_default_margin_metadata",
            ) as ensure_default_margin_metadata:
                resolver.resolve(client="client", selected_cols=[])

            ensure_default_margin_metadata.assert_called_once_with(
                str(generated_path),
                7.5,
            )

    def test_empty_hats_config_opens_direct_hats_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            hats_path = temp_path / "dp1_hats"
            hats_path.mkdir()
            (hats_path / "collection.properties").write_text(
                "hats_order=3\n",
                encoding="utf-8",
            )
            resolver = self.create_resolver(
                dataset_path=hats_path,
                cwd=temp_path / "process",
                param={"hats_config": {}},
            )

            with mock.patch.object(
                sys.modules["lsdb"],
                "open_catalog",
                create=True,
                return_value="opened-catalog",
            ) as open_catalog:
                result = resolver.resolve(client="client", selected_cols=["objectId"])

            self.assertEqual(("opened-catalog", str(hats_path)), result)
            open_catalog.assert_called_once_with(
                str(hats_path),
                columns=["objectId"],
            )
            self.assertFalse(
                (temp_path / "process/science_catalogs_hats_config.yaml").exists()
            )

    def test_empty_selected_cols_loads_all_direct_hats_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            hats_path = temp_path / "dp1_hats"
            hats_path.mkdir()
            (hats_path / "collection.properties").write_text(
                "hats_order=3\n",
                encoding="utf-8",
            )
            resolver = self.create_resolver(
                dataset_path=hats_path,
                cwd=temp_path / "process",
                param={"hats_config": {}},
            )

            with mock.patch.object(
                sys.modules["lsdb"],
                "open_catalog",
                create=True,
                return_value="opened-catalog",
            ) as open_catalog:
                resolver.resolve(client="client", selected_cols=[])

            open_catalog.assert_called_once_with(
                str(hats_path),
                columns="all",
            )

    def test_empty_hats_config_does_not_discover_yaml_or_derived_hats_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            release_path = temp_path / "dp1"
            release_path.mkdir()
            (temp_path / "dp1.mag.auto.sfd.yaml").write_text(
                "input:\n  catalog_path: catalogs/object\n",
                encoding="utf-8",
            )
            derived_hats_path = release_path / "mag/auto/sfd/catalog"
            derived_hats_path.mkdir(parents=True)
            (derived_hats_path / "collection.properties").write_text(
                "hats_order=3\n",
                encoding="utf-8",
            )
            resolver = self.create_resolver(
                dataset_path=release_path,
                cwd=temp_path / "process",
                param={
                    "hats_config": {},
                    "flux_type": "auto",
                    "convert_flux_to_mag": True,
                    "dereddening": "sfd",
                },
            )

            with self.assertRaisesRegex(
                FileNotFoundError,
                "inputs.dataset.path is not a HATS catalog",
            ):
                resolver.resolve(client="client", selected_cols=["objectId"])

    def test_non_object_hats_config_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            resolver = self.create_resolver(
                dataset_path=temp_path / "dp1",
                cwd=temp_path / "process",
                param={"hats_config": []},
            )

            with self.assertRaisesRegex(
                ValueError,
                "param.hats_config must be an object",
            ):
                resolver.create_runtime_science_catalogs_config()
