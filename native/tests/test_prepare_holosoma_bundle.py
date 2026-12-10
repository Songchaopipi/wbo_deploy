import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/prepare_holosoma_bundle.py"


class HolosomaBundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SCRIPT.is_file():
            raise AssertionError("Holosoma preparation script has not been implemented")
        spec = importlib.util.spec_from_file_location("prepare_holosoma_bundle", SCRIPT)
        cls.bundle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.bundle)

    def model(self, *, metadata=None, dtype=TensorProto.FLOAT, shape=(1, 100),
              output_shape=(1, 29), output_name="action"):
        graph = helper.make_graph(
            [helper.make_node("Constant", [], [output_name],
                              value=helper.make_tensor("value", TensorProto.FLOAT,
                                                       output_shape, [0.] * 29))],
            "fixture", [helper.make_tensor_value_info("actor_obs", dtype, shape)],
            [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, output_shape)],
        )
        model = helper.make_model(graph)
        props = {"dof_names": list(self.bundle.JOINT_NAMES),
                 "kp": [40.] * 29, "kd": [2.] * 29}
        props.update(metadata or {})
        helper.set_model_props(model, {key: json.dumps(value) for key, value in props.items()})
        return model.SerializeToString()

    def test_discovers_io_names_and_reads_metadata_gains(self):
        result = self.bundle.inspect_model(self.model(output_name="actual_policy_output"))
        self.assertEqual(result["input"],
                         {"name": "actor_obs", "dtype": "float32", "shape": [1, 100]})
        self.assertEqual(result["output"],
                         {"name": "actual_policy_output", "dtype": "float32", "shape": [1, 29]})
        self.assertEqual(result["metadata"]["kp"], [40.] * 29)
        self.assertEqual(result["metadata"]["kd"], [2.] * 29)

    def test_rejects_wrong_joint_order(self):
        names = list(self.bundle.JOINT_NAMES)
        names[0], names[1] = names[1], names[0]
        with self.assertRaisesRegex(ValueError, "canonical SDK29"):
            self.bundle.inspect_model(self.model(metadata={"dof_names": names}))

    def test_rejects_invalid_gain_vectors(self):
        for value in ([1.] * 28, [float("nan")] * 29, [-1.] * 29, ["40"] * 29):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "kp"):
                self.bundle.inspect_model(self.model(metadata={"kp": value}))

    def test_rejects_wrong_tensor_type_or_shape(self):
        for args in ({"dtype": TensorProto.DOUBLE}, {"shape": (1, 99)},
                     {"shape": ("batch", 100)}):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "float32.*1, 100"):
                self.bundle.inspect_model(self.model(**args))
        model = onnx.load_model_from_string(self.model())
        model.graph.output[0].type.tensor_type.elem_type = TensorProto.DOUBLE
        with self.assertRaisesRegex(ValueError, "float32.*1, 29"):
            self.bundle.inspect_model(model.SerializeToString())

    def test_existing_output_is_preserved_without_downloading(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "marker"
            marker.write_text("preserve")
            with self.assertRaises(FileExistsError):
                self.bundle.prepare_bundle(Path(directory))
            self.assertEqual(marker.read_text(), "preserve")

    def test_packaged_contract_and_original_download_hashes(self):
        import hashlib
        import yaml

        root = ROOT / "config/policy/holosoma_g1_ppo"
        policy = yaml.safe_load((root / "policy.yaml").read_text())
        provenance = json.loads((root / "provenance.json").read_text())
        self.assertEqual(provenance["commit"], "0148b01f9d4866e6a601ca00394972a3013f20eb")
        self.assertFalse(provenance["iteration_disclosed"])
        self.assertFalse(provenance["hardware_validated_here"])
        self.assertEqual(policy["output_name"], "action")
        self.assertEqual(policy["sha256"],
                         "c9d310f479c2da1e86f468de24f64e102a2a275c14eed0fa341473612d942294")
        self.assertEqual(policy["stiffness"][0], 40.179238471)
        self.assertEqual(policy["damping"][0], 2.557889765)
        self.assertEqual(policy["action_scale"], 0.25)
        self.assertEqual(policy["step_dt"], 0.02)
        self.assertEqual([term["name"] for term in provenance["observation_terms"]],
                         ["actions", "base_ang_vel", "command_ang_vel", "command_lin_vel",
                          "cos_phase", "dof_pos", "dof_vel", "projected_gravity", "sin_phase"])
        self.assertEqual([term["offset"] for term in provenance["observation_terms"]],
                         [0, 29, 32, 33, 35, 37, 66, 95, 98])
        for name, info in provenance["downloads"].items():
            data = (root / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), info["sha256"])
            self.assertEqual(len(data), info["bytes"])
        source = yaml.safe_load((root / "upstream/g1-29dof-loco.yaml").read_text())
        self.assertEqual(policy["default_joint_pos"], source["robot"]["default_dof_angles"])


if __name__ == "__main__":
    unittest.main()
