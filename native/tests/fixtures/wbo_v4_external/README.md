This small ONNX opset-17 fixture has the NWBO-v4 tensor and metadata contract,
with two MatMul weights stored in `unhashed_weights.bin`. Its numeric outputs
are artificial; it exists solely to prove that a graph referencing mutable,
unhashed external data is refused during model construction. Loading by path
accepts this fixture. Even byte-buffer loading in ORT 1.22 can accept it when
the sidecar is in the process working directory; explicit TensorProto external
data validation is required.

`oversized_graph_tag.onnx` changes only the ModelProto graph tag to
`58 + 2^32`. ORT 1.22 truncates that tag and accepts the graph; the integrity
parser must reject tags above UINT32_MAX so an external graph cannot be hidden.
