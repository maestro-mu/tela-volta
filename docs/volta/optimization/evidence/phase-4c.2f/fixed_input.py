"""Fixed-permutation corpus runner sharing the connected operand/attention launches."""
from pathlib import Path
import os

connected = Path("connected.cu").read_text()
base = (Path(os.environ["B"])/"l0.cu").read_text()
fixed = base[base.index("void run("):base.index("}  // namespace")]
fixed = fixed.replace("void run(", "void fixed_input(")
fixed = fixed.replace("  const auto allocate", """  using namespace experiment;
  const bool trial = true, mapped = false;
  const Layout layout = overlap;
  auto use = [](const std::string& flag) {
    return flag == "fuse" || flag == "shadow" || flag == "ids" || flag == "tile" || flag == "parallel";
  };
  Buffer<int> order(tiles);
  Buffer<float> partial(heads*128);
  const auto allocate""")
point = "      auto prepare ="
end = "      times[12].record();"
fixed = fixed[:fixed.index(point)] + connected[connected.index(point):connected.index(end)] + fixed[fixed.index(end):]
Path("fixed.inc").write_text(fixed)
