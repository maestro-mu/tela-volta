source source/docs/volta/optimization/evidence/phase-4f.1b/lab.sh
echo '#include <fstream>' >sample.cpp
echo '#include <iostream>' >>sample.cpp
sed '/if (!graph) { s.forward/i #include "observe.inc"' source/native/src/models/h3/dense.cpp >>sample.cpp
compile -I"$lab" sample.cpp "$lab/observe.cpp" source/native/src/models/h3/request.cpp -o observe
