#!/bin/bash
set -e
mkdir -p results/sweep
for n in 200 400 600 800 1000; do
  for v in original:build-fork v1:build-cached v2:build-v2; do
    name=${v%%:*}
    dir=${v#*:}
    cmake -S . -B $dir -DCMAKE_BUILD_TYPE=Release -DALGEBRA_ASSIGNMENT_SIZE=$n -DFETCHCONTENT_FULLY_DISCONNECTED=ON > /dev/null
    cmake --build $dir --target algebra_determinants > /dev/null
    echo "$(date +%H:%M) running $name n=$n"
    /usr/bin/time -v $dir/src/algebra_determinants > results/sweep/$name-$n.txt 2>&1
  done
done
echo "sweep done"
